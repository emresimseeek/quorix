//! HTTP handler for all 16 OpenSearch `snapshot` REST operations.
//!
//! Dispatches `/_snapshot*` routes to [`quorix_plugins::SnapshotEngine`] and invokes
//! [`quorix_plugins::PluginRegistry::run_post_restore_hooks`] on every restored index.

#![deny(unsafe_code)]

use std::sync::Arc;

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_common::QuorixResult;
use quorix_plugins::snapshot::json::escape_json;
use quorix_plugins::{CreateSnapshotRequest, RestoreRequest, SnapshotError, SnapshotManifest};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext};

type Resp = Response<FullBytesBody>;

fn json_resp(status: u16, body: String) -> Resp {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = code;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=UTF-8"),
    );
    resp
}

fn snap_err_resp(err: &SnapshotError) -> Resp {
    let status = err.status_code();
    let ty = err.error_type();
    let reason = escape_json(&err.to_string());
    let body = format!(
        "{{\"error\":{{\"root_cause\":[{{\"type\":\"{ty}\",\"reason\":\"{reason}\"}}],\"type\":\"{ty}\",\"reason\":\"{reason}\"}},\"status\":{status}}}"
    );
    json_resp(status, body)
}

fn render_status_list(manifests: &[SnapshotManifest]) -> String {
    let mut out = String::from("{\"snapshots\":[");
    for (i, m) in manifests.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&m.to_opensearch_json());
    }
    out.push_str("]}");
    out
}

fn param<'a>(ctx: &'a HttpRequestContext, key: &str) -> Option<&'a str> {
    ctx.matched.param(key)
}

fn wait_for_completion(ctx: &HttpRequestContext) -> bool {
    ctx.query
        .extra
        .get("wait_for_completion")
        .is_some_and(|v| v == "true" || v == "1")
}

/// Dispatches all 16 `snapshot.*` OpenAPI routes matched by the router.
/// Returns `None` if `ctx` does not belong to the `snapshot` namespace.
pub async fn dispatch_snapshot(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    if ctx.matched.route.namespace != "snapshot" {
        return None;
    }

    let snap_engine = engine.snapshot_engine();
    let snap_cluster = engine.snapshot_cluster();
    let op = ctx.matched.route.operation_group;

    let resp = match op {
        "snapshot.get_repository" => {
            if let Some(repo_name) = param(ctx, "repository") {
                match snap_engine.repositories().get(repo_name) {
                    Ok(repo) => {
                        let body =
                            format!("{{\"{}\":{}}}", escape_json(&repo.name), repo.to_json());
                        json_resp(200, body)
                    }
                    Err(e) => snap_err_resp(&SnapshotError::Repository(e)),
                }
            } else {
                let repos = snap_engine.repositories().list();
                let mut out = String::from("{");
                for (i, repo) in repos.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&escape_json(&repo.name));
                    out.push_str("\":");
                    out.push_str(&repo.to_json());
                }
                out.push('}');
                json_resp(200, out)
            }
        }
        "snapshot.create_repository" => {
            let Some(repo_name) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            let previous = snap_engine.repositories().get(repo_name).ok();
            match snap_engine
                .repositories()
                .create_from_json(repo_name, &ctx.effective_body)
            {
                Ok(_) => {
                    let body = String::from_utf8_lossy(&ctx.effective_body).into_owned();
                    match engine.persist_own_custom(
                        crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                        repo_name,
                        body,
                    ) {
                        Ok(()) => json_resp(200, "{\"acknowledged\":true}".to_owned()),
                        Err(err) => {
                            // Keep memory identical to the durable state.
                            match previous {
                                Some(prev) => {
                                    snap_engine.repositories().register_with_store(
                                        &prev.name,
                                        prev.repo_type,
                                        prev.settings.clone(),
                                        Arc::clone(&prev.store),
                                    );
                                }
                                None => {
                                    let _ = snap_engine.repositories().delete(repo_name);
                                }
                            }
                            return Some(Err(err));
                        }
                    }
                }
                Err(e) => snap_err_resp(&SnapshotError::Repository(e)),
            }
        }
        "snapshot.delete_repository" => {
            let Some(repo_name) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            match snap_engine.repositories().delete(repo_name) {
                Ok(prev) => {
                    if let Err(err) = engine.remove_own_custom(
                        crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                        repo_name,
                    ) {
                        snap_engine.repositories().register_with_store(
                            &prev.name,
                            prev.repo_type,
                            prev.settings.clone(),
                            Arc::clone(&prev.store),
                        );
                        return Some(Err(err));
                    }
                    json_resp(200, "{\"acknowledged\":true}".to_owned())
                }
                Err(e) => snap_err_resp(&SnapshotError::Repository(e)),
            }
        }
        "snapshot.verify_repository" => {
            let Some(repo_name) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            match snap_engine.verify_repository(repo_name).await {
                Ok(verified) => {
                    let mut out = String::from("{\"nodes\":{");
                    for (i, node) in verified.nodes.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('"');
                        out.push_str(&escape_json(&node.id));
                        out.push_str("\":{\"name\":\"");
                        out.push_str(&escape_json(&node.name));
                        out.push_str("\"}");
                    }
                    out.push_str("}}");
                    json_resp(200, out)
                }
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.cleanup_repository" => {
            let Some(repo_name) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            match snap_engine.cleanup_repository(repo_name).await {
                Ok(result) => {
                    let body = format!(
                        "{{\"results\":{{\"deleted_blobs\":{},\"deleted_bytes\":{},\"retained_blobs\":{}}}}}",
                        result.deleted_blobs, result.deleted_bytes, result.retained_blobs
                    );
                    json_resp(200, body)
                }
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.create" => {
            let (Some(repo_name), Some(snap_name)) =
                (param(ctx, "repository"), param(ctx, "snapshot"))
            else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository or snapshot parameter".to_owned(),
                ))));
            };
            let wait = wait_for_completion(ctx);
            let req = match CreateSnapshotRequest::from_json(&ctx.effective_body, wait) {
                Ok(r) => r,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            match snap_engine
                .create_snapshot(repo_name, snap_name, &req, snap_cluster.as_ref())
                .await
            {
                Ok(manifest) => {
                    if wait {
                        let body = format!("{{\"snapshot\":{}}}", manifest.to_opensearch_json());
                        json_resp(200, body)
                    } else {
                        json_resp(200, "{\"accepted\":true}".to_owned())
                    }
                }
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.get" => {
            let (Some(repo_name), Some(snap_name)) =
                (param(ctx, "repository"), param(ctx, "snapshot"))
            else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository or snapshot parameter".to_owned(),
                ))));
            };
            match snap_engine.get_snapshots(repo_name, snap_name).await {
                Ok(snaps) => json_resp(200, render_status_list(&snaps)),
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.delete" => {
            let (Some(repo_name), Some(snap_name)) =
                (param(ctx, "repository"), param(ctx, "snapshot"))
            else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository or snapshot parameter".to_owned(),
                ))));
            };
            match snap_engine.delete_snapshot(repo_name, snap_name).await {
                Ok(()) => json_resp(200, "{\"acknowledged\":true}".to_owned()),
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.clone" => {
            let (Some(repo_name), Some(snap_name), Some(target_snap)) = (
                param(ctx, "repository"),
                param(ctx, "snapshot"),
                param(ctx, "target_snapshot"),
            ) else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository, snapshot, or target_snapshot parameter".to_owned(),
                ))));
            };
            let filter = match CreateSnapshotRequest::from_json(&ctx.effective_body, true) {
                Ok(r) => r.indices,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            match snap_engine
                .clone_snapshot(repo_name, snap_name, target_snap, &filter)
                .await
            {
                Ok(manifest) => {
                    let body = format!("{{\"snapshot\":{}}}", manifest.to_opensearch_json());
                    json_resp(200, body)
                }
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.restore" => {
            let (Some(repo_name), Some(snap_name)) =
                (param(ctx, "repository"), param(ctx, "snapshot"))
            else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository or snapshot parameter".to_owned(),
                ))));
            };
            let req = match RestoreRequest::from_json(&ctx.effective_body) {
                Ok(r) => r,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            match snap_engine
                .restore_snapshot(
                    repo_name,
                    snap_name,
                    &req,
                    snap_cluster.as_ref(),
                    Some(engine.plugin_registry().as_ref()),
                )
                .await
            {
                Ok(result) => json_resp(200, result.to_json()),
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.status" => {
            let repo_filter = param(ctx, "repository");
            let snap_filter = param(ctx, "snapshot");
            let snaps = snap_engine.list_status(repo_filter, snap_filter);
            json_resp(200, render_status_list(&snaps))
        }
        _ => return None,
    };

    Some(Ok(resp))
}
