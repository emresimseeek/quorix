//! HTTP handler for `POST /_remotestore/_restore` (`remote_store.restore`).
//!
//! Parses the request body with zero-DOM streaming `parse_document_dedup` and writes the
//! response with `json_out` writers (no `sonic_rs::Value` / `serde_json::Value` allocation).

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_cluster::RemoteStoreRestoreRequest;
use quorix_common::{QuorixError, QuorixResult};

use crate::engine::SingleNodeEngine;
use crate::json_out::{write_json_str, write_u64};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

/// Dispatches the `remote_store.restore` operation group.
pub(crate) async fn dispatch_remote_store(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "remote_store.restore" => Some(op_restore(engine, ctx).await),
        _ => None,
    }
}

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
}

fn parse_query_bool(
    extra: &std::collections::BTreeMap<String, String>,
    key: &str,
) -> QuorixResult<Option<bool>> {
    match extra.get(key).map(String::as_str) {
        None => Ok(None),
        Some("" | "true" | "1") => Ok(Some(true)),
        Some("false" | "0") => Ok(Some(false)),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{key}]"
            ),
        }),
    }
}

fn parse_restore_request(ctx: &HttpRequestContext) -> QuorixResult<RemoteStoreRestoreRequest> {
    let mut request = RemoteStoreRestoreRequest {
        wait_for_completion: true,
        ..RemoteStoreRestoreRequest::default()
    };
    let trimmed = ctx.effective_body.trim_ascii();
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(trimmed, &mut pool)?;
        if let Some(value) = parsed.root.get("indices") {
            match value {
                ArenaValue::Array(items) => {
                    for item in items.iter() {
                        let Some(index) = item.as_str() else {
                            return Err(QuorixError::IllegalArgument {
                                reason: "indices array entries must be strings".to_owned(),
                            });
                        };
                        request.indices.push(index.to_owned());
                    }
                }
                ArenaValue::Str(raw) => {
                    request.indices.extend(
                        raw.split(',')
                            .map(str::trim)
                            .filter(|part| !part.is_empty())
                            .map(str::to_owned),
                    );
                }
                ArenaValue::Null => {}
                ArenaValue::Bool(_) | ArenaValue::Number(_) | ArenaValue::Object(_) => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "indices must be a string array".to_owned(),
                    });
                }
            }
        }
        if let Some(value) = parsed.root.get("restore_all_shards") {
            match value {
                ArenaValue::Bool(flag) => request.restore_all_shards = *flag,
                ArenaValue::Null => {}
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "restore_all_shards must be a boolean".to_owned(),
                    });
                }
            }
        }
    }

    if let Some(flag) = parse_query_bool(&ctx.query.extra, "restore_all_shards")? {
        request.restore_all_shards = flag;
    }
    if let Some(flag) = parse_query_bool(&ctx.query.extra, "wait_for_completion")? {
        request.wait_for_completion = flag;
    }
    Ok(request)
}

async fn op_restore(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let request = parse_restore_request(ctx)?;
    let report = match engine.remote_store_restore_coordinator() {
        Some(coordinator) => {
            coordinator
                .restore(request)
                .await
                .map_err(|error| QuorixError::Internal {
                    reason: format!("remote store restore failed: {error}"),
                    caused_by: None,
                })?
        }
        None => quorix_cluster::RemoteStoreRestoreReport {
            total_shards: 0,
            successful_shards: 0,
            failed_shards: 0,
            indices: request.indices,
            shards: Vec::new(),
            stats: Default::default(),
        },
    };

    let mut out = Vec::with_capacity(192 + report.indices.len() * 32);
    out.extend_from_slice(b"{\"remote_store\":{\"shards\":{\"total\":");
    write_u64(&mut out, report.total_shards as u64);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, report.successful_shards as u64);
    out.extend_from_slice(b",\"failed\":");
    write_u64(&mut out, report.failed_shards as u64);
    out.extend_from_slice(b"},\"indices\":[");
    for (i, index) in report.indices.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(&mut out, index);
    }
    out.extend_from_slice(b"]}}");
    Ok(ok_json(StatusCode::OK, out))
}
