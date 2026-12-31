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

use crate::snapshot_backend::EngineSnapshotBackend;
use quorix_plugins::{CreateSnapshotRequest, RestoreRequest, SnapshotError, SnapshotManifest};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext};

type Resp = Response<FullBytesBody>;

pub(crate) fn json_resp(status: u16, body: String) -> Resp {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = code;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=UTF-8"),
    );
    resp
}

pub(crate) fn snap_err_resp(err: &SnapshotError) -> Resp {
    let status = err.status_code();
    let ty = err.error_type();
    let reason = escape_json(&err.to_string());
    let body = format!(
        "{{\"error\":{{\"root_cause\":[{{\"type\":\"{ty}\",\"reason\":\"{reason}\"}}],\"type\":\"{ty}\",\"reason\":\"{reason}\"}},\"status\":{status}}}"
    );
    json_resp(status, body)
}

fn render_snapshot_list(manifests: &[SnapshotManifest], verbose: bool) -> String {
    let items: Vec<String> = manifests
        .iter()
        .map(|m| {
            if verbose {
                m.to_opensearch_json()
            } else {
                m.to_opensearch_json_lite()
            }
        })
        .collect();
    format!("{{\"snapshots\":[{}]}}", items.join(","))
}

fn repo_glob(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut pi, mut ni) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ni < n.len() {
        if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ni;
            pi += 1;
        } else if pi < p.len() && p[pi] == n[ni] {
            pi += 1;
            ni += 1;
        } else if let Some(sp) = star {
            pi = sp + 1;
            mark += 1;
            ni = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

fn flag(ctx: &HttpRequestContext, key: &str, default: bool) -> bool {
    ctx.query
        .extra
        .get(key)
        .map_or(default, |v| v == "true" || v == "1")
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

fn is_dedicated_voting_only(roles: &[String]) -> bool {
    let has_voting = roles.iter().any(|r| r == "voting_only");
    let has_data = roles.iter().any(|r| r == "data");
    has_voting && !has_data
}

fn is_verify_target(roles: &[String]) -> bool {
    if is_dedicated_voting_only(roles) {
        return false;
    }
    roles
        .iter()
        .any(|r| matches!(r.as_str(), "cluster_manager" | "master" | "data"))
}

async fn verify_all_nodes(
    engine: &SingleNodeEngine,
    repo_name: &str,
    settings_json: Option<&str>,
) -> Result<quorix_plugins::snapshot::repo::RepositoryVerifyResult, SnapshotError> {
    use quorix_plugins::snapshot::repo::{RepositoryError, RepositoryVerifyResult, VerifiedNode};

    let snap_engine = engine.snapshot_engine();
    let cluster = engine.cluster();
    let local = engine.local_node();
    let targets: Vec<Arc<quorix_common::ClusterNode>> = if cluster.is_clustered() {
        let state = engine.metadata_store().current_state();
        let mut nodes: Vec<_> = state
            .nodes
            .values()
            .filter(|n| n.present && is_verify_target(&n.roles))
            .cloned()
            .collect();
        nodes.sort_by(|a, b| a.id.cmp(&b.id));
        if nodes.is_empty() {
            vec![local.clone()]
        } else {
            nodes
        }
    } else {
        vec![local.clone()]
    };

    let seed = snap_engine.start_verify_repository(repo_name).await?;
    let mut set = tokio::task::JoinSet::new();
    for (slot, node) in targets.iter().cloned().enumerate() {
        let cluster = Arc::clone(&cluster);
        let snap_engine = Arc::clone(snap_engine);
        let local_id = local.id.clone();
        let repo_name = repo_name.to_owned();
        let seed = seed.clone();
        let settings_json = settings_json.map(str::to_owned);
        set.spawn(async move {
            let res = if node.id == local_id {
                snap_engine
                    .verify_repository_node(&repo_name, &seed, node.id.as_str(), &node.name)
                    .await
                    .map_err(|e| e.to_string())
            } else {
                cluster
                    .verify_repository_node(&node.id, &repo_name, &seed, settings_json.as_deref())
                    .await
                    .map_err(|e| e.to_string())
            };
            (slot, node, res)
        });
    }
    type VerifyOutcome = (Arc<quorix_common::ClusterNode>, Result<(), String>);
    let mut outcomes: Vec<Option<VerifyOutcome>> = vec![None; targets.len()];
    while let Some(joined) = set.join_next().await {
        if let Ok((slot, node, res)) = joined {
            outcomes[slot] = Some((node, res));
        }
    }

    let mut errors: Vec<String> = Vec::new();
    let mut verified: Vec<VerifiedNode> = Vec::with_capacity(targets.len());
    for (node, res) in outcomes.into_iter().flatten() {
        match res {
            Ok(()) => verified.push(VerifiedNode {
                id: node.id.as_str().to_owned(),
                name: node.name.clone(),
            }),
            Err(reason) => errors.push(format!("[[{}]({})] {reason}", node.name, node.id.as_str())),
        }
    }

    // Always delete the test directory, even when one or more nodes failed.
    let cleanup = snap_engine.end_verify_repository(repo_name, &seed).await;

    if !errors.is_empty() {
        return Err(SnapshotError::Repository(RepositoryError::Store(format!(
            "[{repo_name}] {}",
            errors.join("; ")
        ))));
    }
    cleanup?;
    Ok(RepositoryVerifyResult { nodes: verified })
}

/// Unregisters one repository and answers for it.
async fn delete_repository(
    engine: &Arc<SingleNodeEngine>,
    snap_engine: &Arc<quorix_plugins::SnapshotEngine>,
    repo_name: &str,
) -> QuorixResult<Resp> {
    let key =
        crate::state_follow::custom_key(crate::durable_state::KIND_SNAPSHOT_REPOSITORY, repo_name);
    let gate = engine.follow.custom_gates.acquire_async(&key).await;
    let stamp = engine.prepare_custom_key_and_follow(
        &gate,
        crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
        repo_name,
        |raw| {
            engine.apply_snapshot_repo_raw(repo_name, raw);
            Ok(())
        },
    )?;
    Ok(match snap_engine.repositories().delete(repo_name) {
        Ok(_prev) => {
            engine.commit_custom_under_gate(
                &gate,
                crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                repo_name,
                None,
                stamp,
                |raw| {
                    engine.apply_snapshot_repo_raw(repo_name, raw);
                    Ok(())
                },
            )?;
            json_resp(200, "{\"acknowledged\":true}".to_owned())
        }
        Err(e) => {
            if engine.unreadable_snapshot_repo_error(repo_name).is_some() {
                engine
                    .unreadable_snapshot_repos
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(repo_name);
                engine.commit_custom_under_gate(
                    &gate,
                    crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                    repo_name,
                    None,
                    stamp,
                    |raw| {
                        engine.apply_snapshot_repo_raw(repo_name, raw);
                        Ok(())
                    },
                )?;
                return Ok(json_resp(200, "{\"acknowledged\":true}".to_owned()));
            }
            snap_err_resp(&SnapshotError::Repository(e))
        }
    })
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

    if let Some(resp) = crate::snapshot_node::dispatch_node_call(engine, ctx).await {
        return Some(Ok(resp));
    }
    let snap_engine = engine.snapshot_engine();
    let snap_backend = EngineSnapshotBackend::new(
        Arc::clone(engine),
        crate::node_fanout::forwarded_headers(&ctx.headers),
    );
    let op = ctx.matched.route.operation_group;

    let resp = match op {
        "snapshot.get_repository" => {
            let requested = param(ctx, "repository").filter(|n| !matches!(*n, "_all" | "*" | ""));
            if let Some(patterns) = requested
                && patterns.contains(['*', ','])
            {
                let wanted: Vec<&str> = patterns.split(',').map(str::trim).collect();
                let mut out = String::from("{");
                let mut first = true;
                for repo in snap_engine.repositories().list() {
                    if wanted.iter().any(|w| repo_glob(w, &repo.name)) {
                        if !first {
                            out.push(',');
                        }
                        first = false;
                        out.push_str(&format!(
                            "\"{}\":{}",
                            escape_json(&repo.name),
                            repo.to_json()
                        ));
                    }
                }
                out.push('}');
                json_resp(200, out)
            } else if let Some(repo_name) = requested {
                match snap_engine.repositories().get(repo_name) {
                    Ok(repo) => {
                        let body =
                            format!("{{\"{}\":{}}}", escape_json(&repo.name), repo.to_json());
                        json_resp(200, body)
                    }
                    Err(e) => {
                        if let Some(reason) = engine.unreadable_snapshot_repo_error(repo_name) {
                            return Some(Ok(snap_err_resp(&SnapshotError::Invalid(format!(
                                "snapshot repository [{repo_name}] cannot be used by this version: {reason}"
                            )))));
                        }
                        snap_err_resp(&SnapshotError::Repository(e))
                    }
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
            let verify = flag(ctx, "verify", true);
            let key = crate::state_follow::custom_key(
                crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                repo_name,
            );
            let gate = engine.follow.custom_gates.acquire_async(&key).await;
            let stamp = match engine.prepare_custom_key_and_follow(
                &gate,
                crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                repo_name,
                |raw| {
                    engine.apply_snapshot_repo_raw(repo_name, raw);
                    Ok(())
                },
            ) {
                Ok(stamp) => stamp,
                Err(err) => return Some(Err(err)),
            };
            match snap_engine
                .repositories()
                .create_from_json(repo_name, &ctx.effective_body)
            {
                Ok(_) => {
                    let body = String::from_utf8_lossy(&ctx.effective_body).into_owned();
                    if verify
                        && let Err(err) = verify_all_nodes(engine, repo_name, Some(&body)).await
                    {
                        let committed = engine.store.current_state();
                        engine.apply_snapshot_repo_raw(
                            repo_name,
                            committed.custom_value(
                                crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                                repo_name,
                            ),
                        );
                        return Some(Ok(snap_err_resp(&err)));
                    }
                    match engine.commit_custom_under_gate(
                        &gate,
                        crate::durable_state::KIND_SNAPSHOT_REPOSITORY,
                        repo_name,
                        Some(body),
                        stamp,
                        |raw| {
                            engine.apply_snapshot_repo_raw(repo_name, raw);
                            Ok(())
                        },
                    ) {
                        Ok(()) => json_resp(200, "{\"acknowledged\":true}".to_owned()),
                        Err(err) => return Some(Err(err)),
                    }
                }
                Err(e) => snap_err_resp(&SnapshotError::Repository(e)),
            }
        }
        "snapshot.delete_repository" => {
            let Some(requested) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            // A pattern names the repositories it matches; the lone `*` may match none.
            let names: Vec<String> = if requested.contains(['*', ',']) {
                let wanted: Vec<&str> = requested.split(',').map(str::trim).collect();
                let mut found: Vec<String> = snap_engine
                    .repositories()
                    .list()
                    .into_iter()
                    .filter(|repo| wanted.iter().any(|w| repo_glob(w, &repo.name)))
                    .map(|repo| repo.name)
                    .collect();
                if found.is_empty() && requested != "*" {
                    found.push(requested.to_owned());
                }
                found
            } else {
                vec![requested.to_owned()]
            };
            let mut answer = json_resp(200, "{\"acknowledged\":true}".to_owned());
            for name in &names {
                match delete_repository(engine, snap_engine, name).await {
                    Ok(done) if done.status().is_success() => {}
                    Ok(refused) => {
                        answer = refused;
                        break;
                    }
                    Err(err) => return Some(Err(err)),
                }
            }
            answer
        }
        "snapshot.verify_repository" => {
            let Some(repo_name) = param(ctx, "repository") else {
                return Some(Ok(snap_err_resp(&SnapshotError::Invalid(
                    "missing repository parameter".to_owned(),
                ))));
            };
            match verify_all_nodes(engine, repo_name, None).await {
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
            let mut req = match CreateSnapshotRequest::from_json(&ctx.effective_body, wait) {
                Ok(r) => r,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            if flag(ctx, "ignore_unavailable", false) {
                req.ignore_unavailable = true;
            }
            match snap_engine
                .create_snapshot(repo_name, snap_name, &req, &snap_backend)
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
            let verbose = flag(ctx, "verbose", true);
            match snap_engine.get_snapshots(repo_name, snap_name).await {
                Ok(snaps) => json_resp(200, render_snapshot_list(&snaps, verbose)),
                Err(SnapshotError::SnapshotMissing { .. })
                    if flag(ctx, "ignore_unavailable", false) =>
                {
                    json_resp(200, "{\"snapshots\":[]}".to_owned())
                }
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
                Ok(_) => json_resp(200, "{\"acknowledged\":true}".to_owned()),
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
            let mut req = match RestoreRequest::from_json(&ctx.effective_body) {
                Ok(r) => r,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            req.wait_for_completion = wait_for_completion(ctx);
            match snap_engine
                .restore_snapshot(
                    repo_name,
                    snap_name,
                    &req,
                    &snap_backend,
                    Some(engine.plugin_registry().as_ref()),
                )
                .await
            {
                Ok(result) if req.wait_for_completion => json_resp(200, result.to_json()),
                Ok(_) => json_resp(200, "{\"accepted\":true}".to_owned()),
                Err(e) => snap_err_resp(&e),
            }
        }
        "snapshot.status" => {
            let repo_filter = param(ctx, "repository");
            let snap_filter = param(ctx, "snapshot");
            let snaps = match snap_engine.list_status(repo_filter, snap_filter).await {
                Ok(snaps) => snaps,
                Err(e) => return Some(Ok(snap_err_resp(&e))),
            };
            let exact = snap_filter
                .filter(|f| !f.is_empty() && *f != "_all" && !f.contains(['*', '?', ',']));
            if let (Some(name), Some(repo)) = (exact, repo_filter)
                && snaps.is_empty()
                && !flag(ctx, "ignore_unavailable", false)
            {
                return Some(Ok(snap_err_resp(&SnapshotError::SnapshotMissing {
                    repository: repo.to_owned(),
                    snapshot: name.to_owned(),
                })));
            }
            let items: Vec<String> = snaps.iter().map(|m| m.to_status_json()).collect();
            json_resp(200, format!("{{\"snapshots\":[{}]}}", items.join(",")))
        }
        _ => return None,
    };

    Some(Ok(resp))
}
