//! HTTP handlers for `dangling_indices` (3 ops), `cluster.allocation_explain`, and
//! `cluster.reroute`.
//!
//! Uses streaming `parse_document_dedup` SAX parsing and `json_out` writers with zero JSON DOM
//! allocations.

use std::fmt::Write as _;

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_cluster::{
    AllocationExplanation, AllocationFilter, NodeAllocationInfo, RerouteCommand,
    ShardAllocationState, ShardPlacement,
};
use quorix_common::{QuorixError, QuorixResult, ShardState};

use crate::cluster_view::ClusterView;
use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};
use crate::params::percent_decode_query_component;
use crate::sax::{ArenaValue, DedupObject, DocArenaPool, parse_document_dedup};
use crate::server::{FullBytesBody, HttpRequestContext};

type Resp = Response<FullBytesBody>;

const JSON_CONTENT_TYPE: &str = "application/json; charset=UTF-8";

/// Dispatches `dangling_indices.*`, `cluster.allocation_explain`, and `cluster.reroute`.
pub(crate) async fn dispatch_cluster_alloc(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "dangling_indices.list_dangling_indices" => Some(op_list_dangling(engine, info)),
        "dangling_indices.import_dangling_index" => Some(op_import_dangling(engine, ctx)),
        "dangling_indices.delete_dangling_index" => Some(op_delete_dangling(engine, ctx)),
        "cluster.allocation_explain" => Some(op_allocation_explain(engine, ctx)),
        "cluster.reroute" => Some(op_reroute(engine, info, ctx).await),
        _ => None,
    }
}

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(JSON_CONTENT_TYPE));
    resp
}

fn query_bool(query: Option<&str>, key: &str, default: bool) -> bool {
    let Some(q) = query else {
        return default;
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, "true"));
        let k = percent_decode_query_component(raw_k).unwrap_or_else(|_| raw_k.to_owned());
        if k == key {
            let v = percent_decode_query_component(raw_v).unwrap_or_else(|_| raw_v.to_owned());
            return matches!(v.as_str(), "true" | "1" | "yes" | "");
        }
    }
    default
}

fn path_param<'a>(ctx: &'a HttpRequestContext, name: &str) -> QuorixResult<&'a str> {
    ctx.matched
        .param(name)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn arena_str<'a>(obj: &'a DedupObject<'a>, key: &str) -> Option<&'a str> {
    match obj.get(key) {
        Some(ArenaValue::Str(s)) => Some(*s),
        _ => None,
    }
}

fn arena_u32(obj: &DedupObject<'_>, key: &str) -> Option<u32> {
    match obj.get(key) {
        Some(ArenaValue::Number(n)) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
        _ => None,
    }
}

fn arena_bool(obj: &DedupObject<'_>, key: &str) -> Option<bool> {
    match obj.get(key) {
        Some(ArenaValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

/// Nodes and copies as the cluster state holds them.
fn snapshot_of_cluster(view: &ClusterView) -> (Vec<NodeAllocationInfo>, Vec<ShardPlacement>) {
    let total = 100u64 * 1024 * 1024 * 1024;
    let nodes = view
        .nodes()
        .iter()
        .map(|node| {
            // Every node answers with the same numbers: the disk use of other nodes is not known
            // here, so none is counted.
            let used = 0u64;
            NodeAllocationInfo {
                node_id: node.id.clone(),
                name: node.name.clone(),
                attributes: node.attributes.clone(),
                disk_usage_ratio: used as f64 / total as f64,
                total_disk_bytes: total,
                free_disk_bytes: total - used,
                is_data_node: node.is_data(),
            }
        })
        .collect();
    let mut placements = Vec::new();
    for index in view.indices() {
        for routing in &index.routing {
            let Some(node) = &routing.node_id else {
                continue;
            };
            placements.push(ShardPlacement {
                index: index.name.clone(),
                shard_id: routing.shard_id.as_u32(),
                primary: routing.primary,
                node_id: node.clone(),
                state: match routing.state {
                    ShardState::Started => ShardAllocationState::Started,
                    ShardState::Initializing => ShardAllocationState::Initializing,
                    ShardState::Relocating => ShardAllocationState::Relocating,
                    ShardState::Unassigned => ShardAllocationState::Unassigned,
                },
            });
        }
    }
    (nodes, placements)
}

fn op_list_dangling(engine: &SingleNodeEngine, info: &NodeHandshakeInfo) -> QuorixResult<Resp> {
    let list = engine.dangling_indices().list_dangling();
    let mut out = Vec::with_capacity(160 + list.len() * 128);
    out.extend_from_slice(
        b"{\"_nodes\":{\"total\":1,\"successful\":1,\"failed\":0},\"cluster_name\":",
    );
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"dangling_indices\":[");
    for (i, item) in list.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(&mut out, "index_name");
        write_json_str(&mut out, &item.index_name);
        out.push(b',');
        write_key(&mut out, "index_uuid");
        write_json_str(&mut out, &item.index_uuid);
        out.push(b',');
        write_key(&mut out, "creation_date_millis");
        write_u64(&mut out, item.creation_date_millis);
        out.push(b',');
        write_key(&mut out, "node_ids");
        out.push(b'[');
        for (j, nid) in item.node_ids.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(&mut out, nid);
        }
        out.extend_from_slice(b"]}");
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_import_dangling(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let uuid = path_param(ctx, "index_uuid")?;
    let accept_data_loss = query_bool(ctx.uri.query(), "accept_data_loss", false);
    let imported = engine
        .dangling_indices()
        .import_dangling(uuid, accept_data_loss)?;

    if !engine.exists_index(&imported.index_name) {
        let _ = engine.create_index(&imported.index_name, b"");
    }

    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"index\":");
    write_json_str(&mut out, &imported.index_name);
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn op_delete_dangling(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let uuid = path_param(ctx, "index_uuid")?;
    let accept_data_loss = query_bool(ctx.uri.query(), "accept_data_loss", false);
    let _deleted = engine
        .dangling_indices()
        .delete_dangling(uuid, accept_data_loss)?;

    Ok(ok_json(StatusCode::OK, b"{\"acknowledged\":true}".to_vec()))
}

/// `2026-12-23T04:00:00.000Z` for a time in milliseconds since the epoch.
pub(crate) fn iso_utc(ms: u64) -> String {
    let days = i64::try_from(ms / 86_400_000).unwrap_or(0);
    let day_ms = ms % 86_400_000;
    // Civil date from days since 1970-01-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        day_ms / 3_600_000,
        day_ms % 3_600_000 / 60_000,
        day_ms % 60_000 / 1_000,
        day_ms % 1_000
    )
}

fn op_allocation_explain(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let view = ClusterView::of(engine);
    let (nodes, placements) = snapshot_of_cluster(&view);

    // Without a shard in the request the first copy that has no node is explained.
    let mut target: Option<(String, u32, bool)> = None;
    if !ctx.body.is_empty() {
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(ctx.body.as_ref(), &mut pool)?;
        if let Some(field) = parsed
            .root
            .iter()
            .find(|field| !matches!(field.key, "index" | "shard" | "primary" | "current_node"))
        {
            return Err(unfit_content(
                format!("[cluster/allocation/explain] unknown field [{}]", field.key),
                None,
            ));
        }
        let index = arena_str(&parsed.root, "index");
        let shard = arena_u32(&parsed.root, "shard");
        let primary = arena_bool(&parsed.root, "primary");
        target = match (index, shard, primary) {
            (Some(index), Some(shard), Some(primary)) => Some((index.to_owned(), shard, primary)),
            (None, None, None) if parsed.root.get("current_node").is_none() => None,
            _ => {
                let missing = [
                    (index.is_none(), "index"),
                    (shard.is_none(), "shard"),
                    (primary.is_none(), "primary"),
                ];
                let mut reason = "Validation Failed: ".to_owned();
                for (number, (_, name)) in missing.iter().filter(|(absent, _)| *absent).enumerate()
                {
                    let _ = write!(reason, "{}: {name} must be specified;", number + 1);
                }
                return Err(QuorixError::ActionRequestValidation { reason });
            }
        };
    }
    let (index, shard, primary) = match target {
        Some(t) => t,
        None => view
            .indices()
            .iter()
            .find_map(|index| {
                index
                    .routing
                    .iter()
                    .find(|r| r.node_id.is_none())
                    .map(|r| (index.name.clone(), r.shard_id.as_u32(), r.primary))
            })
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "unable to find any unassigned shards to explain".to_owned(),
            })?,
    };
    let known = view
        .index(&index)
        .ok_or_else(|| QuorixError::IndexNotFound {
            index: index.clone(),
            index_uuid: None,
        })?;
    if !known.routing.iter().any(|r| r.shard_id.as_u32() == shard) {
        return Err(QuorixError::Typed {
            status: 404,
            error_type: "shard_not_found_exception".to_owned(),
            reason: "no such shard".to_owned(),
            caused_by: None,
        });
    }
    if !known
        .routing
        .iter()
        .any(|r| r.shard_id.as_u32() == shard && r.primary == primary)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "unable to find the {} copy of shard [{shard}] of index [{index}] to explain",
                if primary { "primary" } else { "replica" }
            ),
        });
    }
    let include_disk = query_bool(ctx.uri.query(), "include_disk_info", false);
    let include_yes = query_bool(ctx.uri.query(), "include_yes_decisions", false);
    let mut explanation = engine.shard_allocator().explain_allocation(
        &index,
        shard,
        primary,
        &nodes,
        &placements,
        &AllocationFilter::default(),
    );
    // Names the copy that keeps a second one away from its node.
    for decision in &mut explanation.node_allocation_decisions {
        let held = known.routing.iter().find(|r| {
            r.shard_id.as_u32() == shard
                && r.node_id.as_ref().map(quorix_common::NodeId::as_str)
                    == Some(decision.node_id.as_str())
        });
        let Some((copy, node)) = held.and_then(|c| c.node_id.as_ref().map(|n| (c, n))) else {
            continue;
        };
        for decider in &mut decision.deciders {
            if decider.decider == "same_shard" {
                decider.explanation = format!(
                    "a copy of this shard is already allocated to this node [[{index}][{shard}], node[{}], [{}], s[{}], a[id={}]]",
                    node.as_str(),
                    if copy.primary { "P" } else { "R" },
                    copy.state.as_str(),
                    crate::cluster_report::allocation_id(known, shard, node)
                );
            }
        }
    }

    let refused = refuse_by_deciders(engine, &view, known, shard, primary, &mut explanation);
    if primary
        && let Some(meta) = engine
            .metadata_store()
            .current_state()
            .index_by_name(&index)
        && let Some(alloc) = meta.unit_allocation(shard)
        && let Some(floor) = alloc.history_floor
    {
        let key = quorix_common::ShardKey::new(meta.uuid, shard);
        let own_local = engine.checkpoints_of(key).ok().map(|cp| cp.local);
        let below_floor = own_local.is_none_or(|local| local < floor);
        if below_floor {
            let holder = alloc
                .history_floor_holder
                .as_ref()
                .map_or("unknown", quorix_common::NodeId::as_str);
            let local_text = own_local.map_or_else(|| "none".to_owned(), |v| v.to_string());
            explanation.can_allocate = "no".to_owned();
            let reason = format!(
                "shard history_floor is [{floor}] (holder [{holder}]), own local_checkpoint is [{local_text}]; wait for a copy at or above [{floor}] or run allocate_stale_primary with accept_data_loss: true"
            );
            explanation.unassigned_info = Some(reason.clone());
            explanation.allocate_explanation = reason;
        }
    }

    let current = placements
        .iter()
        .find(|p| p.index == index && p.shard_id == shard && p.primary == primary)
        .map(|p| (p.node_id.clone(), p.state));
    let closed = if primary {
        engine.failed_shards_of(known.uuid)
    } else {
        Vec::new()
    };
    let failed = closed
        .into_iter()
        .find(|(unit, _)| *unit == shard)
        .map(|(_, closed)| (closed.reason, closed.tries));
    if failed.is_some() {
        explanation.can_allocate = "no".to_owned();
        explanation.unassigned_info = Some("ALLOCATION_FAILED".to_owned());
        explanation.allocate_explanation = "cannot allocate because allocation is not permitted to any of the nodes that hold an in-sync shard copy".to_owned();
    }

    let mut out = Vec::with_capacity(512);
    write_explanation_json(
        &mut out,
        &explanation,
        &view,
        current.as_ref(),
        include_disk,
        include_yes,
        (
            refused || failed.is_some(),
            failed
                .as_ref()
                .map(|(reason, tries)| (reason.as_str(), *tries)),
        ),
    );
    Ok(ok_json(StatusCode::OK, out))
}

/// Adds what the enable, filter and shard limit deciders say against the nodes to the
/// explanation of a copy that has no node. Returns whether a decider refused a node.
fn refuse_by_deciders(
    engine: &SingleNodeEngine,
    view: &ClusterView,
    known: &crate::cluster_view::IndexView,
    shard: u32,
    primary: bool,
    explanation: &mut AllocationExplanation,
) -> bool {
    let unassigned = known
        .routing
        .iter()
        .any(|r| r.shard_id.as_u32() == shard && r.primary == primary && r.node_id.is_none());
    let state = engine.metadata_store().current_state();
    // A copy that is placed is judged by the filters only, and only where the planner of the
    // cluster state moves copies, that is with two data nodes or more.
    if !unassigned && view.data_node_count() < 2 {
        return false;
    }
    let Some(meta) = state.index_by_name(&known.name) else {
        return false;
    };
    let mut refused = false;
    for decision in &mut explanation.node_allocation_decisions {
        let Some(node) = quorix_common::NodeId::new(&decision.node_id)
            .ok()
            .and_then(|id| view.node(&id).cloned())
        else {
            continue;
        };
        for (decider, text) in engine.allocation_refusals(meta, &node, primary) {
            if !unassigned && decider != "filter" {
                continue;
            }
            decision.deciders.push(quorix_cluster::DeciderResult {
                decider: decider.to_owned(),
                decision: quorix_cluster::DeciderDecision::No,
                explanation: text,
            });
            decision.node_decision = quorix_cluster::DeciderDecision::No;
            refused = true;
        }
    }
    if refused
        && unassigned
        && explanation
            .node_allocation_decisions
            .iter()
            .all(|d| d.node_decision == quorix_cluster::DeciderDecision::No)
    {
        "no".clone_into(&mut explanation.can_allocate);
        "cannot allocate because allocation is not permitted to any of the nodes"
            .clone_into(&mut explanation.allocate_explanation);
    }
    refused
}

async fn op_reroute(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let dry_run = query_bool(ctx.uri.query(), "dry_run", false);
    let retry_failed = query_bool(ctx.uri.query(), "retry_failed", false);
    let explain = query_bool(ctx.uri.query(), "explain", false);

    // Before the answer is built, which then shows what the try has opened.
    if retry_failed && !dry_run && !engine.cluster().is_clustered() {
        engine.retry_closed_shards().await?;
    }

    let mut commands = Vec::new();
    if !ctx.body.is_empty() {
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(ctx.body.as_ref(), &mut pool)?;
        if let Some(ArenaValue::Array(items)) = parsed.root.get("commands") {
            for item in items.iter() {
                let ArenaValue::Object(cmd_obj) = item else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "reroute commands must be JSON objects".to_owned(),
                    });
                };
                commands.push(parse_reroute_command(cmd_obj)?);
            }
        }
    }

    let initial_view = ClusterView::of(engine);
    // Validate every command sequentially against an evolving simulated state so:
    // - without `explain`, a later refusal leaves the cluster state untouched;
    // - dependent commands (e.g. `allocate_empty_primary` followed by `allocate_replica`) see
    //   the earlier command's effect;
    // - `allocate_stale_primary` probes the target node for local shard data (also for `dry_run`).
    let mut simulated = (*initial_view.state).clone();
    let mut prepared: Vec<
        Result<(quorix_common::ClusterStateDelta, RerouteDecision), RerouteFailure>,
    > = Vec::with_capacity(commands.len());
    for (idx, command) in commands.iter().enumerate() {
        let defer_replicas = has_following_allocate_replica(&commands[idx + 1..], command);
        let outcome =
            prepare_command(engine, &initial_view, &simulated, command, defer_replicas).await;
        match outcome {
            Ok((delta, decision)) => match simulated.apply_delta_pure(delta.clone()) {
                Ok(transition) => {
                    simulated = transition.next_state;
                    prepared.push(Ok((delta, decision)));
                }
                Err(err) => {
                    let failure = format_command_error(command, &simulated, err);
                    if !explain {
                        return Err(*failure.error);
                    }
                    prepared.push(Err(failure));
                }
            },
            Err(failure) => {
                if !explain {
                    return Err(*failure.error);
                }
                prepared.push(Err(failure));
            }
        }
    }

    // With `explain=true`, a failed follow-up `allocate_replica` must not leave an earlier
    // `allocate_*_primary` with `defer_replicas: true` (which would keep replicas unassigned).
    if explain {
        let ok_targets: Vec<Option<(quorix_common::IndexUuid, u32)>> = prepared
            .iter()
            .map(|item| match item {
                Ok((
                    quorix_common::ClusterStateDelta::AllocateReplica {
                        index_uuid, shard, ..
                    },
                    _,
                )) => Some((*index_uuid, *shard)),
                _ => None,
            })
            .collect();
        for (idx, item) in prepared.iter_mut().enumerate() {
            if let Ok((
                quorix_common::ClusterStateDelta::AllocatePrimary {
                    index_uuid,
                    shard,
                    defer_replicas,
                    ..
                },
                _,
            )) = item
                && *defer_replicas
                && !ok_targets[idx + 1..].contains(&Some((*index_uuid, *shard)))
            {
                *defer_replicas = false;
            }
        }
    }

    let mut verdicts: Vec<Result<RerouteDecision, RerouteFailure>> =
        Vec::with_capacity(prepared.len());
    if dry_run {
        for item in prepared {
            verdicts.push(item.map(|(_, decision)| decision));
        }
    } else {
        let ok_count = prepared.iter().filter(|item| item.is_ok()).count();
        let use_batch = ok_count > 1
            && initial_view.state.placement_version >= quorix_common::HISTORY_PLACEMENT_VERSION;
        if use_batch {
            let mut batch_cmds = Vec::with_capacity(ok_count);
            let mut ok_positions = Vec::with_capacity(ok_count);
            let mut ok_decisions = Vec::with_capacity(ok_count);
            for (idx, item) in prepared.into_iter().enumerate() {
                match item {
                    Ok((delta, decision)) => {
                        batch_cmds.push(delta);
                        ok_positions.push(idx);
                        ok_decisions.push(decision);
                    }
                    Err(failure) => {
                        verdicts.push(Err(failure));
                    }
                }
            }
            let batch_delta = quorix_common::ClusterStateDelta::RerouteBatch {
                commands: batch_cmds,
            };
            match engine.metadata_store().apply_delta_sync(batch_delta) {
                Ok(_) => {
                    engine.apply_cluster_state()?;
                    let mut rebuilt: Vec<Option<Result<RerouteDecision, RerouteFailure>>> =
                        (0..commands.len()).map(|_| None).collect();
                    for (pos, decision) in ok_positions.into_iter().zip(ok_decisions) {
                        rebuilt[pos] = Some(Ok(decision));
                    }
                    let mut err_iter = verdicts.into_iter();
                    verdicts = rebuilt
                        .into_iter()
                        .map(|slot| slot.unwrap_or_else(|| err_iter.next().expect("err slot")))
                        .collect();
                }
                Err(err) => {
                    let current = engine.metadata_store().current_state();
                    let first_cmd = &commands[ok_positions[0]];
                    let failure = format_command_error(first_cmd, &current, err);
                    if !explain {
                        return Err(*failure.error);
                    }
                    let mut rebuilt: Vec<Option<Result<RerouteDecision, RerouteFailure>>> =
                        (0..commands.len()).map(|_| None).collect();
                    for pos in ok_positions {
                        rebuilt[pos] = Some(Err(RerouteFailure::from_error(
                            default_decider_name(&commands[pos]),
                            failure.explanation.clone(),
                            (*failure.error).clone(),
                        )));
                    }
                    let mut err_iter = verdicts.into_iter();
                    verdicts = rebuilt
                        .into_iter()
                        .map(|slot| slot.unwrap_or_else(|| err_iter.next().expect("err slot")))
                        .collect();
                }
            }
        } else {
            let mut applied_any = false;
            for (command, item) in commands.iter().zip(prepared) {
                match item {
                    Ok((delta, decision)) => {
                        match engine.metadata_store().apply_delta_sync(delta) {
                            Ok(_) => {
                                applied_any = true;
                                verdicts.push(Ok(decision));
                            }
                            Err(err) => {
                                let current = engine.metadata_store().current_state();
                                let failure = format_command_error(command, &current, err);
                                if !explain {
                                    if applied_any {
                                        let _ = engine.apply_cluster_state();
                                    }
                                    return Err(*failure.error);
                                }
                                verdicts.push(Err(failure));
                            }
                        }
                    }
                    Err(failure) => verdicts.push(Err(failure)),
                }
            }
            if applied_any {
                engine.apply_cluster_state()?;
            }
        }
    }

    let view = if dry_run && !commands.is_empty() {
        ClusterView::from_parts_placed(
            std::sync::Arc::new(simulated),
            engine.local_node(),
            engine.cluster().cluster_manager(),
            Some(&engine.placement()),
        )
    } else {
        ClusterView::of(engine)
    };
    let mut out = Vec::with_capacity(512);
    let uuid = view.cluster_uuid(&info.cluster_uuid);
    let metrics: Option<Vec<String>> = ctx.query.extra.get("metric").map(|raw| {
        raw.split(',')
            .map(|m| m.trim().to_owned())
            .filter(|m| !m.is_empty())
            .collect()
    });
    // Without `metric` everything but the metadata is returned, as OpenSearch does.
    let want = |name: &str| match &metrics {
        None => name != "metadata",
        Some(list) => list.iter().any(|m| m == "_all" || m == name),
    };
    out.extend_from_slice(b"{\"acknowledged\":true,\"state\":{\"cluster_uuid\":");
    write_json_str(&mut out, &uuid);
    if want("version") {
        out.extend_from_slice(b",\"version\":");
        write_u64(&mut out, view.state.state_version);
        out.extend_from_slice(b",\"state_uuid\":");
        write_json_str(&mut out, &uuid);
    }
    let manager = |out: &mut Vec<u8>| match view.manager_node() {
        Some(node) => write_json_str(out, node.id.as_str()),
        None => out.extend_from_slice(b"null"),
    };
    if want("master_node") {
        out.extend_from_slice(b",\"master_node\":");
        manager(&mut out);
    }
    if want("cluster_manager_node") {
        out.extend_from_slice(b",\"cluster_manager_node\":");
        manager(&mut out);
    }
    if want("blocks") {
        out.push(b',');
        crate::cluster_report::write_blocks(&mut out, &view);
    }
    if want("nodes") {
        out.push(b',');
        crate::cluster_report::write_state_nodes(&mut out, &view);
    }
    if want("metadata") {
        out.extend_from_slice(b",\"metadata\":{\"cluster_uuid\":");
        write_json_str(&mut out, &uuid);
        out.extend_from_slice(b",\"templates\":{},\"indices\":{}}");
    }
    let indices = view.select(None);
    if want("routing_table") {
        out.push(b',');
        crate::cluster_report::write_routing_table(&mut out, &indices);
    }
    if want("routing_nodes") {
        out.push(b',');
        crate::cluster_report::write_routing_nodes(&mut out, &view, &indices);
    }
    out.push(b'}');
    if explain {
        out.extend_from_slice(b",\"explanations\":[");
        for (i, (command, verdict)) in commands.iter().zip(&verdicts).enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_command_explanation(&mut out, command, verdict);
        }
        out.push(b']');
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

struct RerouteDecision {
    decider: &'static str,
    explanation: String,
}

struct RerouteFailure {
    decider: &'static str,
    explanation: String,
    error: Box<QuorixError>,
}

impl RerouteFailure {
    fn illegal(decider: &'static str, reason: String) -> Self {
        Self {
            decider,
            explanation: reason.clone(),
            error: Box::new(QuorixError::IllegalArgument { reason }),
        }
    }

    fn from_error(decider: &'static str, explanation: String, error: QuorixError) -> Self {
        Self {
            decider,
            explanation,
            error: Box::new(error),
        }
    }
}

fn has_following_allocate_replica(rest: &[RerouteCommand], command: &RerouteCommand) -> bool {
    let (index, shard) = match command {
        RerouteCommand::AllocateStalePrimary { index, shard, .. }
        | RerouteCommand::AllocateEmptyPrimary { index, shard, .. } => (index, *shard),
        _ => return false,
    };
    rest.iter().any(|next| {
        matches!(
            next,
            RerouteCommand::AllocateReplica {
                index: next_index,
                shard: next_shard,
                ..
            } if next_index == index && *next_shard == shard
        )
    })
}

/// Resolves a node by id or name first, falling back to `ClusterView::resolve_nodes`.
fn resolve_command_node(
    view: &ClusterView,
    state: &quorix_common::ClusterState,
    text: &str,
) -> Result<quorix_common::NodeId, String> {
    if let Some(node) = state
        .nodes
        .values()
        .find(|node| node.id.as_str() == text || node.name == text)
    {
        return Ok(node.id.clone());
    }
    let matches = view.resolve_nodes(Some(text));
    match matches.as_slice() {
        [] => Err(format!("failed to resolve [{text}], no matching nodes")),
        [one] => Ok(one.id.clone()),
        _ => Err(format!(
            "failed to resolve [{text}], multiple matching nodes"
        )),
    }
}

fn default_decider_name(command: &RerouteCommand) -> &'static str {
    match command {
        RerouteCommand::Move { .. } => "move_allocation_command",
        RerouteCommand::Cancel { .. } => "cancel_allocation_command",
        RerouteCommand::AllocateReplica { .. } => "allocate_replica (allocation command)",
        RerouteCommand::AllocateStalePrimary { .. } => {
            "allocate_stale_primary (allocation command)"
        }
        RerouteCommand::AllocateEmptyPrimary { .. } => {
            "allocate_empty_primary (allocation command)"
        }
    }
}

/// Rewrites internal unit `0` back to the requested shard number for unsplit multi-shard indices
/// and extracts the decision explanation without the `[command] ` prefix for `explain=true`.
fn format_command_error(
    command: &RerouteCommand,
    state: &quorix_common::ClusterState,
    err: QuorixError,
) -> RerouteFailure {
    let (cmd, index, shard) = command_target(command);
    let display_err = if let Some(meta) = state.index_by_name(index)
        && !meta.is_split()
        && shard > 0
        && let QuorixError::IllegalArgument { reason } = err
    {
        QuorixError::IllegalArgument {
            reason: reason.replace(&format!("[{index}][0]"), &format!("[{index}][{shard}]")),
        }
    } else {
        err
    };
    let decider = default_decider_name(command);
    let raw = match &display_err {
        QuorixError::IllegalArgument { reason } => reason.clone(),
        QuorixError::IndexNotFound { index, .. } => format!("no such index [{index}]"),
        QuorixError::Typed { reason, .. } => reason.clone(),
        other => other.to_string(),
    };
    let prefix = format!("[{cmd}] ");
    let explanation = raw.strip_prefix(&prefix).unwrap_or(&raw).to_owned();
    RerouteFailure::from_error(decider, explanation, display_err)
}

fn resolve_index_and_unit(
    state: &quorix_common::ClusterState,
    index: &str,
    shard: u32,
) -> Result<(quorix_common::IndexUuid, u32), QuorixError> {
    let meta = state
        .index_by_name(index)
        .ok_or_else(|| QuorixError::IndexNotFound {
            index: index.to_owned(),
            index_uuid: None,
        })?;
    if shard >= meta.settings.number_of_shards {
        return Err(QuorixError::Typed {
            status: 404,
            error_type: "shard_not_found_exception".to_owned(),
            reason: "no such shard".to_owned(),
            caused_by: None,
        });
    }
    let unit = if meta.is_split() { shard } else { 0 };
    Ok((meta.uuid, unit))
}

/// No command changes a shard this node could not open: an empty primary would replace its
/// files, and a stale one cannot be read from them.
fn refuse_closed_shard(
    engine: &SingleNodeEngine,
    state: &quorix_common::ClusterState,
    command: &RerouteCommand,
) -> Result<(), String> {
    let (RerouteCommand::Move { index, shard, .. }
    | RerouteCommand::Cancel { index, shard, .. }
    | RerouteCommand::AllocateReplica { index, shard, .. }
    | RerouteCommand::AllocateStalePrimary { index, shard, .. }
    | RerouteCommand::AllocateEmptyPrimary { index, shard, .. }) = command;
    let Some(meta) = state.index_by_name(index) else {
        return Ok(());
    };
    match engine
        .failed_shards_of(meta.uuid)
        .into_iter()
        .find(|(unit, _)| unit == shard)
    {
        Some((_, closed)) => Err(format!(
            "[{index}][{shard}] could not be opened: {}. Delete the index and load it again, or repair its files and use retry_failed",
            closed.reason
        )),
        None => Ok(()),
    }
}

/// Validates and turns one reroute command into its cluster-state delta and YES explanation.
async fn prepare_command(
    engine: &SingleNodeEngine,
    initial_view: &ClusterView,
    state: &quorix_common::ClusterState,
    command: &RerouteCommand,
    defer_replicas: bool,
) -> Result<(quorix_common::ClusterStateDelta, RerouteDecision), RerouteFailure> {
    use quorix_common::ClusterStateDelta;
    let decider = default_decider_name(command);
    refuse_closed_shard(engine, state, command)
        .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
    match command {
        RerouteCommand::Move {
            index,
            shard,
            from_node,
            to_node,
        } => {
            let from_id = resolve_command_node(initial_view, state, from_node)
                .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
            let to_id = resolve_command_node(initial_view, state, to_node)
                .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
            let known = state.index_by_name(index).ok_or_else(|| {
                RerouteFailure::illegal(decider, format!("no such index [{index}]"))
            })?;
            let unit = if known.is_split() { *shard } else { 0 };
            Ok((
                ClusterStateDelta::MoveCopy {
                    index_uuid: known.uuid,
                    shard: unit,
                    from_node: from_id,
                    to_node: to_id,
                },
                RerouteDecision {
                    decider,
                    explanation: "the copy is moving as the command asked".to_owned(),
                },
            ))
        }
        RerouteCommand::Cancel {
            index, shard, node, ..
        } => {
            let node_id = resolve_command_node(initial_view, state, node)
                .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
            let known = state.index_by_name(index).ok_or_else(|| {
                RerouteFailure::illegal(decider, format!("no such index [{index}]"))
            })?;
            let unit = if known.is_split() { *shard } else { 0 };
            Ok((
                ClusterStateDelta::CancelMove {
                    index_uuid: known.uuid,
                    shard: unit,
                    node_id,
                },
                RerouteDecision {
                    decider,
                    explanation: "the copy is moving as the command asked".to_owned(),
                },
            ))
        }
        RerouteCommand::AllocateReplica { index, shard, node } => {
            let node_id = resolve_command_node(initial_view, state, node)
                .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
            let (uuid, unit) = resolve_index_and_unit(state, index, *shard)
                .map_err(|err| format_command_error(command, state, err))?;
            Ok((
                ClusterStateDelta::AllocateReplica {
                    index_uuid: uuid,
                    shard: unit,
                    node_id,
                },
                RerouteDecision {
                    decider,
                    explanation: "all deciders returned YES".to_owned(),
                },
            ))
        }
        RerouteCommand::AllocateStalePrimary {
            index,
            shard,
            node,
            accept_data_loss,
        } => {
            let meta = state.index_by_name(index).ok_or_else(|| {
                format_command_error(
                    command,
                    state,
                    QuorixError::IndexNotFound {
                        index: index.clone(),
                        index_uuid: None,
                    },
                )
            })?;
            if *shard >= meta.settings.number_of_shards {
                return Err(RerouteFailure::illegal(
                    decider,
                    format!("No data for shard [{shard}] of index [{index}] found on any node"),
                ));
            }
            let node_id = resolve_command_node(initial_view, state, node).map_err(|_| {
                RerouteFailure::illegal(
                    decider,
                    format!(
                        "No data for shard [{shard}] of index [{index}] found on node [{node}]"
                    ),
                )
            })?;
            let unit = if meta.is_split() { *shard } else { 0 };
            let target_node = state.nodes.get(&node_id);
            let can_probe = *accept_data_loss
                && target_node.is_some_and(|n| n.is_data() && n.present)
                && meta
                    .unit_allocation(unit)
                    .is_some_and(|a| a.primary.is_none());
            if can_probe {
                const STALE_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
                let probe = if node_id == engine.cluster().local_node_id() {
                    engine.local_shard_history_info(meta.uuid, &meta.name, unit)
                } else {
                    engine
                        .cluster()
                        .shard_history(&node_id, meta.uuid, &meta.name, unit, STALE_PROBE_TIMEOUT)
                        .await
                };
                if !matches!(probe, Ok(info) if info.has_data) {
                    return Err(RerouteFailure::illegal(
                        decider,
                        format!(
                            "No data for shard [{shard}] of index [{index}] found on node [{node}]"
                        ),
                    ));
                }
            }
            Ok((
                ClusterStateDelta::AllocatePrimary {
                    index_uuid: meta.uuid,
                    shard: unit,
                    node_id,
                    empty: false,
                    accept_data_loss: *accept_data_loss,
                    defer_replicas,
                },
                RerouteDecision {
                    decider,
                    explanation: "ignore deciders".to_owned(),
                },
            ))
        }
        RerouteCommand::AllocateEmptyPrimary {
            index,
            shard,
            node,
            accept_data_loss,
        } => {
            let node_id = resolve_command_node(initial_view, state, node)
                .map_err(|reason| RerouteFailure::illegal(decider, reason))?;
            let (uuid, unit) = resolve_index_and_unit(state, index, *shard)
                .map_err(|err| format_command_error(command, state, err))?;
            Ok((
                ClusterStateDelta::AllocatePrimary {
                    index_uuid: uuid,
                    shard: unit,
                    node_id,
                    empty: true,
                    accept_data_loss: *accept_data_loss,
                    defer_replicas,
                },
                RerouteDecision {
                    decider,
                    explanation: "ignore deciders".to_owned(),
                },
            ))
        }
    }
}

fn command_target(command: &RerouteCommand) -> (&'static str, &str, u32) {
    match command {
        RerouteCommand::Move { index, shard, .. } => ("move_allocation", index, *shard),
        RerouteCommand::Cancel { index, shard, .. } => ("cancel_allocation", index, *shard),
        RerouteCommand::AllocateReplica { index, shard, .. } => ("allocate_replica", index, *shard),
        RerouteCommand::AllocateStalePrimary { index, shard, .. } => {
            ("allocate_stale_primary", index, *shard)
        }
        RerouteCommand::AllocateEmptyPrimary { index, shard, .. } => {
            ("allocate_empty_primary", index, *shard)
        }
    }
}

fn unfit_content(reason: String, cause: Option<quorix_common::CausedBy>) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX),
        line: None,
        col: None,
        caused_by: cause.map(Box::new),
    }
}

fn write_command_explanation(
    out: &mut Vec<u8>,
    command: &RerouteCommand,
    verdict: &Result<RerouteDecision, RerouteFailure>,
) {
    let (name, index, shard, params): (&str, &str, u32, Vec<(&str, String)>) = match command {
        RerouteCommand::Move {
            index,
            shard,
            from_node,
            to_node,
        } => (
            "move",
            index,
            *shard,
            vec![
                ("from_node", from_node.clone()),
                ("to_node", to_node.clone()),
            ],
        ),
        RerouteCommand::Cancel {
            index,
            shard,
            node,
            allow_primary,
        } => (
            "cancel",
            index,
            *shard,
            vec![
                ("node", node.clone()),
                ("allow_primary", allow_primary.to_string()),
            ],
        ),
        RerouteCommand::AllocateReplica { index, shard, node } => (
            "allocate_replica",
            index,
            *shard,
            vec![("node", node.clone())],
        ),
        RerouteCommand::AllocateStalePrimary {
            index,
            shard,
            node,
            accept_data_loss,
        } => (
            "allocate_stale_primary",
            index,
            *shard,
            vec![
                ("node", node.clone()),
                ("accept_data_loss", accept_data_loss.to_string()),
            ],
        ),
        RerouteCommand::AllocateEmptyPrimary {
            index,
            shard,
            node,
            accept_data_loss,
        } => (
            "allocate_empty_primary",
            index,
            *shard,
            vec![
                ("node", node.clone()),
                ("accept_data_loss", accept_data_loss.to_string()),
            ],
        ),
    };
    out.extend_from_slice(b"{\"command\":");
    write_json_str(out, name);
    out.extend_from_slice(b",\"parameters\":{\"index\":");
    write_json_str(out, index);
    out.extend_from_slice(b",\"shard\":");
    write_u64(out, u64::from(shard));
    for (key, value) in &params {
        out.push(b',');
        write_key(out, key);
        if matches!(*key, "allow_primary" | "accept_data_loss") {
            out.extend_from_slice(value.as_bytes());
        } else {
            write_json_str(out, value);
        }
    }
    let (decider, decision, text) = match verdict {
        Ok(ok) => (ok.decider, "YES", ok.explanation.as_str()),
        Err(err) => (err.decider, "NO", err.explanation.as_str()),
    };
    out.extend_from_slice(b"},\"decisions\":[{\"decider\":");
    write_json_str(out, decider);
    out.extend_from_slice(b",\"decision\":\"");
    out.extend_from_slice(decision.as_bytes());
    out.extend_from_slice(b"\",\"explanation\":");
    write_json_str(out, text);
    out.extend_from_slice(b"}]}");
}

fn parse_reroute_command(cmd_obj: &DedupObject<'_>) -> QuorixResult<RerouteCommand> {
    if let Some(ArenaValue::Object(m)) = cmd_obj.get("move") {
        return Ok(RerouteCommand::Move {
            index: required_str(m, "index", "move")?,
            shard: required_u32(m, "shard", "move")?,
            from_node: required_str(m, "from_node", "move")?,
            to_node: required_str(m, "to_node", "move")?,
        });
    }
    if let Some(ArenaValue::Object(c)) = cmd_obj.get("cancel") {
        return Ok(RerouteCommand::Cancel {
            index: required_str(c, "index", "cancel")?,
            shard: required_u32(c, "shard", "cancel")?,
            node: required_str(c, "node", "cancel")?,
            allow_primary: arena_bool(c, "allow_primary").unwrap_or(false),
        });
    }
    if let Some(ArenaValue::Object(a)) = cmd_obj.get("allocate_replica") {
        return Ok(RerouteCommand::AllocateReplica {
            index: required_str(a, "index", "allocate_replica")?,
            shard: required_u32(a, "shard", "allocate_replica")?,
            node: required_str(a, "node", "allocate_replica")?,
        });
    }
    if let Some(ArenaValue::Object(a)) = cmd_obj.get("allocate_stale_primary") {
        return Ok(RerouteCommand::AllocateStalePrimary {
            index: required_str(a, "index", "allocate_stale_primary")?,
            shard: required_u32(a, "shard", "allocate_stale_primary")?,
            node: required_str(a, "node", "allocate_stale_primary")?,
            accept_data_loss: arena_bool(a, "accept_data_loss").unwrap_or(false),
        });
    }
    if let Some(ArenaValue::Object(a)) = cmd_obj.get("allocate_empty_primary") {
        return Ok(RerouteCommand::AllocateEmptyPrimary {
            index: required_str(a, "index", "allocate_empty_primary")?,
            shard: required_u32(a, "shard", "allocate_empty_primary")?,
            node: required_str(a, "node", "allocate_empty_primary")?,
            accept_data_loss: arena_bool(a, "accept_data_loss").unwrap_or(false),
        });
    }
    let name = cmd_obj.iter().next().map_or("", |field| field.key);
    Err(unfit_content(
        "[cluster_reroute] failed to parse field [commands]".to_owned(),
        Some(quorix_common::CausedBy::new(
            "named_object_not_found_exception",
            format!("unknown field [{name}]"),
        )),
    ))
}

fn required_str(obj: &DedupObject<'_>, key: &str, cmd: &str) -> QuorixResult<String> {
    arena_str(obj, key)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("reroute [{cmd}] missing required string field [{key}]"),
        })
}

fn required_u32(obj: &DedupObject<'_>, key: &str, cmd: &str) -> QuorixResult<u32> {
    arena_u32(obj, key).ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("reroute [{cmd}] missing required integer field [{key}]"),
    })
}

fn write_node_fields(out: &mut Vec<u8>, view: &ClusterView, id: &str, name: &str, outer: bool) {
    let node = quorix_common::NodeId::new(id)
        .ok()
        .and_then(|id| view.node(&id).cloned());
    write_key(out, if outer { "id" } else { "node_id" });
    write_json_str(out, id);
    out.push(b',');
    write_key(out, if outer { "name" } else { "node_name" });
    write_json_str(out, name);
    out.push(b',');
    write_key(out, "transport_address");
    write_json_str(out, node.as_ref().map_or("", |n| n.data_addr.as_str()));
    if let Some(node) = node
        && !node.attributes.is_empty()
    {
        out.push(b',');
        write_key(
            out,
            if outer {
                "attributes"
            } else {
                "node_attributes"
            },
        );
        out.push(b'{');
        for (i, (key, value)) in node.attributes.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(out, key);
            write_json_str(out, value);
        }
        out.push(b'}');
    }
}

fn write_deciders(out: &mut Vec<u8>, deciders: &[&quorix_cluster::DeciderResult]) {
    out.push(b'[');
    for (j, dec) in deciders.iter().enumerate() {
        if j > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(out, "decider");
        write_json_str(out, &dec.decider);
        out.push(b',');
        write_key(out, "decision");
        write_json_str(
            out,
            match dec.decision {
                quorix_cluster::DeciderDecision::Yes => "YES",
                quorix_cluster::DeciderDecision::No => "NO",
                quorix_cluster::DeciderDecision::Throttle => "THROTTLE",
            },
        );
        out.push(b',');
        write_key(out, "explanation");
        write_json_str(out, &dec.explanation);
        out.push(b'}');
    }
    out.push(b']');
}

/// Writes the answer in the shape of OpenSearch: a copy without a node is explained by what
/// would allocate it, a started copy by whether it can stay and be moved.
fn write_explanation_json(
    out: &mut Vec<u8>,
    ex: &AllocationExplanation,
    view: &ClusterView,
    current: Option<&(quorix_common::NodeId, ShardAllocationState)>,
    include_disk: bool,
    include_yes: bool,
    (attempted, closed): (bool, Option<(&str, u32)>),
) {
    use quorix_cluster::DeciderDecision;
    out.push(b'{');
    write_key(out, "index");
    write_json_str(out, &ex.index);
    out.push(b',');
    write_key(out, "shard");
    write_u64(out, u64::from(ex.shard));
    out.push(b',');
    write_key(out, "primary");
    write_bool(out, ex.primary);
    out.push(b',');
    write_key(out, "current_state");
    write_json_str(out, &ex.current_state);
    // Rank of every node by its weight, best first; the rank counts from one.
    let mut ranked: Vec<&quorix_cluster::NodeAllocationDecision> = ex
        .node_allocation_decisions
        .iter()
        .filter(|d| d.weight_ranking.is_some())
        .collect();
    ranked.sort_by_key(|d| d.weight_ranking);
    let rank_of = |id: &str| {
        ranked
            .iter()
            .position(|d| d.node_id == id)
            .map_or(0, |pos| pos + 1)
    };
    let current_id = current.map(|(id, _)| id.as_str().to_owned());
    if let Some(info) = &ex.unassigned_info {
        out.push(b',');
        write_key(out, "unassigned_info");
        out.push(b'{');
        write_key(out, "reason");
        write_json_str(out, info);
        out.push(b',');
        write_key(out, "at");
        write_json_str(out, &iso_utc(crate::cluster_report::now_millis()));
        if let Some((details, tries)) = closed {
            out.push(b',');
            write_key(out, "failed_allocation_attempts");
            out.extend_from_slice(tries.to_string().as_bytes());
            out.push(b',');
            write_key(out, "details");
            write_json_str(out, details);
        }
        out.push(b',');
        write_key(out, "last_allocation_status");
        write_json_str(out, if attempted { "no" } else { "no_attempt" });
        out.push(b'}');
    }
    if let Some(id) = &current_id {
        let name = ex
            .node_allocation_decisions
            .iter()
            .find(|d| &d.node_id == id)
            .map_or("", |d| d.node_name.as_str());
        out.push(b',');
        write_key(out, "current_node");
        out.push(b'{');
        write_node_fields(out, view, id, name, true);
        let rank = rank_of(id);
        if rank > 0 {
            out.push(b',');
            write_key(out, "weight_ranking");
            write_u64(out, rank as u64);
        }
        out.push(b'}');
    }
    if include_disk {
        out.extend_from_slice(b",\"cluster_info\":{\"nodes\":{},\"shard_sizes\":{}}");
    }
    let state = current.map(|(_, state)| *state);
    match (state, &current_id) {
        (Some(ShardAllocationState::Started), Some(id)) => {
            // The copy may stay unless a decider other than the one that keeps copies apart
            // refuses its node.
            let refusing: Vec<&quorix_cluster::DeciderResult> = ex
                .node_allocation_decisions
                .iter()
                .find(|d| &d.node_id == id)
                .map(|d| {
                    d.deciders
                        .iter()
                        .filter(|r| r.decider != "same_shard" && r.decision == DeciderDecision::No)
                        .collect()
                })
                .unwrap_or_default();
            out.push(b',');
            write_key(out, "can_remain_on_current_node");
            write_json_str(out, if refusing.is_empty() { "yes" } else { "no" });
            if !refusing.is_empty() {
                out.push(b',');
                write_key(out, "can_remain_decisions");
                write_deciders(out, &refusing);
                let target = ex.node_allocation_decisions.iter().any(|d| {
                    &d.node_id != id
                        && d.node_decision == DeciderDecision::Yes
                        && d.deciders.iter().all(|r| r.decision != DeciderDecision::No)
                });
                out.push(b',');
                write_key(out, "can_move_to_other_node");
                write_json_str(out, if target { "yes" } else { "no" });
                out.push(b',');
                write_key(out, "move_explanation");
                write_json_str(
                    out,
                    if target {
                        "the shard cannot remain on its node and is moved to another node that can hold it"
                    } else {
                        "cannot move the shard to another node, even though it is not allowed to remain on its current node"
                    },
                );
            }
            out.push(b',');
            write_key(out, "can_rebalance_cluster");
            write_json_str(out, "yes");
            out.push(b',');
            write_key(out, "can_rebalance_to_other_node");
            write_json_str(out, "no");
            out.push(b',');
            write_key(out, "rebalance_explanation");
            write_json_str(
                out,
                "cannot rebalance as no target node exists that can both allocate this shard and improve the cluster balance",
            );
        }
        (Some(_), Some(id)) => {
            let name = ex
                .node_allocation_decisions
                .iter()
                .find(|d| &d.node_id == id)
                .map_or("", |d| d.node_name.as_str());
            out.push(b',');
            write_key(out, "explanation");
            write_json_str(
                out,
                &format!(
                    "the shard is in the process of initializing on node [{name}], wait until initialization has completed"
                ),
            );
            out.push(b'}');
            return;
        }
        _ => {
            out.push(b',');
            write_key(out, "can_allocate");
            write_json_str(out, &ex.can_allocate);
            out.push(b',');
            write_key(out, "allocate_explanation");
            write_json_str(out, &ex.allocate_explanation);
        }
    }
    // Nodes with a yes first, then by rank, then by id.
    let started = matches!(state, Some(ShardAllocationState::Started));
    let mut decisions: Vec<&quorix_cluster::NodeAllocationDecision> = ex
        .node_allocation_decisions
        .iter()
        .filter(|d| current_id.as_deref() != Some(d.node_id.as_str()))
        .collect();
    let order = |d: &quorix_cluster::NodeAllocationDecision| match d.node_decision {
        DeciderDecision::Yes => 0,
        DeciderDecision::Throttle => 1,
        DeciderDecision::No => 2,
    };
    decisions.sort_by(|a, b| {
        order(a)
            .cmp(&order(b))
            .then_with(|| rank_of(&a.node_id).cmp(&rank_of(&b.node_id)))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    if !decisions.is_empty() {
        out.push(b',');
        write_key(out, "node_allocation_decisions");
        out.push(b'[');
        for (i, nd) in decisions.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.push(b'{');
            write_node_fields(out, view, &nd.node_id, &nd.node_name, false);
            out.push(b',');
            write_key(out, "node_decision");
            // A node that could take the copy but would not improve the balance.
            let text = if started && nd.node_decision == DeciderDecision::Yes {
                "worse_balance"
            } else {
                nd.node_decision.as_explain_str()
            };
            write_json_str(out, text);
            let rank = rank_of(&nd.node_id);
            if rank > 0 {
                out.push(b',');
                write_key(out, "weight_ranking");
                write_u64(out, rank as u64);
            }
            // Deciders that agree are listed only on request.
            let shown: Vec<&quorix_cluster::DeciderResult> = nd
                .deciders
                .iter()
                .filter(|r| include_yes || r.decision != DeciderDecision::Yes)
                .collect();
            if !shown.is_empty() {
                out.push(b',');
                write_key(out, "deciders");
                write_deciders(out, &shown);
            }
            out.push(b'}');
        }
        out.push(b']');
    }
    out.push(b'}');
}
