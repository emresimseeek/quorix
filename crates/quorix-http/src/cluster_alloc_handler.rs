//! HTTP handlers for `dangling_indices` (3 ops), `cluster.allocation_explain`, and
//! `cluster.reroute`.
//!
//! Uses streaming `parse_document_dedup` SAX parsing and `json_out` writers with zero JSON DOM
//! allocations.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_cluster::{
    AllocationExplanation, AllocationFilter, NodeAllocationInfo, RerouteCommand, RerouteRequest,
    ShardPlacement,
};
use quorix_common::{NodeId, QuorixError, QuorixResult};

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_bool, write_i64, write_json_str, write_key, write_u64};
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
        "dangling_indices.list_dangling_indices" => Some(op_list_dangling(engine)),
        "dangling_indices.import_dangling_index" => Some(op_import_dangling(engine, ctx)),
        "dangling_indices.delete_dangling_index" => Some(op_delete_dangling(engine, ctx)),
        "cluster.allocation_explain" => Some(op_allocation_explain(engine, info, ctx)),
        "cluster.reroute" => Some(op_reroute(engine, info, ctx)),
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

fn snapshot_single_node(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
) -> (Vec<NodeAllocationInfo>, Vec<ShardPlacement>) {
    let node_id = NodeId::new(info.name.clone())
        .unwrap_or_else(|_| NodeId::new("quorix-node-1").expect("static node id"));
    let stats = engine.node_stats();
    let total = 100u64 * 1024 * 1024 * 1024;
    let used = stats.store_size_bytes.min(total);
    let free = total.saturating_sub(used);
    let ratio = used as f64 / total as f64;

    let nodes = vec![NodeAllocationInfo {
        node_id: node_id.clone(),
        name: info.name.clone(),
        attributes: BTreeMap::new(),
        disk_usage_ratio: ratio,
        total_disk_bytes: total,
        free_disk_bytes: free,
        is_data_node: true,
    }];

    let index_names: Vec<String> = engine
        .indices
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .keys()
        .cloned()
        .collect();
    let mut placements = Vec::new();
    for name in index_names {
        let shards = engine
            .get_index_metadata(&name)
            .map_or(1, |m| m.settings.number_of_shards.max(1));
        for shard_id in 0..shards {
            placements.push(ShardPlacement {
                index: name.clone(),
                shard_id,
                primary: true,
                node_id: node_id.clone(),
                state: quorix_cluster::ShardAllocationState::Started,
            });
        }
    }

    (nodes, placements)
}

fn op_list_dangling(engine: &SingleNodeEngine) -> QuorixResult<Resp> {
    let list = engine.dangling_indices().list_dangling();
    let mut out = Vec::with_capacity(64 + list.len() * 128);
    out.extend_from_slice(b"{\"dangling_indices\":[");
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

fn op_allocation_explain(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let (nodes, placements) = snapshot_single_node(engine, info);

    let mut index = placements
        .first()
        .map(|p| p.index.clone())
        .unwrap_or_else(|| "default".to_owned());
    let mut shard = placements.first().map_or(0, |p| p.shard_id);
    let mut primary = true;

    if !ctx.body.is_empty() {
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(ctx.body.as_ref(), &mut pool)?;
        if let Some(s) = arena_str(&parsed.root, "index") {
            index = s.to_owned();
        }
        if let Some(sh) = arena_u32(&parsed.root, "shard") {
            shard = sh;
        }
        if let Some(p) = arena_bool(&parsed.root, "primary") {
            primary = p;
        }
    }

    let explanation = engine.shard_allocator().explain_allocation(
        &index,
        shard,
        primary,
        &nodes,
        &placements,
        &AllocationFilter::default(),
    );

    let mut out = Vec::with_capacity(512);
    write_explanation_json(&mut out, &explanation);
    Ok(ok_json(StatusCode::OK, out))
}

fn op_reroute(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let dry_run = query_bool(ctx.uri.query(), "dry_run", false);
    let retry_failed = query_bool(ctx.uri.query(), "retry_failed", false);
    let explain = query_bool(ctx.uri.query(), "explain", false);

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

    let (nodes, placements) = snapshot_single_node(engine, info);
    let req = RerouteRequest {
        commands,
        dry_run,
        retry_failed,
        explain,
    };
    let resp = engine.shard_allocator().reroute(
        &req,
        &nodes,
        &placements,
        &AllocationFilter::default(),
    )?;

    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_key(&mut out, "acknowledged");
    write_bool(&mut out, resp.acknowledged);
    out.push(b',');
    write_key(&mut out, "dry_run");
    write_bool(&mut out, resp.dry_run);
    out.push(b',');
    write_key(&mut out, "state");
    out.extend_from_slice(b"{\"routing_table\":{\"indices\":{}}}");
    if explain {
        out.push(b',');
        write_key(&mut out, "explanations");
        out.push(b'[');
        for (i, ex) in resp.explanations.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_explanation_json(&mut out, ex);
        }
        out.push(b']');
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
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
    Err(QuorixError::IllegalArgument {
        reason: "unsupported reroute command; expected move, cancel, allocate_replica, allocate_stale_primary, or allocate_empty_primary".to_owned(),
    })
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

fn write_explanation_json(out: &mut Vec<u8>, ex: &AllocationExplanation) {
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
    if let Some(info) = &ex.unassigned_info {
        out.push(b',');
        write_key(out, "unassigned_info");
        write_json_str(out, info);
    }
    out.push(b',');
    write_key(out, "can_allocate");
    write_json_str(out, &ex.can_allocate);
    out.push(b',');
    write_key(out, "allocate_explanation");
    write_json_str(out, &ex.allocate_explanation);
    out.push(b',');
    write_key(out, "node_allocation_decisions");
    out.push(b'[');
    for (i, nd) in ex.node_allocation_decisions.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(out, "node_id");
        write_json_str(out, &nd.node_id);
        out.push(b',');
        write_key(out, "node_name");
        write_json_str(out, &nd.node_name);
        out.push(b',');
        write_key(out, "node_decision");
        write_json_str(out, nd.node_decision.as_explain_str());
        if let Some(rank) = nd.weight_ranking {
            out.push(b',');
            write_key(out, "weight_ranking");
            write_i64(out, i64::from(rank));
        }
        if let Some(weight) = nd.balance_weight {
            out.push(b',');
            write_key(out, "balance_weight");
            let mut buf = String::new();
            let _ = write!(&mut buf, "{weight:.6}");
            out.extend_from_slice(buf.as_bytes());
        }
        out.push(b',');
        write_key(out, "deciders");
        out.push(b'[');
        for (j, dec) in nd.deciders.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            out.push(b'{');
            write_key(out, "decider");
            write_json_str(out, &dec.decider);
            out.push(b',');
            write_key(out, "decision");
            write_json_str(out, dec.decision.as_explain_str());
            out.push(b',');
            write_key(out, "explanation");
            write_json_str(out, &dec.explanation);
            out.push(b'}');
        }
        out.extend_from_slice(b"]}");
    }
    out.extend_from_slice(b"]}");
}
