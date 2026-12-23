//! HTTP handlers for `dangling_indices` (3 ops), `cluster.allocation_explain`, and
//! `cluster.reroute`.
//!
//! Uses streaming `parse_document_dedup` SAX parsing and `json_out` writers with zero JSON DOM
//! allocations.

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_cluster::RerouteCommand;
use quorix_common::{QuorixError, QuorixResult};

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
        "dangling_indices.list_dangling_indices" => Some(op_list_dangling(engine)),
        "dangling_indices.import_dangling_index" => Some(op_import_dangling(engine, ctx)),
        "dangling_indices.delete_dangling_index" => Some(op_delete_dangling(engine, ctx)),
        "cluster.allocation_explain" => Some(op_allocation_explain(engine, ctx)),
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
    let mut target: Option<(String, u32, bool)> = None;
    if !ctx.body.is_empty() {
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(ctx.body.as_ref(), &mut pool)?;
        if let Some(index) = arena_str(&parsed.root, "index") {
            target = Some((
                index.to_owned(),
                arena_u32(&parsed.root, "shard").unwrap_or(0),
                arena_bool(&parsed.root, "primary").unwrap_or(true),
            ));
        }
    }
    let (index_name, shard, primary) = match target {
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
    let index = view
        .index(&index_name)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("unable to find the index [{index_name}] to explain"),
        })?;
    let routing = index
        .routing
        .iter()
        .find(|r| r.shard_id.as_u32() == shard && r.primary == primary)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!(
                "unable to find the {} copy of shard [{shard}] of index [{index_name}] to explain",
                if primary { "primary" } else { "replica" }
            ),
        })?;
    let include_disk = query_bool(ctx.uri.query(), "include_disk_info", false);

    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"{\"index\":");
    write_json_str(&mut out, &index_name);
    out.extend_from_slice(b",\"shard\":");
    write_u64(&mut out, u64::from(shard));
    out.extend_from_slice(b",\"primary\":");
    write_bool(&mut out, primary);
    match routing.node_id.as_ref().and_then(|id| view.node(id)) {
        Some(node) => {
            out.extend_from_slice(b",\"current_state\":\"started\",\"current_node\":{\"id\":");
            write_json_str(&mut out, node.id.as_str());
            out.extend_from_slice(b",\"name\":");
            write_json_str(&mut out, &node.name);
            out.extend_from_slice(b",\"transport_address\":");
            write_json_str(&mut out, &node.data_addr);
            out.extend_from_slice(b",\"weight_ranking\":1}");
            if include_disk {
                out.extend_from_slice(b",\"cluster_info\":{\"nodes\":{},\"shard_sizes\":{}}");
            }
            out.extend_from_slice(b",\"can_remain_on_current_node\":\"yes\",\"can_rebalance_cluster\":\"yes\",\"can_rebalance_to_other_node\":\"no\",\"rebalance_explanation\":\"Rebalancing is not needed: the copy is on the only node that may hold it\"}");
        }
        None => {
            out.extend_from_slice(b",\"current_state\":\"unassigned\",\"unassigned_info\":{\"reason\":\"INDEX_CREATED\",\"at\":");
            write_json_str(&mut out, &iso_utc(crate::cluster_report::now_millis()));
            out.extend_from_slice(b",\"last_allocation_status\":\"no_attempt\"}");
            if include_disk {
                out.extend_from_slice(b",\"cluster_info\":{\"nodes\":{},\"shard_sizes\":{}}");
            }
            out.extend_from_slice(b",\"can_allocate\":\"no\",\"allocate_explanation\":\"cannot allocate because allocation is not permitted to any of the nodes\",\"node_allocation_decisions\":[");
            for (i, node) in view.nodes().iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"node_id\":");
                write_json_str(&mut out, node.id.as_str());
                out.extend_from_slice(b",\"node_name\":");
                write_json_str(&mut out, &node.name);
                out.extend_from_slice(b",\"transport_address\":");
                write_json_str(&mut out, &node.data_addr);
                out.extend_from_slice(b",\"node_decision\":\"no\",\"weight_ranking\":");
                write_u64(&mut out, i as u64 + 1);
                // A node that holds a copy of the shard refuses a second one.
                let held = index.routing.iter().find(|r| {
                    r.shard_id == routing.shard_id && r.node_id.as_ref() == Some(&node.id)
                });
                if let Some(copy) = held {
                    out.extend_from_slice(b",\"deciders\":[{\"decider\":\"same_shard\",\"decision\":\"NO\",\"explanation\":");
                    let text = format!(
                        "a copy of this shard is already allocated to this node [[{index_name}][{shard}], node[{}], [{}], s[{}], a[id={}]]",
                        node.id.as_str(),
                        if copy.primary { "P" } else { "R" },
                        copy.state.as_str(),
                        crate::cluster_report::allocation_id(index, shard, &node.id)
                    );
                    write_json_str(&mut out, &text);
                    out.extend_from_slice(b"}]");
                }
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
    }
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

    // Copies are placed by the cluster from `number_of_replicas`; a command cannot move them.
    let view = ClusterView::of(engine);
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
    out.extend_from_slice(b",\"version\":");
    write_u64(&mut out, view.state.state_version);
    out.extend_from_slice(b",\"state_uuid\":");
    write_json_str(&mut out, &uuid);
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
        for (i, command) in commands.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_command_explanation(&mut out, command);
        }
        out.push(b']');
    }
    out.push(b'}');
    let _ = (dry_run, retry_failed);
    Ok(ok_json(StatusCode::OK, out))
}

fn write_command_explanation(out: &mut Vec<u8>, command: &RerouteCommand) {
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
    out.extend_from_slice(b"},\"decisions\":[{\"decider\":");
    write_json_str(out, &format!("{name}_allocation_command"));
    out.extend_from_slice(b",\"decision\":\"NO\",\"explanation\":\"copies of an index follow its number_of_replicas and are placed by the cluster; change index.number_of_replicas instead of moving copies\"}]}");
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
