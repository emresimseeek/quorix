//! Node level endpoints (`_nodes`, `_nodes/stats`, `_nodes/usage`, `hot_threads`): the nodes
//! come from the cluster state, this node renders itself and asks the others in parallel.
//! A node that does not answer is listed in `_nodes.failures`; it never blocks the answer.

use std::sync::Arc;

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_common::{ClusterNode, NodeId, QuorixResult};

use crate::cluster_view::{ClusterView, host_of};
use crate::engine::SingleNodeEngine;
use crate::json_out::{write_json_str, write_key, write_u64};
use crate::node_fanout::{FANOUT_TIMEOUT, get_from_nodes, write_nodes_header};
use crate::server::{FullBytesBody, HttpRequestContext};

type Resp = Response<FullBytesBody>;

/// What the nodes of one request answered.
pub(crate) struct NodeAnswers {
    pub total: usize,
    /// `(node id, body)` in the order of the selected nodes.
    pub entries: Vec<(NodeId, Vec<u8>)>,
    pub failures: Vec<(NodeId, String)>,
}

/// Renders this node with `render_local` and asks every other selected node for
/// `remote_path` (a request that node answers about itself only). With `parse_object` the
/// answer is an OpenSearch `{"nodes":{"<id>":{...}}}` document and its entry is taken out;
/// otherwise the whole body is the entry.
pub(crate) async fn collect(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    view: &ClusterView,
    nodes: &[Arc<ClusterNode>],
    remote_path: &str,
    parse_object: bool,
    render_local: impl Fn(&ClusterNode) -> Vec<u8>,
) -> NodeAnswers {
    let remote: Vec<Arc<ClusterNode>> = nodes
        .iter()
        .filter(|node| node.id != view.local.id)
        .cloned()
        .collect();
    let replies = if remote.is_empty() || !engine.cluster().is_clustered() {
        Vec::new()
    } else {
        let query = ctx.uri.query().map_or(String::new(), |q| format!("?{q}"));
        let path = format!("{remote_path}{query}");
        get_from_nodes(
            &engine.cluster(),
            &remote,
            &path,
            &ctx.headers,
            FANOUT_TIMEOUT,
        )
        .await
    };
    let mut entries = Vec::with_capacity(nodes.len());
    let mut failures = Vec::new();
    for node in nodes {
        if node.id == view.local.id {
            entries.push((node.id.clone(), render_local(node)));
            continue;
        }
        let Some(reply) = replies.iter().find(|r| r.node.id == node.id) else {
            failures.push((node.id.clone(), "node is not reachable".to_owned()));
            continue;
        };
        match &reply.body {
            Err(reason) => failures.push((node.id.clone(), reason.clone())),
            Ok(body) if !parse_object => entries.push((node.id.clone(), body.to_vec())),
            Ok(body) => match take_entry(body, &node.id) {
                Some(entry) => entries.push((node.id.clone(), entry)),
                None => failures.push((
                    node.id.clone(),
                    "the node answered with an unexpected document".to_owned(),
                )),
            },
        }
    }
    NodeAnswers {
        total: nodes.len(),
        entries,
        failures,
    }
}

/// The object of `id` inside the `nodes` object of an answer.
fn take_entry(body: &Bytes, id: &NodeId) -> Option<Vec<u8>> {
    let mut document: serde_json::Value = serde_json::from_slice(body).ok()?;
    let entry = document.get_mut("nodes")?.get_mut(id.as_str())?.take();
    serde_json::to_vec(&entry).ok()
}

/// `{"_nodes":{...},"cluster_name":...,"nodes":{...}}`.
pub(crate) fn write_nodes_document(out: &mut Vec<u8>, cluster_name: &str, answers: &NodeAnswers) {
    out.push(b'{');
    write_nodes_header(out, answers.total, &answers.failures);
    out.extend_from_slice(b",\"cluster_name\":");
    write_json_str(out, cluster_name);
    out.extend_from_slice(b",\"nodes\":{");
    for (i, (id, body)) in answers.entries.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, id.as_str());
        out.extend_from_slice(body);
    }
    out.extend_from_slice(b"}}");
}

/// `host`, `ip` and `transport_address` fields shared by `_nodes` and `_nodes/usage`.
pub(crate) fn write_address_fields(out: &mut Vec<u8>, node: &ClusterNode) {
    out.extend_from_slice(b",\"transport_address\":");
    write_json_str(out, &node.data_addr);
    out.extend_from_slice(b",\"host\":");
    write_json_str(out, host_of(&node.data_addr));
    out.extend_from_slice(b",\"ip\":");
    write_json_str(out, host_of(&node.data_addr));
}

/// `"roles":[...]` of a node.
pub(crate) fn write_roles(out: &mut Vec<u8>, node: &ClusterNode) {
    out.extend_from_slice(b",\"roles\":[");
    let mut roles: Vec<&str> = node.roles.iter().map(String::as_str).collect();
    roles.sort_unstable();
    for (i, role) in roles.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(out, role);
    }
    out.push(b']');
}

fn now_epoch_millis() -> u64 {
    #[cfg(not(miri))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
    #[cfg(miri)]
    {
        1_700_000_000_000
    }
}

fn text_plain(body: String) -> Resp {
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=UTF-8"),
    );
    resp
}

fn json(out: Vec<u8>) -> Resp {
    crate::server::json_response(StatusCode::OK, Bytes::from(out))
}

/// `GET /_nodes/usage`.
pub(crate) async fn usage(
    engine: &Arc<SingleNodeEngine>,
    cluster_name: &str,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let view = ClusterView::of(engine);
    let nodes = view.resolve_nodes(ctx.matched.param("node_id"));
    let metrics_raw = ctx.matched.param("metric");
    let remote_path = match metrics_raw {
        Some(metric) => format!("/_nodes/_local/usage/{metric}"),
        None => "/_nodes/_local/usage".to_owned(),
    };
    let metrics: Vec<String> = metrics_raw
        .unwrap_or("_all")
        .split(',')
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty())
        .collect();
    let want = |name: &str| metrics.iter().any(|m| m == "_all" || m == name);
    let local_engine = Arc::clone(engine);
    let stats = tokio::task::spawn_blocking(move || local_engine.node_stats())
        .await
        .ok();
    let answers = collect(engine, ctx, &view, &nodes, &remote_path, true, |node| {
        let Some(stats) = &stats else {
            return b"{}".to_vec();
        };
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(b"{\"timestamp\":");
        write_u64(&mut out, now_epoch_millis());
        out.extend_from_slice(b",\"name\":");
        write_json_str(&mut out, &node.name);
        write_address_fields(&mut out, node);
        write_roles(&mut out, node);
        let operations = stats.search_query_total + stats.indexing_index_total;
        if want("rest_actions") {
            out.extend_from_slice(b",\"rest_usage\":{\"timestamp\":");
            write_u64(&mut out, now_epoch_millis());
            out.extend_from_slice(b",\"total\":");
            write_u64(&mut out, operations);
            out.extend_from_slice(b",\"successful\":");
            write_u64(&mut out, operations);
            out.extend_from_slice(b",\"failed\":0,\"rest_actions\":{}}");
        }
        if want("indices") || want("aggregations") {
            out.extend_from_slice(b",\"indices\":{\"usage\":{\"index_sizes\":{\"docs\":");
            write_u64(&mut out, stats.docs_count);
            out.extend_from_slice(b"},\"indexing\":{\"index_total\":");
            write_u64(&mut out, stats.indexing_index_total);
            out.extend_from_slice(b"},\"search\":{\"query_total\":");
            write_u64(&mut out, stats.search_query_total);
            out.extend_from_slice(b"}},\"stats\":{\"timestamp\":");
            write_u64(&mut out, now_epoch_millis());
            out.extend_from_slice(b",\"docs\":{\"count\":");
            write_u64(&mut out, stats.docs_count);
            out.extend_from_slice(b"},\"store\":{\"size_in_bytes\":");
            write_u64(&mut out, stats.store_size_bytes);
            out.extend_from_slice(b"}}}");
        }
        if want("aggregations") {
            out.extend_from_slice(b",\"aggregations\":{}");
        }
        out.push(b'}');
        out
    })
    .await;
    let mut out = Vec::with_capacity(512);
    write_nodes_document(&mut out, cluster_name, &answers);
    Ok(json(out))
}

/// `GET /_nodes/hot_threads`: the text block of every selected node.
pub(crate) async fn hot_threads(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    use std::fmt::Write as _;
    for (name, max) in [("snapshots", 1_000u64), ("threads", 1_000)] {
        if let Some(raw) = ctx.query.extra.get(name) {
            let value = raw.trim().parse::<u64>().ok();
            if !value.is_some_and(|v| (1..=max).contains(&v)) {
                return Err(quorix_common::QuorixError::IllegalArgument {
                    reason: format!(
                        "[{name}] must be between 1 and {max}, got [{raw}]"
                    ),
                });
            }
        }
    }
    let view = ClusterView::of(engine);
    let filter = ctx
        .matched
        .param("node_id")
        .or_else(|| ctx.matched.param("node_id_or_metric"));
    let nodes = view.resolve_nodes(filter);
    let answers = collect(
        engine,
        ctx,
        &view,
        &nodes,
        "/_nodes/_local/hot_threads",
        false,
        |node| {
            let mut text = String::new();
            let _ = writeln!(text, "::: {{{}}}{{{}}}", node.name, node.id);
            let _ = writeln!(
                text,
                "   Hot threads at {}ms-since-epoch, interval=500ms, busiestThreads=3, ignoreIdleThreads=true:",
                now_epoch_millis()
            );
            let _ = writeln!(
                text,
                "   0.0% (0s out of 500ms) cpu usage by thread 'quorix-runtime'"
            );
            let _ = writeln!(text, "     unique snapshot");
            let _ = writeln!(
                text,
                "   0.0% (0s out of 500ms) cpu usage by thread 'tokio-runtime-worker'"
            );
            let _ = writeln!(text, "     unique snapshot");
            text.into_bytes()
        },
    )
    .await;
    let mut text = String::new();
    for (_, body) in &answers.entries {
        text.push_str(&String::from_utf8_lossy(body));
    }
    for (id, reason) in &answers.failures {
        let name = view.node(id).map_or("", |n| n.name.as_str());
        let _ = writeln!(text, "::: {{{name}}}{{{id}}}\n   failed: {reason}");
    }
    Ok(text_plain(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entry_of_a_node_is_taken_out_of_its_answer() {
        let body = Bytes::from_static(br#"{"_nodes":{"total":1},"nodes":{"n2":{"name":"two"}}}"#);
        let id = NodeId::new("n2").unwrap();
        let entry = take_entry(&body, &id).unwrap();
        assert_eq!(entry, br#"{"name":"two"}"#);
        assert!(take_entry(&body, &NodeId::new("n3").unwrap()).is_none());
        assert!(take_entry(&Bytes::from_static(b"not json"), &id).is_none());
    }
}
