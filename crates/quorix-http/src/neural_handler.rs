//! HTTP handlers and atomic telemetry counters for all 4 OpenSearch 3.10.1
//! `_plugins/_neural` OpenAPI operations:
//!
//! - `GET /_plugins/_neural/stats` (`neural.stats.0`)
//! - `GET /_plugins/_neural/stats/{stat}` (`neural.stats.1`)
//! - `GET /_plugins/_neural/{node_id}/stats` (`neural.stats.2`)
//! - `GET /_plugins/_neural/{node_id}/stats/{stat}` (`neural.stats.3`)
//!
//! Uses [`json_out`] streaming writers with zero hot-path DOM (`Value`) allocation.

#![deny(unsafe_code)]

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_json_str, write_key, write_u64};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};
use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use std::collections::BTreeSet;

type Resp = Response<FullBytesBody>;

/// Supported stat identifiers accepted by `GET /_plugins/_neural/.../stats/{stat}`.
pub const ALL_NEURAL_STATS: &[&str] = &[
    "neural_query_requests",
    "neural_sparse_query_requests",
    "hybrid_query_requests",
    "normalization_processor_executions",
    "score_ranker_processor_executions",
    "text_embedding_requests",
    "image_embedding_requests",
    "multimodal_embedding_requests",
];

pub use crate::engine_state::{NeuralStats, NeuralStatsSnapshot};

/// Dispatches all 4 `_plugins/_neural` OpenAPI routes (`neural.stats.0..=3`).
///
/// Returns `None` if `ctx.matched.route.operation_group` is not `"neural.stats"`.
pub async fn dispatch_neural(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    if ctx.matched.route.operation_group != "neural.stats" {
        return None;
    }
    Some(handle_neural_stats(engine, info, ctx))
}

fn parse_stat_filter(raw: Option<&str>) -> QuorixResult<Vec<&'static str>> {
    let Some(raw) = raw else {
        return Ok(ALL_NEURAL_STATS.to_vec());
    };
    let mut selected = Vec::new();
    let mut seen = BTreeSet::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some(&canonical) = ALL_NEURAL_STATS.iter().find(|&&name| name == token) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("unrecognized neural stat [{token}]"),
            });
        };
        if seen.insert(canonical) {
            selected.push(canonical);
        }
    }
    if selected.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "neural stat filter must contain at least one valid stat name".to_owned(),
        });
    }
    Ok(selected)
}

fn node_matches_filter(raw: Option<&str>, info: &NodeHandshakeInfo) -> bool {
    let Some(raw) = raw else {
        return true;
    };
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|id| id == "_all" || id == "_local" || id == info.name)
}

fn parse_query_bool(query: Option<&str>, key: &str) -> bool {
    let Some(query) = query else {
        return false;
    };
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return matches!(v, "true" | "1" | "yes");
        } else if pair == key {
            return true;
        }
    }
    false
}

fn write_stat_entry(out: &mut Vec<u8>, key: &str, value: u64, include_metadata: bool) {
    write_key(out, key);
    if include_metadata {
        out.extend_from_slice(br#"{"value":"#);
        write_u64(out, value);
        out.extend_from_slice(br#","stat_type":"node_stat"}"#);
    } else {
        write_u64(out, value);
    }
}

fn handle_neural_stats(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let stat_param = ctx.matched.param("stat");
    let node_param = ctx.matched.param("node_id");
    let stats_to_emit = parse_stat_filter(stat_param)?;
    let include_local = node_matches_filter(node_param, info);
    let flat_stat_paths = parse_query_bool(ctx.uri.query(), "flat_stat_paths");
    let include_metadata = parse_query_bool(ctx.uri.query(), "include_metadata");

    let snap = engine.neural_stats().snapshot();
    let matched_count = u64::from(include_local);

    let mut out = Vec::with_capacity(512);
    out.push(b'{');

    write_key(&mut out, "_nodes");
    out.extend_from_slice(br#"{"total":"#);
    write_u64(&mut out, matched_count);
    out.extend_from_slice(br#","successful":"#);
    write_u64(&mut out, matched_count);
    out.extend_from_slice(br#","failed":0}"#);

    out.push(b',');
    write_key(&mut out, "cluster_name");
    write_json_str(&mut out, &info.cluster_name);

    if flat_stat_paths {
        for &stat in &stats_to_emit {
            let val = snap.value_for(stat).unwrap_or(0);
            let all_key = format!("all_nodes.{stat}");
            out.push(b',');
            write_stat_entry(&mut out, &all_key, val, include_metadata);
        }
        if include_local {
            for &stat in &stats_to_emit {
                let val = snap.value_for(stat).unwrap_or(0);
                let node_key = format!("nodes.{}.{stat}", info.name);
                out.push(b',');
                write_stat_entry(&mut out, &node_key, val, include_metadata);
            }
        }
    } else {
        out.push(b',');
        write_key(&mut out, "all_nodes");
        out.push(b'{');
        for (idx, &stat) in stats_to_emit.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            let val = snap.value_for(stat).unwrap_or(0);
            write_stat_entry(&mut out, stat, val, include_metadata);
        }
        out.push(b'}');

        out.push(b',');
        write_key(&mut out, "nodes");
        out.push(b'{');
        if include_local {
            write_key(&mut out, &info.name);
            out.push(b'{');
            for (idx, &stat) in stats_to_emit.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                let val = snap.value_for(stat).unwrap_or(0);
                write_stat_entry(&mut out, stat, val, include_metadata);
            }
            out.push(b'}');
        }
        out.push(b'}');
    }

    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}
