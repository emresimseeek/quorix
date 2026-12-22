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

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{NeuralRewriteStats, Query};

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_json_str, write_key, write_u64};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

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

/// Atomic node-level counters backing `GET /_plugins/_neural/stats`.
#[derive(Debug, Default)]
pub struct NeuralStats {
    /// Number of searches containing at least one `neural` query clause.
    pub neural_query_requests: AtomicU64,
    /// Number of searches containing at least one `neural_sparse` query clause.
    pub neural_sparse_query_requests: AtomicU64,
    /// Number of searches containing at least one `hybrid` query clause.
    pub hybrid_query_requests: AtomicU64,
    /// Number of `normalization-processor` executions in search pipelines.
    pub normalization_processor_executions: AtomicU64,
    /// Number of `score-ranker-processor` executions in search pipelines.
    pub score_ranker_processor_executions: AtomicU64,
    /// Number of text-only embedding invocations emitted by `neural` rewrites.
    pub text_embedding_requests: AtomicU64,
    /// Number of image-only embedding invocations emitted by `neural` rewrites.
    pub image_embedding_requests: AtomicU64,
    /// Number of multimodal embedding invocations emitted by `neural` rewrites.
    pub multimodal_embedding_requests: AtomicU64,
}

/// Consistent point-in-time snapshot of [`NeuralStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NeuralStatsSnapshot {
    /// Number of searches containing at least one `neural` query clause.
    pub neural_query_requests: u64,
    /// Number of searches containing at least one `neural_sparse` query clause.
    pub neural_sparse_query_requests: u64,
    /// Number of searches containing at least one `hybrid` query clause.
    pub hybrid_query_requests: u64,
    /// Number of `normalization-processor` executions in search pipelines.
    pub normalization_processor_executions: u64,
    /// Number of `score-ranker-processor` executions in search pipelines.
    pub score_ranker_processor_executions: u64,
    /// Number of text-only embedding invocations emitted by `neural` rewrites.
    pub text_embedding_requests: u64,
    /// Number of image-only embedding invocations emitted by `neural` rewrites.
    pub image_embedding_requests: u64,
    /// Number of multimodal embedding invocations emitted by `neural` rewrites.
    pub multimodal_embedding_requests: u64,
}

impl NeuralStats {
    /// Returns a relaxed snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> NeuralStatsSnapshot {
        NeuralStatsSnapshot {
            neural_query_requests: self.neural_query_requests.load(Ordering::Relaxed),
            neural_sparse_query_requests: self.neural_sparse_query_requests.load(Ordering::Relaxed),
            hybrid_query_requests: self.hybrid_query_requests.load(Ordering::Relaxed),
            normalization_processor_executions: self
                .normalization_processor_executions
                .load(Ordering::Relaxed),
            score_ranker_processor_executions: self
                .score_ranker_processor_executions
                .load(Ordering::Relaxed),
            text_embedding_requests: self.text_embedding_requests.load(Ordering::Relaxed),
            image_embedding_requests: self.image_embedding_requests.load(Ordering::Relaxed),
            multimodal_embedding_requests: self
                .multimodal_embedding_requests
                .load(Ordering::Relaxed),
        }
    }

    /// Records embedding call counts from a [`NeuralRewriteStats`] pass.
    pub fn record_rewrite(&self, stats: NeuralRewriteStats) {
        if stats.text_embeddings > 0 {
            self.text_embedding_requests
                .fetch_add(stats.text_embeddings as u64, Ordering::Relaxed);
        }
        if stats.image_embeddings > 0 {
            self.image_embedding_requests
                .fetch_add(stats.image_embeddings as u64, Ordering::Relaxed);
        }
        if stats.multimodal_embeddings > 0 {
            self.multimodal_embedding_requests
                .fetch_add(stats.multimodal_embeddings as u64, Ordering::Relaxed);
        }
    }

    /// Scans `query` and increments `neural_query_requests`, `neural_sparse_query_requests`,
    /// and `hybrid_query_requests` when the corresponding query nodes are present.
    pub fn record_query_presence(&self, query: &Query) {
        let mut flags = NeuralQueryFlags::default();
        collect_query_flags(query, &mut flags);
        if flags.has_neural {
            self.neural_query_requests.fetch_add(1, Ordering::Relaxed);
        }
        if flags.has_neural_sparse {
            self.neural_sparse_query_requests
                .fetch_add(1, Ordering::Relaxed);
        }
        if flags.has_hybrid {
            self.hybrid_query_requests.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Increments `normalization_processor_executions`.
    pub fn record_normalization_processor(&self) {
        self.normalization_processor_executions
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `score_ranker_processor_executions`.
    pub fn record_score_ranker_processor(&self) {
        self.score_ranker_processor_executions
            .fetch_add(1, Ordering::Relaxed);
    }
}

impl NeuralStatsSnapshot {
    fn value_for(&self, stat: &str) -> Option<u64> {
        match stat {
            "neural_query_requests" => Some(self.neural_query_requests),
            "neural_sparse_query_requests" => Some(self.neural_sparse_query_requests),
            "hybrid_query_requests" => Some(self.hybrid_query_requests),
            "normalization_processor_executions" => Some(self.normalization_processor_executions),
            "score_ranker_processor_executions" => Some(self.score_ranker_processor_executions),
            "text_embedding_requests" => Some(self.text_embedding_requests),
            "image_embedding_requests" => Some(self.image_embedding_requests),
            "multimodal_embedding_requests" => Some(self.multimodal_embedding_requests),
            _ => None,
        }
    }
}

#[derive(Default)]
struct NeuralQueryFlags {
    has_neural: bool,
    has_neural_sparse: bool,
    has_hybrid: bool,
}

fn collect_query_flags(query: &Query, flags: &mut NeuralQueryFlags) {
    match query {
        Query::Neural(q) => {
            flags.has_neural = true;
            if let Some(f) = q.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        Query::NeuralSparse(_) => {
            flags.has_neural_sparse = true;
        }
        Query::Hybrid(q) => {
            flags.has_hybrid = true;
            for sub in &q.queries {
                collect_query_flags(sub, flags);
            }
            if let Some(f) = q.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        Query::Bool(b) => {
            for c in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                collect_query_flags(c, flags);
            }
        }
        Query::ConstantScore(cs) => collect_query_flags(&cs.filter, flags),
        Query::Boosting(b) => {
            collect_query_flags(&b.positive, flags);
            collect_query_flags(&b.negative, flags);
        }
        Query::DisMax(dm) => {
            for c in &dm.queries {
                collect_query_flags(c, flags);
            }
        }
        Query::FunctionScore(fs) => {
            collect_query_flags(&fs.query, flags);
            for func in &fs.functions {
                if let Some(ref f) = func.filter {
                    collect_query_flags(f, flags);
                }
            }
        }
        Query::Pinned(p) => collect_query_flags(&p.organic, flags),
        Query::Nested(n) => collect_query_flags(&n.query, flags),
        Query::HasChild(hc) => collect_query_flags(&hc.query, flags),
        Query::HasParent(hp) => collect_query_flags(&hp.query, flags),
        Query::Knn(k) => {
            if let Some(f) = k.filter.as_deref() {
                collect_query_flags(f, flags);
            }
        }
        _ => {}
    }
}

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
