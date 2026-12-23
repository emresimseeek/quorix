//! What `GET /_nodes` tells about modules and ingest processors.

#![deny(unsafe_code)]

use crate::json_out::{write_json_str, write_key, write_u64};

/// Modules whose behaviour the node provides.
const MODULES: [&str; 11] = [
    "aggs-matrix-stats",
    "analysis-common",
    "geo",
    "ingest-common",
    "ingest-geoip",
    "lang-expression",
    "lang-mustache",
    "lang-painless",
    "mapper-extras",
    "parent-join",
    "search-pipeline-common",
];

/// Further modules of the same list.
const MORE_MODULES: [&str; 6] = [
    "opensearch-dashboards",
    "percolator",
    "rank-eval",
    "reindex",
    "repository-url",
    "transport-netty4",
];

/// `,"ingest":{...}` of the statistics of a node.
pub fn write_ingest_stats(out: &mut Vec<u8>) {
    let one = |out: &mut Vec<u8>, (docs, failed, millis): (u64, u64, u64)| {
        out.extend_from_slice(b"{\"count\":");
        write_u64(out, docs);
        out.extend_from_slice(b",\"time_in_millis\":");
        write_u64(out, millis);
        out.extend_from_slice(b",\"current\":0,\"failed\":");
        write_u64(out, failed);
        out.push(b'}');
    };
    out.extend_from_slice(b",\"ingest\":{\"total\":");
    one(out, crate::ingest::ingest_counters());
    out.extend_from_slice(b",\"pipelines\":{");
    for (i, (id, counters)) in crate::ingest::pipeline_counters().iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, id);
        one(out, *counters);
    }
    out.extend_from_slice(b"}}");
}

/// `modules` of a node.
#[must_use]
pub fn modules_json() -> Vec<u8> {
    let mut out = Vec::with_capacity(2048);
    out.push(b'[');
    for (i, name) in MODULES.iter().chain(MORE_MODULES.iter()).enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(&mut out, "name");
        write_json_str(&mut out, name);
        out.extend_from_slice(b",\"version\":\"3.10.1\",\"opensearch_version\":\"3.10.1\",\"java_version\":\"21\",\"description\":");
        write_json_str(&mut out, name);
        out.extend_from_slice(
            b",\"classname\":\"\",\"extended_plugins\":[],\"has_native_controller\":false}",
        );
    }
    out.push(b']');
    out
}

/// `ingest` of a node: the processor types it can run.
#[must_use]
pub fn ingest_json() -> Vec<u8> {
    let mut names: Vec<&str> = crate::ingest::SUPPORTED_PROCESSORS.to_vec();
    names.sort_unstable();
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(b"{\"processors\":[");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"type\":");
        write_json_str(&mut out, name);
        out.push(b'}');
    }
    out.extend_from_slice(b"]}");
    out
}

/// `search_pipelines` of a node: the processor types of each stage.
#[must_use]
pub fn search_pipelines_json() -> Vec<u8> {
    const STAGES: [(&str, &[&str]); 3] = [
        (
            "phase_results_processors",
            &["normalization-processor", "score-ranker-processor"],
        ),
        (
            "request_processors",
            &["filter_query", "oversample", "script"],
        ),
        (
            "response_processors",
            &[
                "collapse",
                "rename_field",
                "rerank",
                "retrieval_augmented_generation",
                "sort",
                "truncate_hits",
            ],
        ),
    ];
    let mut out = Vec::with_capacity(512);
    out.push(b'{');
    for (i, (stage, names)) in STAGES.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, stage);
        out.push(b'[');
        for (j, name) in names.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"type\":");
            write_json_str(&mut out, name);
            out.push(b'}');
        }
        out.push(b']');
    }
    out.push(b'}');
    out
}
