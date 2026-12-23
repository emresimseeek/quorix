//! What `GET /_nodes` tells about modules and ingest processors.

#![deny(unsafe_code)]

use crate::json_out::{write_json_str, write_key};

/// Modules whose behaviour the node provides.
const MODULES: [&str; 12] = [
    "aggs-matrix-stats",
    "analysis-common",
    "geo",
    "ingest-common",
    "ingest-geoip",
    "ingest-user-agent",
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
