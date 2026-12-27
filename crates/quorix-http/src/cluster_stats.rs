//! The index sections of `_cluster/stats` that are read from the index metadata: shard spread,
//! field types and analysis, and the counters of the local shards.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use quorix_common::{IndexMetadata, ShardState};
use serde_json::Value;

use crate::cluster_view::IndexView;
use crate::json_out::{write_json_str, write_key};
use crate::stats_model::StatsData;

/// `{"name":..,"count":..,"index_count":..}` rows, in the order of their names.
#[derive(Default)]
struct FeatureStats {
    rows: BTreeMap<String, (u64, u64)>,
}

impl FeatureStats {
    fn bump(&mut self, name: &str, new_for_index: bool) {
        let row = self.rows.entry(name.to_owned()).or_default();
        row.0 += 1;
        if new_for_index {
            row.1 += 1;
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.push(b'[');
        for (i, (name, (count, index_count))) in self.rows.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"name\":");
            write_json_str(out, name);
            out.extend_from_slice(
                format!(",\"count\":{count},\"index_count\":{index_count}}}").as_bytes(),
            );
        }
        out.push(b']');
    }
}

/// Visits every field mapping below `properties` and `fields`.
fn visit_mapping(
    node: &Value,
    visit: &mut dyn FnMut(&serde_json::Map<String, Value>),
    depth: usize,
) {
    if depth > 64 {
        return;
    }
    let Some(map) = node.as_object() else {
        return;
    };
    for key in ["properties", "fields"] {
        if let Some(Value::Object(children)) = map.get(key) {
            for child in children.values() {
                if let Some(field) = child.as_object() {
                    visit(field);
                    visit_mapping(child, visit, depth + 1);
                }
            }
        }
    }
}

fn mapping_of(meta: &IndexMetadata) -> Value {
    let (has_ds, has_dsq) =
        crate::templates_handler::default_search_analyzer_flags(&meta.settings.extra);
    quorix_index::render_mapping_json_with_analyzers(&meta.mapping, has_ds, has_dsq)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or(Value::Null)
}

fn analysis_of(meta: &IndexMetadata) -> serde_json::Map<String, Value> {
    meta.settings
        .extra
        .get("__quorix_analysis")
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .and_then(|v| match v {
            Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

fn group<'a>(
    analysis: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Vec<(&'a String, &'a serde_json::Map<String, Value>)> {
    match analysis.get(key) {
        Some(Value::Object(map)) => map
            .iter()
            .filter_map(|(name, v)| v.as_object().map(|o| (name, o)))
            .collect(),
        _ => Vec::new(),
    }
}

fn list_of(settings: &serde_json::Map<String, Value>, key: &str) -> Vec<String> {
    match settings.get(key) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

/// The `mappings` and `analysis` sections, written as `,"mappings":{..},"analysis":{..}`.
pub(crate) fn write_mappings_and_analysis(out: &mut Vec<u8>, metas: &[Arc<IndexMetadata>]) {
    let mut field_types = FeatureStats::default();
    let mut char_filter_types = FeatureStats::default();
    let mut tokenizer_types = FeatureStats::default();
    let mut filter_types = FeatureStats::default();
    let mut analyzer_types = FeatureStats::default();
    let mut built_in_char_filters = FeatureStats::default();
    let mut built_in_tokenizers = FeatureStats::default();
    let mut built_in_filters = FeatureStats::default();
    let mut built_in_analyzers = FeatureStats::default();
    for meta in metas {
        let mapping = mapping_of(meta);
        let mut index_types: BTreeSet<String> = BTreeSet::new();
        let mut index_analyzers: BTreeSet<String> = BTreeSet::new();
        visit_mapping(
            &mapping,
            &mut |field| {
                let kind = match field.get("type").and_then(Value::as_str) {
                    Some(t) => Some(t),
                    None if field.contains_key("properties") => Some("object"),
                    None => None,
                };
                if let Some(kind) = kind {
                    field_types.bump(kind, index_types.insert(kind.to_owned()));
                }
                for key in ["analyzer", "search_analyzer", "search_quote_analyzer"] {
                    if let Some(name) = field.get(key).and_then(Value::as_str) {
                        built_in_analyzers.bump(name, index_analyzers.insert(name.to_owned()));
                    }
                }
            },
            0,
        );
        let analysis = analysis_of(meta);
        let analyzers = group(&analysis, "analyzer");
        for (name, _) in &analyzers {
            built_in_analyzers.rows.remove(name.as_str());
        }
        let (mut seen_types, mut seen_cf, mut seen_tok, mut seen_tf) = (
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
        );
        for (_, analyzer) in &analyzers {
            let kind = analyzer
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("custom");
            analyzer_types.bump(kind, seen_types.insert(kind.to_owned()));
            for name in list_of(analyzer, "char_filter") {
                built_in_char_filters.bump(&name, seen_cf.insert(name.clone()));
            }
            for name in list_of(analyzer, "tokenizer") {
                built_in_tokenizers.bump(&name, seen_tok.insert(name.clone()));
            }
            for name in list_of(analyzer, "filter") {
                built_in_filters.bump(&name, seen_tf.insert(name.clone()));
            }
        }
        for (key, types, built_in) in [
            (
                "char_filter",
                &mut char_filter_types,
                &mut built_in_char_filters,
            ),
            ("tokenizer", &mut tokenizer_types, &mut built_in_tokenizers),
            ("filter", &mut filter_types, &mut built_in_filters),
        ] {
            let defined = group(&analysis, key);
            for (name, _) in &defined {
                built_in.rows.remove(name.as_str());
            }
            let mut seen = BTreeSet::new();
            for (_, settings) in &defined {
                if let Some(kind) = settings.get("type").and_then(Value::as_str) {
                    types.bump(kind, seen.insert(kind.to_owned()));
                }
            }
        }
    }
    out.extend_from_slice(b",\"mappings\":{\"field_types\":");
    field_types.write(out);
    out.extend_from_slice(b"},\"analysis\":{");
    for (i, (key, stats)) in [
        ("char_filter_types", &char_filter_types),
        ("tokenizer_types", &tokenizer_types),
        ("filter_types", &filter_types),
        ("analyzer_types", &analyzer_types),
        ("built_in_char_filters", &built_in_char_filters),
        ("built_in_tokenizers", &built_in_tokenizers),
        ("built_in_filters", &built_in_filters),
        ("built_in_analyzers", &built_in_analyzers),
    ]
    .into_iter()
    .enumerate()
    {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, key);
        stats.write(out);
    }
    out.push(b'}');
}

/// The `index` member of the shard section: spread of shards, primaries and replication over the
/// indices; absent without indices.
pub(crate) fn write_shard_spread(out: &mut Vec<u8>, indices: &[&IndexView]) {
    if indices.is_empty() {
        return;
    }
    let mut shards: Vec<f64> = Vec::with_capacity(indices.len());
    let mut primaries: Vec<f64> = Vec::with_capacity(indices.len());
    let mut replication: Vec<f64> = Vec::with_capacity(indices.len());
    for index in indices {
        let active = |r: &&quorix_common::ShardRouting| {
            matches!(r.state, ShardState::Started | ShardState::Relocating)
        };
        let total = index.routing.iter().filter(active).count() as f64;
        let primary = index
            .routing
            .iter()
            .filter(active)
            .filter(|r| r.primary)
            .count() as f64;
        shards.push(total);
        primaries.push(primary);
        replication.push(if primary > 0.0 {
            (total - primary) / primary
        } else {
            0.0
        });
    }
    out.extend_from_slice(b",\"index\":{");
    for (i, (key, values)) in [
        ("shards", &shards),
        ("primaries", &primaries),
        ("replication", &replication),
    ]
    .into_iter()
    .enumerate()
    {
        if i > 0 {
            out.push(b',');
        }
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let avg = values.iter().sum::<f64>() / values.len() as f64;
        write_key(out, key);
        let whole = key != "replication";
        out.extend_from_slice(b"{\"min\":");
        write_bound(out, min, whole);
        out.extend_from_slice(b",\"max\":");
        write_bound(out, max, whole);
        out.extend_from_slice(b",\"avg\":");
        write_number(out, avg);
        out.push(b'}');
    }
    out.push(b'}');
}

/// A bound is an integer for shard counts and a decimal for the replication.
fn write_bound(out: &mut Vec<u8>, value: f64, whole: bool) {
    if whole {
        out.extend_from_slice((value as u64).to_string().as_bytes());
    } else {
        write_number(out, value);
    }
}

/// A decimal number that keeps its `.0`.
fn write_number(out: &mut Vec<u8>, value: f64) {
    if value.fract() == 0.0 {
        out.extend_from_slice(format!("{value:.1}").as_bytes());
    } else {
        out.extend_from_slice(value.to_string().as_bytes());
    }
}

/// `,"fielddata":..,"query_cache":..,"completion":..,"segments":..` from the local counters.
pub(crate) fn write_local_sections(out: &mut Vec<u8>, data: &StatsData) {
    let fielddata: u64 = data.fielddata.values().sum();
    let completion: u64 = data.completion.values().sum();
    let qc = data.query_cache;
    out.extend_from_slice(
        format!(
            ",\"fielddata\":{{\"memory_size_in_bytes\":{fielddata},\"evictions\":0}},\
\"query_cache\":{{\"memory_size_in_bytes\":{},\"total_count\":{},\"hit_count\":{},\"miss_count\":{},\"cache_size\":{},\"cache_count\":{},\"evictions\":{}}},\
\"completion\":{{\"size_in_bytes\":{completion}}},\
\"segments\":{{\"count\":{},\"memory_in_bytes\":0,\"terms_memory_in_bytes\":0,\"stored_fields_memory_in_bytes\":0,\"term_vectors_memory_in_bytes\":0,\"norms_memory_in_bytes\":0,\"points_memory_in_bytes\":0,\"doc_values_memory_in_bytes\":0,\"index_writer_memory_in_bytes\":0,\"version_map_memory_in_bytes\":0,\"fixed_bit_set_memory_in_bytes\":0,\"max_unsafe_auto_id_timestamp\":-1,\
\"remote_store\":{{\"upload\":{{\"total_upload_size\":{{\"started_bytes\":0,\"succeeded_bytes\":0,\"failed_bytes\":0}},\"refresh_size_lag\":{{\"total_bytes\":0,\"max_bytes\":0}},\"max_refresh_time_lag_in_millis\":0,\"total_time_spent_in_millis\":0,\"pressure\":{{\"total_rejections\":0}}}},\"download\":{{\"total_download_size\":{{\"started_bytes\":0,\"succeeded_bytes\":0,\"failed_bytes\":0}},\"total_time_spent_in_millis\":0}}}},\
\"segment_replication\":{{\"max_bytes_behind\":0,\"total_bytes_behind\":0,\"max_replication_lag\":0}},\"file_sizes\":{{}}}}",
            qc.memory_size_in_bytes,
            qc.total_count(),
            qc.hit_count,
            qc.miss_count,
            qc.cache_size,
            qc.cache_count,
            qc.evictions,
            data.segments_count
        )
        .as_bytes(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_rows_count_uses_and_indices() {
        let mut stats = FeatureStats::default();
        stats.bump("stop", true);
        stats.bump("stop", false);
        stats.bump("keyword", true);
        let mut out = Vec::new();
        stats.write(&mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            r#"[{"name":"keyword","count":1,"index_count":1},{"name":"stop","count":2,"index_count":1}]"#
        );
    }

    #[test]
    fn spread_of_no_index_is_absent() {
        let mut out = Vec::new();
        write_shard_spread(&mut out, &[]);
        assert!(out.is_empty());
    }
}
