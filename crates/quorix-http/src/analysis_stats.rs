//! The `indices.analysis` section of the cluster stats: which analysis components the indices
//! define and which built-in ones they refer to.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::FieldMapping;
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;

/// Usage of one component name: how often it is used and by how many indices.
#[derive(Default)]
struct Usage {
    count: u64,
    indices: BTreeSet<String>,
}

#[derive(Default)]
struct Section(BTreeMap<String, Usage>);

impl Section {
    fn add(&mut self, name: &str, index: &str) {
        let usage = self.0.entry(name.to_owned()).or_default();
        usage.count += 1;
        usage.indices.insert(index.to_owned());
    }

    fn render(&self) -> Value {
        Value::Array(
            self.0
                .iter()
                .map(|(name, usage)| {
                    json!({"name": name, "count": usage.count, "index_count": usage.indices.len()})
                })
                .collect(),
        )
    }
}

fn names(value: Option<&Value>) -> Vec<&str> {
    match value {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn defined(analysis: &Map<String, Value>, kind: &str) -> BTreeMap<String, Value> {
    analysis
        .get(kind)
        .and_then(Value::as_object)
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default()
}

fn collect_fields(fields: &BTreeMap<String, FieldMapping>, out: &mut Vec<String>) {
    for field in fields.values() {
        out.extend(field.analyzer.iter().cloned());
        out.extend(quorix_index::field_search_analyzer(field).map(str::to_owned));
        out.extend(quorix_index::field_search_quote_analyzer(field).map(str::to_owned));
        collect_fields(&field.sub_fields, out);
    }
}

impl SingleNodeEngine {
    /// The analysis usage of all indices in the layout of the cluster stats response.
    pub(crate) fn analysis_stats_json(&self) -> Value {
        let mut char_filter_types = Section::default();
        let mut tokenizer_types = Section::default();
        let mut filter_types = Section::default();
        let mut analyzer_types = Section::default();
        let mut built_in_char_filters = Section::default();
        let mut built_in_tokenizers = Section::default();
        let mut built_in_filters = Section::default();
        let mut built_in_analyzers = Section::default();

        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        for (index, shard) in indices.iter() {
            let (analysis, mut used) = {
                let state = Self::lock(shard);
                let analysis = state
                    .metadata
                    .settings
                    .extra
                    .get("__quorix_analysis")
                    .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                let mut used = Vec::new();
                collect_fields(&state.metadata.mapping.fields, &mut used);
                (analysis, used)
            };
            let char_filters = defined(&analysis, "char_filter");
            let tokenizers = defined(&analysis, "tokenizer");
            let filters = defined(&analysis, "filter");
            let analyzers = defined(&analysis, "analyzer");
            for (defs, section) in [
                (&char_filters, &mut char_filter_types),
                (&tokenizers, &mut tokenizer_types),
                (&filters, &mut filter_types),
            ] {
                for def in defs.values() {
                    if let Some(kind) = def.get("type").and_then(Value::as_str) {
                        section.add(kind, index);
                    }
                }
            }
            for def in analyzers.values() {
                let kind = def.get("type").and_then(Value::as_str).unwrap_or("custom");
                analyzer_types.add(kind, index);
                if kind != "custom" {
                    continue;
                }
                for name in names(def.get("char_filter")) {
                    if !char_filters.contains_key(name) {
                        built_in_char_filters.add(name, index);
                    }
                }
                if let Some(name) = def.get("tokenizer").and_then(Value::as_str)
                    && !tokenizers.contains_key(name)
                {
                    built_in_tokenizers.add(name, index);
                }
                for name in names(def.get("filter")) {
                    if !filters.contains_key(name) {
                        built_in_filters.add(name, index);
                    }
                }
            }
            used.retain(|name| !analyzers.contains_key(name));
            for name in &used {
                built_in_analyzers.add(name.as_str(), index);
            }
        }
        json!({
            "char_filter_types": char_filter_types.render(),
            "tokenizer_types": tokenizer_types.render(),
            "filter_types": filter_types.render(),
            "analyzer_types": analyzer_types.render(),
            "built_in_char_filters": built_in_char_filters.render(),
            "built_in_tokenizers": built_in_tokenizers.render(),
            "built_in_filters": built_in_filters.render(),
            "built_in_analyzers": built_in_analyzers.render(),
        })
    }
}
