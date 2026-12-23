//! Index templates, component templates, legacy templates, and alias metadata types
//!.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Definition of an alias attached to a single index.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasDefinition {
    /// Raw JSON Query DSL filter string (validated at write time).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<String>,
    /// Optional routing value applied on write operations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_routing: Option<String>,
    /// Optional routing value applied on search operations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_routing: Option<String>,
    /// Optional shorthand routing value (sets both index and search routing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Marks this index as the unique write index for a multi-index alias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_write_index: Option<bool>,
    /// Marks this alias as hidden from wildcard expansion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_hidden: Option<bool>,
}

/// A single atomic action inside `POST /_aliases`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum AliasAction {
    /// Attach `alias` to `index` with the given definition.
    Add {
        /// Concrete index name.
        index: String,
        /// Alias name.
        alias: String,
        /// Alias configuration (filter, routing, `is_write_index`, etc.).
        #[serde(default)]
        definition: AliasDefinition,
    },
    /// Detach `alias` from `index`.
    Remove {
        /// Concrete index name.
        index: String,
        /// Alias name.
        alias: String,
    },
    /// Delete `index` and all aliases pointing to it atomically.
    RemoveIndex {
        /// Concrete index name.
        index: String,
    },
}

/// Shared template body holding raw JSON fragments for `settings`, `mappings`, and `aliases`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateBody {
    /// Raw JSON object string for index `settings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_json: Option<String>,
    /// Raw JSON object string for index `mappings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mappings_json: Option<String>,
    /// Alias definitions keyed by alias name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, AliasDefinition>,
}

/// Reusable component template (`_component_template/{name}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentTemplate {
    /// Component template name.
    pub name: String,
    /// Template payload (`settings`, `mappings`, `aliases`).
    #[serde(default)]
    pub template: TemplateBody,
    /// Optional user-defined version number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    /// Optional raw JSON metadata object (`_meta`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_json: Option<String>,
    /// Optional `allow_auto_create` flag contributed by this component.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_auto_create: Option<bool>,
}

/// Optional `data_stream` configuration block stored on composable index templates.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataStreamSpec {
    /// Whether backing indices are hidden by default.
    #[serde(default)]
    pub hidden: bool,
    /// Whether custom routing is permitted on write operations.
    #[serde(default)]
    pub allow_custom_routing: bool,
    /// Timestamp field name (defaults to `"@timestamp"` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_field: Option<String>,
}

/// Default mandatory timestamp field name for data streams.
pub const DEFAULT_DATA_STREAM_TIMESTAMP_FIELD: &str = "@timestamp";

fn default_timestamp_field() -> String {
    DEFAULT_DATA_STREAM_TIMESTAMP_FIELD.to_owned()
}

/// Persistent metadata for a data stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataStreamMetadata {
    /// Data stream name.
    pub name: String,
    /// Mandatory timestamp field name (defaults to `"@timestamp"`).
    #[serde(default = "default_timestamp_field")]
    pub timestamp_field: String,
    /// Monotonically increasing write-index generation (`1` on creation, incremented on rollover).
    pub generation: u64,
    /// Ordered list of backing indices (oldest first; last is the active write index).
    pub backing_indices: Vec<String>,
    /// Composable `_index_template` name matched when creating this data stream.
    pub template: String,
    /// Whether this data stream and its backing indices are hidden from wildcard expansion.
    #[serde(default)]
    pub hidden: bool,
    /// Whether custom routing is permitted on write operations.
    #[serde(default)]
    pub allow_custom_routing: bool,
    /// Creation timestamp in Unix epoch milliseconds.
    #[serde(default)]
    pub created_at_ms: i64,
}

impl DataStreamMetadata {
    /// Returns the active write backing index (last element in `backing_indices`).
    #[must_use]
    pub fn current_write_index(&self) -> Option<&str> {
        self.backing_indices.last().map(String::as_str)
    }
}

/// Composable index template (`_index_template/{name}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexTemplate {
    /// Composable index template name.
    pub name: String,
    /// Wildcard index patterns matched by this template.
    pub index_patterns: Vec<String>,
    /// Template priority (higher wins exclusively among composable templates).
    #[serde(default)]
    pub priority: u64,
    /// Ordered list of `_component_template` names composed before `template`.
    #[serde(default)]
    pub composed_of: Vec<String>,
    /// Inline template overrides applied after all `composed_of` components.
    #[serde(default)]
    pub template: TemplateBody,
    /// Optional user-defined version number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    /// Optional raw JSON metadata object (`_meta`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_json: Option<String>,
    /// When `Some(false)`, forbids auto-creating indices matching this template on write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_auto_create: Option<bool>,
    /// Optional `data_stream` block validated and stored for Data Streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_stream: Option<DataStreamSpec>,
}

/// Legacy index template (`_template/{name}`), lowest-precedence fallback behind composable templates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyIndexTemplate {
    /// Legacy template name.
    pub name: String,
    /// Wildcard index patterns matched by this template.
    pub index_patterns: Vec<String>,
    /// Merge order (ascending; higher `order` overrides lower `order`).
    #[serde(default)]
    pub order: i64,
    /// Raw JSON object string for index `settings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_json: Option<String>,
    /// Raw JSON object string for index `mappings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mappings_json: Option<String>,
    /// Alias definitions keyed by alias name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, AliasDefinition>,
    /// Optional user-defined version number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
}

/// Deterministic, non-backtracking glob match supporting `*` wildcards.
///
/// Runs in `O(|pattern| * |text|)` worst case with `O(1)` extra memory (never exponential).
#[must_use]
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Returns `true` if there exists at least one byte string matching both wildcard patterns `a`
/// and `b` (where `*` matches zero or more arbitrary bytes).
///
/// Uses exact dynamic programming in `O(|a| * |b|)` time and `O(|b|)` space with zero
/// backtracking.
#[must_use]
pub fn patterns_overlap(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let na = ab.len();
    let nb = bb.len();

    let mut next = vec![false; nb + 1];
    let mut curr = vec![false; nb + 1];
    next[nb] = true;
    for j in (0..nb).rev() {
        next[j] = bb[j] == b'*' && next[j + 1];
    }

    for i in (0..na).rev() {
        curr[nb] = ab[i] == b'*' && next[nb];
        for j in (0..nb).rev() {
            curr[j] = if ab[i] == b'*' || bb[j] == b'*' {
                next[j] || curr[j + 1]
            } else {
                ab[i] == bb[j] && next[j + 1]
            };
        }
        std::mem::swap(&mut curr, &mut next);
    }

    next[0]
}

/// Whether two sets of index patterns overlap in practice: a pattern with its `*` removed
/// (the shortest name it matches) is matched by a pattern of the other set.
#[must_use]
pub fn patterns_actually_overlap(first: &[String], second: &[String]) -> bool {
    let shortest_in = |from: &[String], others: &[String]| {
        from.iter().any(|pattern| {
            let shortest = pattern.replace('*', "");
            others.iter().any(|other| wildcard_match(other, &shortest))
        })
    };
    shortest_in(first, second) || shortest_in(second, first)
}

/// Persisted OpenSearch ingest pipeline definition (`_ingest/pipeline/{id}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestPipelineMetadata {
    /// Pipeline identifier (e.g. `"logs-parser"`).
    pub id: String,
    /// Optional human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional user-specified pipeline version number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    /// Canonical JSON definition body (`{"description":..., "version":..., "processors":[...], "on_failure":[...]}`).
    pub definition_json: String,
}
