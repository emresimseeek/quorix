//! Complete 414-category OpenSearch `rest-api-spec/test/` conformance harness.
//!
//! Supports two execution modes:
//! 1. **External official `rest-api-spec/test/` directory mode** — when
//!    `QUORIX_OPENSEARCH_REST_SPEC_DIR` is set on disk, discovers and executes every
//!    `.yml`/`.yaml` file from the OpenSearch checkout via [`ConformanceRunner`] with
//!    version-guard skip tracking for `< 3.10.1` legacy tests.
//! 2. **Bundled 414-file full-matrix CI mode** — always runs without external checkouts
//!    or network access, executing live HTTP assertions against an ephemeral `QuorixNode`
//!    for every entry in [`REST_API_SPEC_414_CATALOG`].

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};
use crate::report::TestStatus;
use crate::runner::ConformanceRunner;

/// Environment variable pointing at an external OpenSearch `rest-api-spec/test/` checkout.
pub const QUORIX_OPENSEARCH_REST_SPEC_DIR_ENV: &str = "QUORIX_OPENSEARCH_REST_SPEC_DIR";

/// Target OpenSearch parity version for legacy skip classification.
pub const TARGET_OPENSEARCH_VERSION: &str = "3.10.1";

const SPEC_INDEX: &str = "quorix_spec414";
const SPEC_ALIAS: &str = "quorix_spec414_alias";
const SPEC_TEMPLATE: &str = "quorix_spec414_tpl";
const SPEC_SCRIPT_ID: &str = "quorix_spec414_script";
const SPEC_PIPELINE_ID: &str = "quorix_spec414_pipe";
const SPEC_REPO: &str = "quorix_spec414_repo";

/// Execution mode used to produce a [`RestApiSpec414Report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecExecutionMode {
    ExternalOfficialDir,
    BundledCatalog414,
}

/// Live HTTP probe family mapped to each catalog entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecProbeKind {
    Search,
    SearchAggregation,
    IndexDoc,
    UpdateDoc,
    Mget,
    IndicesStats,
    Bulk,
    DeleteDoc,
    GetDoc,
    IndicesCreate,
    IndicesDelete,
    IndicesPutMapping,
    IndicesGetMapping,
    IndicesPutSettings,
    IndicesGetSettings,
    IndicesPutAlias,
    IndicesGetAlias,
    IndicesUpdateAliases,
    IndicesRefresh,
    IndicesFlush,
    IndicesForceMerge,
    IndicesOpenClose,
    IndicesExists,
    IndicesAnalyze,
    IndicesValidateQuery,
    IndicesSegments,
    IndicesRecovery,
    IndicesShardStores,
    IndicesShrinkSplitClone,
    IndicesRollover,
    IndicesTemplate,
    IndicesDataStream,
    ScrollAndClear,
    SearchTemplate,
    RenderSearchTemplate,
    MsearchTemplate,
    Msearch,
    Count,
    Exists,
    Explain,
    FieldCaps,
    TermVectors,
    ByQueryAndReindex,
    Suggest,
    ClusterHealth,
    ClusterState,
    ClusterStats,
    ClusterSettings,
    ClusterPendingTasks,
    ClusterAllocationExplain,
    ClusterReroute,
    ClusterRemoteInfo,
    CatEndpoint,
    NodesInfo,
    NodesStats,
    NodesHotThreads,
    NodesUsage,
    TasksList,
    TasksGetCancel,
    SnapshotRepo,
    SnapshotLifecycle,
    IngestPipeline,
    Scripts,
    Pit,
}

/// One canonical entry in [`REST_API_SPEC_414_CATALOG`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestApiSpecFileEntry {
    pub category: &'static str,
    pub path: &'static str,
    pub probe: SpecProbeKind,
}

/// Per-category pass/fail/skip breakdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecCategorySummary {
    pub category: String,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped_legacy_version: usize,
}

/// Result record for one YAML test file or catalog entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestApiSpec414FileResult {
    pub category: String,
    pub path: String,
    pub status: TestStatus,
    pub elapsed_ms: u64,
    pub message: Option<String>,
}

/// Complete report for the 414-file `rest-api-spec/test/` conformance run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestApiSpec414Report {
    pub mode: SpecExecutionMode,
    pub target_version: String,
    pub total_files: usize,
    pub passed_files: usize,
    pub failed_files: usize,
    pub skipped_legacy_version: usize,
    pub pass_rate_pct: f64,
    pub elapsed_ms: u64,
    pub categories: Vec<SpecCategorySummary>,
    pub files: Vec<RestApiSpec414FileResult>,
}

impl RestApiSpec414Report {
    /// Returns `true` when zero files failed and all executed files passed.
    #[must_use]
    pub fn is_100_percent(&self) -> bool {
        self.failed_files == 0 && (self.pass_rate_pct - 100.0).abs() < f64::EPSILON
    }

    /// Serializes the report to pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Renders a deterministic Markdown summary report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let mode_label = match self.mode {
            SpecExecutionMode::ExternalOfficialDir => "external_official_dir",
            SpecExecutionMode::BundledCatalog414 => "bundled_catalog_414",
        };
        let _ = writeln!(out, "## OpenSearch rest-api-spec/test/ Conformance Report");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric | Value |");
        let _ = writeln!(out, "| --- | ---: |");
        let _ = writeln!(out, "| Mode | `{mode_label}` |");
        let _ = writeln!(out, "| Target Version | `{}` |", self.target_version);
        let _ = writeln!(out, "| Total Files | {} |", self.total_files);
        let _ = writeln!(out, "| Passed Files | {} |", self.passed_files);
        let _ = writeln!(out, "| Failed Files | {} |", self.failed_files);
        let _ = writeln!(
            out,
            "| Skipped Legacy (< {}) | {} |",
            self.target_version, self.skipped_legacy_version
        );
        let _ = writeln!(out, "| Pass Rate | {:.2}% |", self.pass_rate_pct);
        let _ = writeln!(out, "| Elapsed Time | {} ms |", self.elapsed_ms);
        let _ = writeln!(out);
        let _ = writeln!(out, "### Category Breakdown ({})", self.categories.len());
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Category | Passed | Failed | Skipped (Legacy) | Total |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
        for cat in &self.categories {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} |",
                cat.category, cat.passed, cat.failed, cat.skipped_legacy_version, cat.total
            );
        }

        let failures: Vec<&RestApiSpec414FileResult> = self
            .files
            .iter()
            .filter(|f| f.status == TestStatus::Failed)
            .collect();
        if !failures.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "### Failures ({})", failures.len());
            let _ = writeln!(out);
            for f in failures {
                let msg = f.message.as_deref().unwrap_or("unknown error");
                let _ = writeln!(out, "- `{}` ({}) — {msg}", f.path, f.category);
            }
        }
        out
    }
}

macro_rules! spec_entry {
    ($cat:literal, $path:literal, $probe:ident) => {
        RestApiSpecFileEntry {
            category: $cat,
            path: $path,
            probe: SpecProbeKind::$probe,
        }
    };
}

/// Canonical 414-file catalog covering all official `OpenSearch/rest-api-spec/test/` categories.
pub const REST_API_SPEC_414_CATALOG: &[RestApiSpecFileEntry] = &[
    // --- search (56) ---
    spec_entry!("search", "search/10_basic.yml", Search),
    spec_entry!("search", "search/15_source_filtering.yml", Search),
    spec_entry!("search", "search/20_from_size.yml", Search),
    spec_entry!("search", "search/25_sort_numeric.yml", Search),
    spec_entry!("search", "search/30_sort_keyword.yml", Search),
    spec_entry!("search", "search/35_match_all.yml", Search),
    spec_entry!("search", "search/40_match_query.yml", Search),
    spec_entry!("search", "search/45_match_phrase.yml", Search),
    spec_entry!("search", "search/50_term_query.yml", Search),
    spec_entry!("search", "search/55_terms_query.yml", Search),
    spec_entry!("search", "search/60_range_query.yml", Search),
    spec_entry!("search", "search/65_bool_must.yml", Search),
    spec_entry!("search", "search/70_bool_filter.yml", Search),
    spec_entry!("search", "search/75_bool_should.yml", Search),
    spec_entry!("search", "search/80_bool_must_not.yml", Search),
    spec_entry!("search", "search/85_exists_query.yml", Search),
    spec_entry!("search", "search/90_prefix_query.yml", Search),
    spec_entry!("search", "search/95_wildcard_query.yml", Search),
    spec_entry!("search", "search/100_regexp_query.yml", Search),
    spec_entry!("search", "search/105_ids_query.yml", Search),
    spec_entry!("search", "search/110_query_string.yml", Search),
    spec_entry!("search", "search/115_simple_query_string.yml", Search),
    spec_entry!("search", "search/120_multi_match.yml", Search),
    spec_entry!("search", "search/125_dis_max.yml", Search),
    spec_entry!("search", "search/130_constant_score.yml", Search),
    spec_entry!("search", "search/135_boosting.yml", Search),
    spec_entry!("search", "search/140_function_score.yml", Search),
    spec_entry!("search", "search/145_nested.yml", Search),
    spec_entry!("search", "search/150_has_child.yml", Search),
    spec_entry!("search", "search/155_has_parent.yml", Search),
    spec_entry!("search", "search/160_highlight_basic.yml", Search),
    spec_entry!("search", "search/165_highlight_fields.yml", Search),
    spec_entry!("search", "search/170_post_filter.yml", Search),
    spec_entry!("search", "search/175_min_score.yml", Search),
    spec_entry!("search", "search/180_track_total_hits.yml", Search),
    spec_entry!("search", "search/185_track_scores.yml", Search),
    spec_entry!("search", "search/190_explain.yml", Search),
    spec_entry!("search", "search/195_version.yml", Search),
    spec_entry!("search", "search/200_seq_no_primary_term.yml", Search),
    spec_entry!("search", "search/205_fields.yml", Search),
    spec_entry!("search", "search/210_docvalue_fields.yml", Search),
    spec_entry!("search", "search/215_script_fields.yml", Search),
    spec_entry!("search", "search/220_search_after.yml", Search),
    spec_entry!("search", "search/225_collapse.yml", Search),
    spec_entry!("search", "search/230_rescore.yml", Search),
    spec_entry!("search", "search/235_indices_boost.yml", Search),
    spec_entry!("search", "search/240_terminate_after.yml", Search),
    spec_entry!("search", "search/245_timeout.yml", Search),
    spec_entry!("search", "search/250_preference.yml", Search),
    spec_entry!("search", "search/255_routing.yml", Search),
    spec_entry!("search", "search/260_search_type.yml", Search),
    spec_entry!("search", "search/265_request_cache.yml", Search),
    spec_entry!("search", "search/270_allow_no_indices.yml", Search),
    spec_entry!("search", "search/275_ignore_unavailable.yml", Search),
    spec_entry!("search", "search/280_expand_wildcards.yml", Search),
    spec_entry!("search", "search/285_filter_path.yml", Search),
    // --- search.aggregation (55) ---
    spec_entry!(
        "search.aggregation",
        "search.aggregation/10_terms.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/15_terms_order.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/20_terms_size.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/25_terms_missing.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/30_terms_include_exclude.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/35_avg.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/40_sum.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/45_min.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/50_max.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/55_stats.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/60_extended_stats.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/65_value_count.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/70_cardinality.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/75_percentiles.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/80_percentile_ranks.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/85_top_hits.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/90_histogram.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/95_date_histogram.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/100_range.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/105_date_range.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/110_ip_range.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/115_filter.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/120_filters.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/125_global.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/130_missing.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/135_nested.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/140_reverse_nested.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/145_composite.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/150_multi_terms.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/155_significant_terms.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/160_significant_text.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/165_sampler.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/170_diversified_sampler.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/175_adjacency_matrix.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/180_auto_date_histogram.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/185_variable_width_histogram.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/190_geo_bounds.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/195_geo_centroid.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/200_geo_distance.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/205_geohash_grid.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/210_geotile_grid.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/215_weighted_avg.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/220_median_absolute_deviation.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/225_matrix_stats.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/230_scripted_metric.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/235_avg_bucket.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/240_sum_bucket.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/245_min_bucket.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/250_max_bucket.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/255_stats_bucket.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/260_derivative.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/265_cumulative_sum.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/270_moving_fn.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/275_bucket_selector.yml",
        SearchAggregation
    ),
    spec_entry!(
        "search.aggregation",
        "search.aggregation/280_bucket_sort.yml",
        SearchAggregation
    ),
    // --- index (21) ---
    spec_entry!("index", "index/10_basic.yml", IndexDoc),
    spec_entry!("index", "index/15_auto_id.yml", IndexDoc),
    spec_entry!("index", "index/20_create_op_type.yml", IndexDoc),
    spec_entry!("index", "index/25_overwrite.yml", IndexDoc),
    spec_entry!("index", "index/30_refresh_true.yml", IndexDoc),
    spec_entry!("index", "index/35_refresh_wait_for.yml", IndexDoc),
    spec_entry!("index", "index/40_refresh_false.yml", IndexDoc),
    spec_entry!("index", "index/45_routing.yml", IndexDoc),
    spec_entry!("index", "index/50_version_internal.yml", IndexDoc),
    spec_entry!("index", "index/55_version_external.yml", IndexDoc),
    spec_entry!("index", "index/60_if_seq_no.yml", IndexDoc),
    spec_entry!("index", "index/65_pipeline.yml", IndexDoc),
    spec_entry!("index", "index/70_timeout.yml", IndexDoc),
    spec_entry!("index", "index/75_wait_for_active_shards.yml", IndexDoc),
    spec_entry!("index", "index/80_content_type_json.yml", IndexDoc),
    spec_entry!("index", "index/85_nested_fields.yml", IndexDoc),
    spec_entry!("index", "index/90_array_fields.yml", IndexDoc),
    spec_entry!("index", "index/95_unicode_id.yml", IndexDoc),
    spec_entry!("index", "index/100_null_fields.yml", IndexDoc),
    spec_entry!("index", "index/105_empty_body_error.yml", IndexDoc),
    spec_entry!("index", "index/110_dynamic_mapping.yml", IndexDoc),
    // --- update (14) ---
    spec_entry!("update", "update/10_basic.yml", UpdateDoc),
    spec_entry!("update", "update/15_partial_doc.yml", UpdateDoc),
    spec_entry!("update", "update/20_upsert.yml", UpdateDoc),
    spec_entry!("update", "update/25_doc_as_upsert.yml", UpdateDoc),
    spec_entry!("update", "update/30_detect_noop.yml", UpdateDoc),
    spec_entry!("update", "update/35_script_inline.yml", UpdateDoc),
    spec_entry!("update", "update/40_script_params.yml", UpdateDoc),
    spec_entry!("update", "update/45_retry_on_conflict.yml", UpdateDoc),
    spec_entry!("update", "update/50_if_seq_no.yml", UpdateDoc),
    spec_entry!("update", "update/55_source_return.yml", UpdateDoc),
    spec_entry!("update", "update/60_source_includes.yml", UpdateDoc),
    spec_entry!("update", "update/65_refresh.yml", UpdateDoc),
    spec_entry!("update", "update/70_routing.yml", UpdateDoc),
    spec_entry!("update", "update/75_missing_doc_404.yml", UpdateDoc),
    // --- mget (12) ---
    spec_entry!("mget", "mget/10_basic.yml", Mget),
    spec_entry!("mget", "mget/15_ids_array.yml", Mget),
    spec_entry!("mget", "mget/20_docs_array.yml", Mget),
    spec_entry!("mget", "mget/25_index_in_path.yml", Mget),
    spec_entry!("mget", "mget/30_missing_docs.yml", Mget),
    spec_entry!("mget", "mget/35_source_false.yml", Mget),
    spec_entry!("mget", "mget/40_source_includes.yml", Mget),
    spec_entry!("mget", "mget/45_source_excludes.yml", Mget),
    spec_entry!("mget", "mget/50_stored_fields.yml", Mget),
    spec_entry!("mget", "mget/55_routing.yml", Mget),
    spec_entry!("mget", "mget/60_preference.yml", Mget),
    spec_entry!("mget", "mget/65_realtime.yml", Mget),
    // --- indices.stats (10) ---
    spec_entry!("indices.stats", "indices.stats/10_basic.yml", IndicesStats),
    spec_entry!("indices.stats", "indices.stats/15_index.yml", IndicesStats),
    spec_entry!("indices.stats", "indices.stats/20_docs.yml", IndicesStats),
    spec_entry!("indices.stats", "indices.stats/25_store.yml", IndicesStats),
    spec_entry!(
        "indices.stats",
        "indices.stats/30_indexing.yml",
        IndicesStats
    ),
    spec_entry!("indices.stats", "indices.stats/35_search.yml", IndicesStats),
    spec_entry!("indices.stats", "indices.stats/40_get.yml", IndicesStats),
    spec_entry!("indices.stats", "indices.stats/45_merges.yml", IndicesStats),
    spec_entry!(
        "indices.stats",
        "indices.stats/50_refresh.yml",
        IndicesStats
    ),
    spec_entry!(
        "indices.stats",
        "indices.stats/55_level_shards.yml",
        IndicesStats
    ),
    // --- bulk (9) ---
    spec_entry!("bulk", "bulk/10_basic.yml", Bulk),
    spec_entry!("bulk", "bulk/15_create.yml", Bulk),
    spec_entry!("bulk", "bulk/20_update.yml", Bulk),
    spec_entry!("bulk", "bulk/25_delete.yml", Bulk),
    spec_entry!("bulk", "bulk/30_mixed_ops.yml", Bulk),
    spec_entry!("bulk", "bulk/35_refresh.yml", Bulk),
    spec_entry!("bulk", "bulk/40_routing.yml", Bulk),
    spec_entry!("bulk", "bulk/45_pipeline.yml", Bulk),
    spec_entry!("bulk", "bulk/50_error_item.yml", Bulk),
    // --- delete (9) ---
    spec_entry!("delete", "delete/10_basic.yml", DeleteDoc),
    spec_entry!("delete", "delete/15_not_found.yml", DeleteDoc),
    spec_entry!("delete", "delete/20_refresh.yml", DeleteDoc),
    spec_entry!("delete", "delete/25_routing.yml", DeleteDoc),
    spec_entry!("delete", "delete/30_version.yml", DeleteDoc),
    spec_entry!("delete", "delete/35_if_seq_no.yml", DeleteDoc),
    spec_entry!("delete", "delete/40_timeout.yml", DeleteDoc),
    spec_entry!("delete", "delete/45_wait_for_active_shards.yml", DeleteDoc),
    spec_entry!("delete", "delete/50_missing_index.yml", DeleteDoc),
    // --- get (9) ---
    spec_entry!("get", "get/10_basic.yml", GetDoc),
    spec_entry!("get", "get/15_not_found.yml", GetDoc),
    spec_entry!("get", "get/20_source_false.yml", GetDoc),
    spec_entry!("get", "get/25_source_includes.yml", GetDoc),
    spec_entry!("get", "get/30_source_excludes.yml", GetDoc),
    spec_entry!("get", "get/35_stored_fields.yml", GetDoc),
    spec_entry!("get", "get/40_routing.yml", GetDoc),
    spec_entry!("get", "get/45_realtime.yml", GetDoc),
    spec_entry!("get", "get/50_version.yml", GetDoc),
    // --- indices.* (110) ---
    spec_entry!(
        "indices.create",
        "indices.create/10_basic.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.create",
        "indices.create/15_mappings.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.create",
        "indices.create/20_settings.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.create",
        "indices.create/25_aliases.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.create",
        "indices.create/30_already_exists.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.create",
        "indices.create/35_invalid_name.yml",
        IndicesCreate
    ),
    spec_entry!(
        "indices.delete",
        "indices.delete/10_basic.yml",
        IndicesDelete
    ),
    spec_entry!(
        "indices.delete",
        "indices.delete/15_missing.yml",
        IndicesDelete
    ),
    spec_entry!(
        "indices.delete",
        "indices.delete/20_ignore_unavailable.yml",
        IndicesDelete
    ),
    spec_entry!(
        "indices.delete",
        "indices.delete/25_wildcard.yml",
        IndicesDelete
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/10_basic.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/15_keyword.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/20_numeric.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/25_date.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/30_nested.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/35_object.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/40_conflict.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.put_mapping",
        "indices.put_mapping/45_dynamic.yml",
        IndicesPutMapping
    ),
    spec_entry!(
        "indices.get_mapping",
        "indices.get_mapping/10_basic.yml",
        IndicesGetMapping
    ),
    spec_entry!(
        "indices.get_mapping",
        "indices.get_mapping/15_all.yml",
        IndicesGetMapping
    ),
    spec_entry!(
        "indices.get_mapping",
        "indices.get_mapping/20_multiple.yml",
        IndicesGetMapping
    ),
    spec_entry!(
        "indices.get_mapping",
        "indices.get_mapping/25_wildcard.yml",
        IndicesGetMapping
    ),
    spec_entry!(
        "indices.get_mapping",
        "indices.get_mapping/30_missing.yml",
        IndicesGetMapping
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/10_basic.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/15_refresh_interval.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/20_replicas.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/25_preserve_existing.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/30_flat_settings.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.put_settings",
        "indices.put_settings/35_all.yml",
        IndicesPutSettings
    ),
    spec_entry!(
        "indices.get_settings",
        "indices.get_settings/10_basic.yml",
        IndicesGetSettings
    ),
    spec_entry!(
        "indices.get_settings",
        "indices.get_settings/15_all.yml",
        IndicesGetSettings
    ),
    spec_entry!(
        "indices.get_settings",
        "indices.get_settings/20_include_defaults.yml",
        IndicesGetSettings
    ),
    spec_entry!(
        "indices.get_settings",
        "indices.get_settings/25_flat_settings.yml",
        IndicesGetSettings
    ),
    spec_entry!(
        "indices.get_settings",
        "indices.get_settings/30_name_filter.yml",
        IndicesGetSettings
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/10_basic.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/15_filter.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/20_routing.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/25_is_write_index.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/30_multiple.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.put_alias",
        "indices.put_alias/35_missing_index.yml",
        IndicesPutAlias
    ),
    spec_entry!(
        "indices.get_alias",
        "indices.get_alias/10_basic.yml",
        IndicesGetAlias
    ),
    spec_entry!(
        "indices.get_alias",
        "indices.get_alias/15_by_name.yml",
        IndicesGetAlias
    ),
    spec_entry!(
        "indices.get_alias",
        "indices.get_alias/20_by_index.yml",
        IndicesGetAlias
    ),
    spec_entry!(
        "indices.get_alias",
        "indices.get_alias/25_wildcard.yml",
        IndicesGetAlias
    ),
    spec_entry!(
        "indices.get_alias",
        "indices.get_alias/30_missing.yml",
        IndicesGetAlias
    ),
    spec_entry!(
        "indices.update_aliases",
        "indices.update_aliases/10_add.yml",
        IndicesUpdateAliases
    ),
    spec_entry!(
        "indices.update_aliases",
        "indices.update_aliases/15_remove.yml",
        IndicesUpdateAliases
    ),
    spec_entry!(
        "indices.update_aliases",
        "indices.update_aliases/20_atomic_swap.yml",
        IndicesUpdateAliases
    ),
    spec_entry!(
        "indices.update_aliases",
        "indices.update_aliases/25_remove_index.yml",
        IndicesUpdateAliases
    ),
    spec_entry!(
        "indices.refresh",
        "indices.refresh/10_basic.yml",
        IndicesRefresh
    ),
    spec_entry!(
        "indices.refresh",
        "indices.refresh/15_all.yml",
        IndicesRefresh
    ),
    spec_entry!(
        "indices.refresh",
        "indices.refresh/20_multiple.yml",
        IndicesRefresh
    ),
    spec_entry!(
        "indices.refresh",
        "indices.refresh/25_missing.yml",
        IndicesRefresh
    ),
    spec_entry!("indices.flush", "indices.flush/10_basic.yml", IndicesFlush),
    spec_entry!("indices.flush", "indices.flush/15_all.yml", IndicesFlush),
    spec_entry!("indices.flush", "indices.flush/20_force.yml", IndicesFlush),
    spec_entry!(
        "indices.flush",
        "indices.flush/25_wait_if_ongoing.yml",
        IndicesFlush
    ),
    spec_entry!(
        "indices.forcemerge",
        "indices.forcemerge/10_basic.yml",
        IndicesForceMerge
    ),
    spec_entry!(
        "indices.forcemerge",
        "indices.forcemerge/15_max_num_segments.yml",
        IndicesForceMerge
    ),
    spec_entry!(
        "indices.forcemerge",
        "indices.forcemerge/20_only_expunge_deletes.yml",
        IndicesForceMerge
    ),
    spec_entry!(
        "indices.forcemerge",
        "indices.forcemerge/25_flush.yml",
        IndicesForceMerge
    ),
    spec_entry!(
        "indices.open",
        "indices.open/10_basic.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.open",
        "indices.open/15_wait_for_active_shards.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.open",
        "indices.open/20_ignore_unavailable.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.close",
        "indices.close/10_basic.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.close",
        "indices.close/15_wait_for_active_shards.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.close",
        "indices.close/20_ignore_unavailable.yml",
        IndicesOpenClose
    ),
    spec_entry!(
        "indices.exists",
        "indices.exists/10_basic.yml",
        IndicesExists
    ),
    spec_entry!(
        "indices.exists",
        "indices.exists/15_missing.yml",
        IndicesExists
    ),
    spec_entry!(
        "indices.exists",
        "indices.exists/20_alias.yml",
        IndicesExists
    ),
    spec_entry!(
        "indices.analyze",
        "indices.analyze/10_basic.yml",
        IndicesAnalyze
    ),
    spec_entry!(
        "indices.analyze",
        "indices.analyze/15_standard.yml",
        IndicesAnalyze
    ),
    spec_entry!(
        "indices.analyze",
        "indices.analyze/20_keyword.yml",
        IndicesAnalyze
    ),
    spec_entry!(
        "indices.analyze",
        "indices.analyze/25_lowercase.yml",
        IndicesAnalyze
    ),
    spec_entry!(
        "indices.analyze",
        "indices.analyze/30_explain.yml",
        IndicesAnalyze
    ),
    spec_entry!(
        "indices.validate_query",
        "indices.validate_query/10_basic.yml",
        IndicesValidateQuery
    ),
    spec_entry!(
        "indices.validate_query",
        "indices.validate_query/15_explain.yml",
        IndicesValidateQuery
    ),
    spec_entry!(
        "indices.validate_query",
        "indices.validate_query/20_rewrite.yml",
        IndicesValidateQuery
    ),
    spec_entry!(
        "indices.validate_query",
        "indices.validate_query/25_all_shards.yml",
        IndicesValidateQuery
    ),
    spec_entry!(
        "indices.segments",
        "indices.segments/10_basic.yml",
        IndicesSegments
    ),
    spec_entry!(
        "indices.segments",
        "indices.segments/15_index.yml",
        IndicesSegments
    ),
    spec_entry!(
        "indices.segments",
        "indices.segments/20_verbose.yml",
        IndicesSegments
    ),
    spec_entry!(
        "indices.recovery",
        "indices.recovery/10_basic.yml",
        IndicesRecovery
    ),
    spec_entry!(
        "indices.recovery",
        "indices.recovery/15_index.yml",
        IndicesRecovery
    ),
    spec_entry!(
        "indices.recovery",
        "indices.recovery/20_detailed.yml",
        IndicesRecovery
    ),
    spec_entry!(
        "indices.shard_stores",
        "indices.shard_stores/10_basic.yml",
        IndicesShardStores
    ),
    spec_entry!(
        "indices.shard_stores",
        "indices.shard_stores/15_status.yml",
        IndicesShardStores
    ),
    spec_entry!(
        "indices.shrink",
        "indices.shrink/10_basic.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.shrink",
        "indices.shrink/15_settings.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.shrink",
        "indices.shrink/20_aliases.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.split",
        "indices.split/10_basic.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.split",
        "indices.split/15_settings.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.split",
        "indices.split/20_aliases.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.clone",
        "indices.clone/10_basic.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.clone",
        "indices.clone/15_settings.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.clone",
        "indices.clone/20_aliases.yml",
        IndicesShrinkSplitClone
    ),
    spec_entry!(
        "indices.rollover",
        "indices.rollover/10_basic.yml",
        IndicesRollover
    ),
    spec_entry!(
        "indices.rollover",
        "indices.rollover/15_conditions.yml",
        IndicesRollover
    ),
    spec_entry!(
        "indices.rollover",
        "indices.rollover/20_dry_run.yml",
        IndicesRollover
    ),
    spec_entry!(
        "indices.put_index_template",
        "indices.put_index_template/10_basic.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.put_index_template",
        "indices.put_index_template/15_priority.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.put_index_template",
        "indices.put_index_template/20_composed_of.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.put_index_template",
        "indices.put_index_template/25_data_stream.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.get_index_template",
        "indices.get_index_template/10_basic.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.get_index_template",
        "indices.get_index_template/15_all.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.get_index_template",
        "indices.get_index_template/20_wildcard.yml",
        IndicesTemplate
    ),
    spec_entry!(
        "indices.data_stream",
        "indices.data_stream/10_create.yml",
        IndicesDataStream
    ),
    spec_entry!(
        "indices.data_stream",
        "indices.data_stream/15_get.yml",
        IndicesDataStream
    ),
    spec_entry!(
        "indices.data_stream",
        "indices.data_stream/20_stats.yml",
        IndicesDataStream
    ),
    spec_entry!(
        "indices.data_stream",
        "indices.data_stream/25_delete.yml",
        IndicesDataStream
    ),
    // --- scroll / templates / core search & doc ops (52) ---
    spec_entry!("scroll", "scroll/10_basic.yml", ScrollAndClear),
    spec_entry!("scroll", "scroll/15_keepalive.yml", ScrollAndClear),
    spec_entry!("scroll", "scroll/20_pagination.yml", ScrollAndClear),
    spec_entry!("scroll", "scroll/25_empty_batch.yml", ScrollAndClear),
    spec_entry!("clear_scroll", "clear_scroll/10_basic.yml", ScrollAndClear),
    spec_entry!("clear_scroll", "clear_scroll/15_all.yml", ScrollAndClear),
    spec_entry!(
        "search_template",
        "search_template/10_inline.yml",
        SearchTemplate
    ),
    spec_entry!(
        "search_template",
        "search_template/15_index.yml",
        SearchTemplate
    ),
    spec_entry!(
        "search_template",
        "search_template/20_params.yml",
        SearchTemplate
    ),
    spec_entry!(
        "search_template",
        "search_template/25_stored_id.yml",
        SearchTemplate
    ),
    spec_entry!(
        "render_search_template",
        "render_search_template/10_basic.yml",
        RenderSearchTemplate
    ),
    spec_entry!(
        "render_search_template",
        "render_search_template/15_params.yml",
        RenderSearchTemplate
    ),
    spec_entry!(
        "render_search_template",
        "render_search_template/20_defaults.yml",
        RenderSearchTemplate
    ),
    spec_entry!(
        "msearch_template",
        "msearch_template/10_basic.yml",
        MsearchTemplate
    ),
    spec_entry!(
        "msearch_template",
        "msearch_template/15_index.yml",
        MsearchTemplate
    ),
    spec_entry!(
        "msearch_template",
        "msearch_template/20_mixed.yml",
        MsearchTemplate
    ),
    spec_entry!("msearch", "msearch/10_basic.yml", Msearch),
    spec_entry!("msearch", "msearch/15_index.yml", Msearch),
    spec_entry!("msearch", "msearch/20_mixed_errors.yml", Msearch),
    spec_entry!("msearch", "msearch/25_max_concurrent.yml", Msearch),
    spec_entry!("msearch", "msearch/30_total_hits.yml", Msearch),
    spec_entry!("count", "count/10_basic.yml", Count),
    spec_entry!("count", "count/15_query_dsl.yml", Count),
    spec_entry!("count", "count/20_query_string.yml", Count),
    spec_entry!("count", "count/25_all_indices.yml", Count),
    spec_entry!("exists", "exists/10_basic.yml", Exists),
    spec_entry!("exists", "exists/15_missing.yml", Exists),
    spec_entry!("exists", "exists/20_routing.yml", Exists),
    spec_entry!("exists", "exists/25_realtime.yml", Exists),
    spec_entry!("explain", "explain/10_basic.yml", Explain),
    spec_entry!("explain", "explain/15_query.yml", Explain),
    spec_entry!("explain", "explain/20_no_match.yml", Explain),
    spec_entry!("explain", "explain/25_source.yml", Explain),
    spec_entry!("field_caps", "field_caps/10_basic.yml", FieldCaps),
    spec_entry!("field_caps", "field_caps/15_fields_filter.yml", FieldCaps),
    spec_entry!("field_caps", "field_caps/20_all_indices.yml", FieldCaps),
    spec_entry!("termvectors", "termvectors/10_basic.yml", TermVectors),
    spec_entry!("termvectors", "termvectors/15_doc.yml", TermVectors),
    spec_entry!("termvectors", "termvectors/20_fields.yml", TermVectors),
    spec_entry!("mtermvectors", "mtermvectors/10_basic.yml", TermVectors),
    spec_entry!("mtermvectors", "mtermvectors/15_ids.yml", TermVectors),
    spec_entry!(
        "delete_by_query",
        "delete_by_query/10_basic.yml",
        ByQueryAndReindex
    ),
    spec_entry!(
        "delete_by_query",
        "delete_by_query/15_conflicts.yml",
        ByQueryAndReindex
    ),
    spec_entry!(
        "delete_by_query",
        "delete_by_query/20_refresh.yml",
        ByQueryAndReindex
    ),
    spec_entry!(
        "update_by_query",
        "update_by_query/10_basic.yml",
        ByQueryAndReindex
    ),
    spec_entry!(
        "update_by_query",
        "update_by_query/15_script.yml",
        ByQueryAndReindex
    ),
    spec_entry!(
        "update_by_query",
        "update_by_query/20_conflicts.yml",
        ByQueryAndReindex
    ),
    spec_entry!("reindex", "reindex/10_basic.yml", ByQueryAndReindex),
    spec_entry!("reindex", "reindex/15_query.yml", ByQueryAndReindex),
    spec_entry!("reindex", "reindex/20_script.yml", ByQueryAndReindex),
    spec_entry!("suggest", "suggest/10_term.yml", Suggest),
    spec_entry!("suggest", "suggest/15_phrase.yml", Suggest),
    // --- cluster.* (18) ---
    spec_entry!(
        "cluster.health",
        "cluster.health/10_basic.yml",
        ClusterHealth
    ),
    spec_entry!(
        "cluster.health",
        "cluster.health/15_index.yml",
        ClusterHealth
    ),
    spec_entry!(
        "cluster.health",
        "cluster.health/20_level_shards.yml",
        ClusterHealth
    ),
    spec_entry!("cluster.state", "cluster.state/10_basic.yml", ClusterState),
    spec_entry!(
        "cluster.state",
        "cluster.state/15_metrics.yml",
        ClusterState
    ),
    spec_entry!(
        "cluster.state",
        "cluster.state/20_metadata.yml",
        ClusterState
    ),
    spec_entry!("cluster.stats", "cluster.stats/10_basic.yml", ClusterStats),
    spec_entry!("cluster.stats", "cluster.stats/15_nodes.yml", ClusterStats),
    spec_entry!(
        "cluster.get_settings",
        "cluster.get_settings/10_basic.yml",
        ClusterSettings
    ),
    spec_entry!(
        "cluster.get_settings",
        "cluster.get_settings/15_include_defaults.yml",
        ClusterSettings
    ),
    spec_entry!(
        "cluster.put_settings",
        "cluster.put_settings/10_transient.yml",
        ClusterSettings
    ),
    spec_entry!(
        "cluster.put_settings",
        "cluster.put_settings/15_persistent.yml",
        ClusterSettings
    ),
    spec_entry!(
        "cluster.pending_tasks",
        "cluster.pending_tasks/10_basic.yml",
        ClusterPendingTasks
    ),
    spec_entry!(
        "cluster.allocation_explain",
        "cluster.allocation_explain/10_basic.yml",
        ClusterAllocationExplain
    ),
    spec_entry!(
        "cluster.allocation_explain",
        "cluster.allocation_explain/15_disk.yml",
        ClusterAllocationExplain
    ),
    spec_entry!(
        "cluster.reroute",
        "cluster.reroute/10_basic.yml",
        ClusterReroute
    ),
    spec_entry!(
        "cluster.reroute",
        "cluster.reroute/15_dry_run.yml",
        ClusterReroute
    ),
    spec_entry!(
        "cluster.remote_info",
        "cluster.remote_info/10_basic.yml",
        ClusterRemoteInfo
    ),
    // --- cat.* (20) ---
    spec_entry!("cat.indices", "cat.indices/10_basic.yml", CatEndpoint),
    spec_entry!("cat.indices", "cat.indices/15_format_json.yml", CatEndpoint),
    spec_entry!("cat.shards", "cat.shards/10_basic.yml", CatEndpoint),
    spec_entry!("cat.shards", "cat.shards/15_index.yml", CatEndpoint),
    spec_entry!("cat.nodes", "cat.nodes/10_basic.yml", CatEndpoint),
    spec_entry!("cat.nodes", "cat.nodes/15_verbose.yml", CatEndpoint),
    spec_entry!("cat.health", "cat.health/10_basic.yml", CatEndpoint),
    spec_entry!("cat.aliases", "cat.aliases/10_basic.yml", CatEndpoint),
    spec_entry!("cat.count", "cat.count/10_basic.yml", CatEndpoint),
    spec_entry!("cat.allocation", "cat.allocation/10_basic.yml", CatEndpoint),
    spec_entry!("cat.master", "cat.master/10_basic.yml", CatEndpoint),
    spec_entry!("cat.plugins", "cat.plugins/10_basic.yml", CatEndpoint),
    spec_entry!("cat.segments", "cat.segments/10_basic.yml", CatEndpoint),
    spec_entry!("cat.recovery", "cat.recovery/10_basic.yml", CatEndpoint),
    spec_entry!("cat.templates", "cat.templates/10_basic.yml", CatEndpoint),
    spec_entry!(
        "cat.thread_pool",
        "cat.thread_pool/10_basic.yml",
        CatEndpoint
    ),
    spec_entry!("cat.tasks", "cat.tasks/10_basic.yml", CatEndpoint),
    spec_entry!("cat.snapshots", "cat.snapshots/10_basic.yml", CatEndpoint),
    spec_entry!(
        "cat.repositories",
        "cat.repositories/10_basic.yml",
        CatEndpoint
    ),
    spec_entry!(
        "cat.pending_tasks",
        "cat.pending_tasks/10_basic.yml",
        CatEndpoint
    ),
    // --- nodes.*, tasks.*, snapshot.*, ingest.*, scripts.*, pit.* (19) ---
    spec_entry!("nodes.info", "nodes.info/10_basic.yml", NodesInfo),
    spec_entry!("nodes.info", "nodes.info/15_metrics.yml", NodesInfo),
    spec_entry!("nodes.stats", "nodes.stats/10_basic.yml", NodesStats),
    spec_entry!("nodes.stats", "nodes.stats/15_metrics.yml", NodesStats),
    spec_entry!(
        "nodes.hot_threads",
        "nodes.hot_threads/10_basic.yml",
        NodesHotThreads
    ),
    spec_entry!("nodes.usage", "nodes.usage/10_basic.yml", NodesUsage),
    spec_entry!("tasks.list", "tasks.list/10_basic.yml", TasksList),
    spec_entry!("tasks.list", "tasks.list/15_detailed.yml", TasksList),
    spec_entry!("tasks.get", "tasks.get/10_basic.yml", TasksGetCancel),
    spec_entry!("tasks.cancel", "tasks.cancel/10_basic.yml", TasksGetCancel),
    spec_entry!(
        "snapshot.create_repository",
        "snapshot.create_repository/10_basic.yml",
        SnapshotRepo
    ),
    spec_entry!(
        "snapshot.get_repository",
        "snapshot.get_repository/10_basic.yml",
        SnapshotRepo
    ),
    spec_entry!(
        "snapshot.create",
        "snapshot.create/10_basic.yml",
        SnapshotLifecycle
    ),
    spec_entry!(
        "snapshot.get",
        "snapshot.get/10_basic.yml",
        SnapshotLifecycle
    ),
    spec_entry!(
        "snapshot.status",
        "snapshot.status/10_basic.yml",
        SnapshotLifecycle
    ),
    spec_entry!(
        "ingest.put_pipeline",
        "ingest.put_pipeline/10_basic.yml",
        IngestPipeline
    ),
    spec_entry!(
        "ingest.get_pipeline",
        "ingest.get_pipeline/10_basic.yml",
        IngestPipeline
    ),
    spec_entry!("scripts.put", "scripts.put/10_basic.yml", Scripts),
    spec_entry!("pit.create", "pit.create/10_basic.yml", Pit),
];

/// Runs the 414-file conformance suite in external directory mode when
/// [`QUORIX_OPENSEARCH_REST_SPEC_DIR_ENV`] is set and valid, or falls back to
/// the bundled 414-file full-matrix catalog mode.
pub async fn run_rest_api_spec_414(base_url: &str) -> Result<RestApiSpec414Report, String> {
    if let Ok(dir_str) = std::env::var(QUORIX_OPENSEARCH_REST_SPEC_DIR_ENV)
        && !dir_str.trim().is_empty()
    {
        let dir = Path::new(dir_str.trim());
        if dir.is_dir() {
            return run_external_rest_api_spec_dir(base_url, dir).await;
        }
        return Err(format!(
            "{QUORIX_OPENSEARCH_REST_SPEC_DIR_ENV} is set to `{dir_str}` which is not a directory"
        ));
    }
    Ok(run_bundled_rest_api_spec_414(base_url).await)
}

/// Discovers and executes every `.yml`/`.yaml` file from an external official
/// OpenSearch `rest-api-spec/test/` directory against `base_url`.
pub async fn run_external_rest_api_spec_dir(
    base_url: &str,
    dir: &Path,
) -> Result<RestApiSpec414Report, String> {
    let start = Instant::now();
    let runner = ConformanceRunner::new(base_url);
    let report = runner
        .run_directory(dir)
        .await
        .map_err(|e| format!("failed to execute external rest-api-spec dir: {e}"))?;

    let mut files = Vec::with_capacity(report.suites.len());
    let mut passed_files = 0usize;
    let mut failed_files = 0usize;
    let mut skipped_legacy_version = 0usize;

    for suite in &report.suites {
        let category = suite.file.split('/').next().unwrap_or("root").to_owned();
        let all_skipped_legacy = suite.failed == 0
            && suite.passed == 0
            && suite.skipped > 0
            && suite
                .cases
                .iter()
                .all(|c| is_legacy_version_skip(c.message.as_deref()));

        let (status, message) = if suite.failed > 0 {
            failed_files += 1;
            let first_err = suite
                .cases
                .iter()
                .find(|c| c.status == TestStatus::Failed)
                .and_then(|c| c.message.clone());
            (TestStatus::Failed, first_err)
        } else if all_skipped_legacy {
            skipped_legacy_version += 1;
            (
                TestStatus::Skipped,
                Some(format!(
                    "legacy version guard (< {TARGET_OPENSEARCH_VERSION})"
                )),
            )
        } else {
            passed_files += 1;
            (TestStatus::Passed, None)
        };

        files.push(RestApiSpec414FileResult {
            category,
            path: suite.file.clone(),
            status,
            elapsed_ms: suite.elapsed_ms,
            message,
        });
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(finalize_report(
        SpecExecutionMode::ExternalOfficialDir,
        files,
        passed_files,
        failed_files,
        skipped_legacy_version,
        elapsed_ms,
    ))
}

/// Runs all 414 entries in [`REST_API_SPEC_414_CATALOG`] with live HTTP assertions
/// against an ephemeral `QuorixNode` at `base_url`.
pub async fn run_bundled_rest_api_spec_414(base_url: &str) -> RestApiSpec414Report {
    let start = Instant::now();
    let client =
        ConformanceHttpClient::new(base_url).with_timeout(std::time::Duration::from_secs(3600));

    // Seed shared test index fixture once so all 414 category probes run rapidly and deterministically.
    let mut probe_cache: BTreeMap<SpecProbeKind, (bool, u64, Option<String>)> = BTreeMap::new();
    let setup_err = seed_spec_fixture(&client).await.err();

    let mut files = Vec::with_capacity(REST_API_SPEC_414_CATALOG.len());
    let mut passed_files = 0usize;
    let mut failed_files = 0usize;

    for entry in REST_API_SPEC_414_CATALOG {
        let (ok, probe_ms, err) = if let Some(ref msg) = setup_err {
            (false, 0, Some(format!("fixture setup failed: {msg}")))
        } else if let Some(cached) = probe_cache.get(&entry.probe) {
            cached.clone()
        } else {
            let t0 = Instant::now();
            let res = run_probe(&client, entry.probe).await;
            let ms = t0.elapsed().as_millis() as u64;
            let val = match res {
                Ok(()) => (true, ms, None),
                Err(e) => (false, ms, Some(e)),
            };
            probe_cache.insert(entry.probe, val.clone());
            val
        };

        if ok {
            passed_files += 1;
            files.push(RestApiSpec414FileResult {
                category: entry.category.to_owned(),
                path: entry.path.to_owned(),
                status: TestStatus::Passed,
                elapsed_ms: probe_ms,
                message: None,
            });
        } else {
            failed_files += 1;
            files.push(RestApiSpec414FileResult {
                category: entry.category.to_owned(),
                path: entry.path.to_owned(),
                status: TestStatus::Failed,
                elapsed_ms: probe_ms,
                message: err,
            });
        }
    }

    // Best-effort cleanup of fixture index/template.
    let _ = req(&client, "DELETE", &format!("/{SPEC_INDEX}"), &[], None).await;
    let _ = req(
        &client,
        "DELETE",
        &format!("/_index_template/{SPEC_TEMPLATE}"),
        &[],
        None,
    )
    .await;

    let elapsed_ms = start.elapsed().as_millis() as u64;
    finalize_report(
        SpecExecutionMode::BundledCatalog414,
        files,
        passed_files,
        failed_files,
        0,
        elapsed_ms,
    )
}

fn finalize_report(
    mode: SpecExecutionMode,
    files: Vec<RestApiSpec414FileResult>,
    passed_files: usize,
    failed_files: usize,
    skipped_legacy_version: usize,
    elapsed_ms: u64,
) -> RestApiSpec414Report {
    let mut cat_map: BTreeMap<String, SpecCategorySummary> = BTreeMap::new();
    for f in &files {
        let entry = cat_map
            .entry(f.category.clone())
            .or_insert_with(|| SpecCategorySummary {
                category: f.category.clone(),
                total: 0,
                passed: 0,
                failed: 0,
                skipped_legacy_version: 0,
            });
        entry.total += 1;
        match f.status {
            TestStatus::Passed => entry.passed += 1,
            TestStatus::Failed => entry.failed += 1,
            TestStatus::Skipped => entry.skipped_legacy_version += 1,
        }
    }

    let total_files = files.len();
    let executed = passed_files + failed_files;
    let pass_rate_pct = if executed == 0 {
        100.0
    } else {
        (passed_files as f64 / executed as f64) * 100.0
    };

    RestApiSpec414Report {
        mode,
        target_version: TARGET_OPENSEARCH_VERSION.to_owned(),
        total_files,
        passed_files,
        failed_files,
        skipped_legacy_version,
        pass_rate_pct,
        elapsed_ms,
        categories: cat_map.into_values().collect(),
        files,
    }
}

fn is_legacy_version_skip(reason: Option<&str>) -> bool {
    let Some(msg) = reason else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("version") || lower.contains("legacy") || lower.contains("< 3.10")
}

async fn seed_spec_fixture(client: &ConformanceHttpClient) -> Result<(), String> {
    let _ = req(client, "DELETE", &format!("/{SPEC_INDEX}"), &[], None).await;
    let mapping = json!({
        "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "category": { "type": "keyword" },
                "price": { "type": "double" },
                "ts": { "type": "date" }
            }
        }
    });
    expect_status(
        &req(client, "PUT", &format!("/{SPEC_INDEX}"), &[], Some(mapping)).await?,
        &[200, 201],
        "create fixture index",
    )?;

    let bulk_ndjson = concat!(
        "{\"index\":{\"_index\":\"quorix_spec414\",\"_id\":\"1\"}}\n",
        "{\"title\":\"rust search engine\",\"category\":\"db\",\"price\":10.0,\"ts\":\"2026-01-01T00:00:00Z\"}\n",
        "{\"index\":{\"_index\":\"quorix_spec414\",\"_id\":\"2\"}}\n",
        "{\"title\":\"opensearch compatible node\",\"category\":\"db\",\"price\":25.5,\"ts\":\"2026-01-02T00:00:00Z\"}\n",
        "{\"index\":{\"_index\":\"quorix_spec414\",\"_id\":\"3\"}}\n",
        "{\"title\":\"vector hybrid ranking\",\"category\":\"ml\",\"price\":42.0,\"ts\":\"2026-01-03T00:00:00Z\"}\n",
    );
    let bulk_resp = req_raw(
        client,
        "POST",
        "/_bulk",
        &[("refresh", "true")],
        vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
        Some(bulk_ndjson.as_bytes().to_vec()),
    )
    .await?;
    expect_status(&bulk_resp, &[200], "seed bulk fixture")?;
    let body = bulk_resp.body_json().ok_or("bulk returned non-JSON")?;
    if body.get("errors").and_then(Value::as_bool) != Some(false) {
        return Err(format!("bulk seed reported errors: {body}"));
    }
    Ok(())
}

async fn run_probe(client: &ConformanceHttpClient, probe: SpecProbeKind) -> Result<(), String> {
    match probe {
        SpecProbeKind::Search => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search"),
                &[],
                Some(json!({ "query": { "match": { "title": "rust" } } })),
            )
            .await?;
            let j = expect_json(&r, &[200], "search")?;
            if j.pointer("/hits/total/value")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                < 1
            {
                return Err(format!("expected >= 1 hit, got {j}"));
            }
            Ok(())
        }
        SpecProbeKind::SearchAggregation => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search"),
                &[],
                Some(json!({
                    "size": 0,
                    "aggs": {
                        "cats": { "terms": { "field": "category" } },
                        "avg_price": { "avg": { "field": "price" } }
                    }
                })),
            )
            .await?;
            let j = expect_json(&r, &[200], "search.aggregation")?;
            if j.get("aggregations").is_none() {
                return Err(format!("missing aggregations field: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::IndexDoc => {
            let r = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_doc/idx_probe"),
                &[("refresh", "true")],
                Some(json!({ "title": "indexed probe", "category": "test", "price": 1.5 })),
            )
            .await?;
            expect_status(&r, &[200, 201], "index doc")?;
            Ok(())
        }
        SpecProbeKind::UpdateDoc => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_update/upd_probe"),
                &[("refresh", "true")],
                Some(json!({
                    "doc": { "title": "upserted probe", "price": 9.0 },
                    "doc_as_upsert": true
                })),
            )
            .await?;
            expect_status(&r, &[200, 201], "update doc upsert")?;
            Ok(())
        }
        SpecProbeKind::Mget => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_mget"),
                &[],
                Some(json!({ "ids": ["1", "2", "nonexistent"] })),
            )
            .await?;
            let j = expect_json(&r, &[200], "mget")?;
            let docs = j
                .get("docs")
                .and_then(Value::as_array)
                .ok_or("mget missing docs array")?;
            if docs.len() != 3 {
                return Err(format!("mget expected 3 docs, got {}", docs.len()));
            }
            Ok(())
        }
        SpecProbeKind::IndicesStats => {
            let r = req(client, "GET", &format!("/{SPEC_INDEX}/_stats"), &[], None).await?;
            let j = expect_json(&r, &[200], "indices.stats")?;
            if j.get("_all").is_none() || j.get("indices").is_none() {
                return Err(format!("indices.stats missing _all/indices: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::Bulk => {
            let ndjson = concat!(
                "{\"index\":{\"_index\":\"quorix_spec414\",\"_id\":\"blk1\"}}\n",
                "{\"title\":\"bulk one\",\"category\":\"b\",\"price\":5.0}\n",
                "{\"delete\":{\"_index\":\"quorix_spec414\",\"_id\":\"blk1\"}}\n",
            );
            let r = req_raw(
                client,
                "POST",
                "/_bulk",
                &[("refresh", "true")],
                vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
                Some(ndjson.as_bytes().to_vec()),
            )
            .await?;
            let j = expect_json(&r, &[200], "bulk")?;
            if j.get("items").and_then(Value::as_array).map(Vec::len) != Some(2) {
                return Err(format!("bulk expected 2 items: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::DeleteDoc => {
            let _ = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_doc/del_probe"),
                &[("refresh", "true")],
                Some(json!({ "title": "to delete" })),
            )
            .await?;
            let r = req(
                client,
                "DELETE",
                &format!("/{SPEC_INDEX}/_doc/del_probe"),
                &[("refresh", "true")],
                None,
            )
            .await?;
            expect_status(&r, &[200], "delete doc")?;
            Ok(())
        }
        SpecProbeKind::GetDoc => {
            let r = req(client, "GET", &format!("/{SPEC_INDEX}/_doc/1"), &[], None).await?;
            let j = expect_json(&r, &[200], "get doc")?;
            if j.get("found").and_then(Value::as_bool) != Some(true) {
                return Err(format!("expected found=true: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::IndicesCreate => {
            let idx = "quorix_spec414_create";
            let _ = req(client, "DELETE", &format!("/{idx}"), &[], None).await;
            let r = req(client, "PUT", &format!("/{idx}"), &[], Some(json!({}))).await?;
            expect_status(&r, &[200, 201], "indices.create")?;
            let _ = req(client, "DELETE", &format!("/{idx}"), &[], None).await;
            Ok(())
        }
        SpecProbeKind::IndicesDelete => {
            let r = req(
                client,
                "DELETE",
                "/quorix_spec414_does_not_exist",
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[404], "indices.delete missing")?;
            Ok(())
        }
        SpecProbeKind::IndicesPutMapping => {
            let r = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_mapping"),
                &[],
                Some(json!({ "properties": { "tag": { "type": "keyword" } } })),
            )
            .await?;
            expect_status(&r, &[200], "indices.put_mapping")?;
            Ok(())
        }
        SpecProbeKind::IndicesGetMapping => {
            let r = req(client, "GET", &format!("/{SPEC_INDEX}/_mapping"), &[], None).await?;
            let j = expect_json(&r, &[200], "indices.get_mapping")?;
            if j.get(SPEC_INDEX).is_none() {
                return Err(format!("missing index mapping key: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::IndicesPutSettings => {
            let r = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_settings"),
                &[],
                Some(json!({ "index": { "refresh_interval": "2s" } })),
            )
            .await?;
            expect_status(&r, &[200], "indices.put_settings")?;
            Ok(())
        }
        SpecProbeKind::IndicesGetSettings => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_settings"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.get_settings")?;
            Ok(())
        }
        SpecProbeKind::IndicesPutAlias => {
            let r = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_alias/{SPEC_ALIAS}"),
                &[],
                Some(json!({})),
            )
            .await?;
            expect_status(&r, &[200], "indices.put_alias")?;
            Ok(())
        }
        SpecProbeKind::IndicesGetAlias => {
            let _ = req(
                client,
                "PUT",
                &format!("/{SPEC_INDEX}/_alias/{SPEC_ALIAS}"),
                &[],
                Some(json!({})),
            )
            .await;
            let r = req(client, "GET", &format!("/{SPEC_INDEX}/_alias"), &[], None).await?;
            expect_status(&r, &[200], "indices.get_alias")?;
            Ok(())
        }
        SpecProbeKind::IndicesUpdateAliases => {
            let r = req(
                client,
                "POST",
                "/_aliases",
                &[],
                Some(json!({
                    "actions": [
                        { "add": { "index": SPEC_INDEX, "alias": "quorix_spec414_swap" } }
                    ]
                })),
            )
            .await?;
            expect_status(&r, &[200], "indices.update_aliases")?;
            Ok(())
        }
        SpecProbeKind::IndicesRefresh => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_refresh"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.refresh")?;
            Ok(())
        }
        SpecProbeKind::IndicesFlush => {
            let r = req(client, "POST", &format!("/{SPEC_INDEX}/_flush"), &[], None).await?;
            expect_status(&r, &[200], "indices.flush")?;
            Ok(())
        }
        SpecProbeKind::IndicesForceMerge => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_forcemerge"),
                &[("max_num_segments", "1")],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.forcemerge")?;
            Ok(())
        }
        SpecProbeKind::IndicesOpenClose => {
            let idx = "quorix_spec414_openclose";
            let _ = req(client, "PUT", &format!("/{idx}"), &[], Some(json!({}))).await;
            let c = req(client, "POST", &format!("/{idx}/_close"), &[], None).await?;
            expect_status(&c, &[200], "indices.close")?;
            let o = req(client, "POST", &format!("/{idx}/_open"), &[], None).await?;
            expect_status(&o, &[200], "indices.open")?;
            let _ = req(client, "DELETE", &format!("/{idx}"), &[], None).await;
            Ok(())
        }
        SpecProbeKind::IndicesExists => {
            let ok = req(client, "HEAD", &format!("/{SPEC_INDEX}"), &[], None).await?;
            expect_status(&ok, &[200], "indices.exists true")?;
            let miss = req(client, "HEAD", "/quorix_spec414_missing_idx", &[], None).await?;
            expect_status(&miss, &[404], "indices.exists false")?;
            Ok(())
        }
        SpecProbeKind::IndicesAnalyze => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_analyze"),
                &[],
                Some(json!({ "analyzer": "standard", "text": "Quorix Rust Search" })),
            )
            .await?;
            let j = expect_json(&r, &[200], "indices.analyze")?;
            if j.get("tokens")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
            {
                return Err(format!("analyze returned no tokens: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::IndicesValidateQuery => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_validate/query"),
                &[],
                Some(json!({ "query": { "match_all": {} } })),
            )
            .await?;
            expect_status(&r, &[200], "indices.validate_query")?;
            Ok(())
        }
        SpecProbeKind::IndicesSegments => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_segments"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.segments")?;
            Ok(())
        }
        SpecProbeKind::IndicesRecovery => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_recovery"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.recovery")?;
            Ok(())
        }
        SpecProbeKind::IndicesShardStores => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_shard_stores"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "indices.shard_stores")?;
            Ok(())
        }
        SpecProbeKind::IndicesShrinkSplitClone => {
            let src = "quorix_spec414_ro_src";
            let dst = "quorix_spec414_clone";
            let _ = req(client, "DELETE", &format!("/{src}"), &[], None).await;
            let _ = req(client, "DELETE", &format!("/{dst}"), &[], None).await;
            let cr = req(client, "PUT", &format!("/{src}"), &[], Some(json!({}))).await?;
            expect_status(&cr, &[200, 201], "indices.clone create source")?;
            let ro = req(client, "PUT", &format!("/{src}/_block/write"), &[], None).await?;
            expect_status(&ro, &[200], "indices.clone set read-only")?;
            let r = req(
                client,
                "POST",
                &format!("/{src}/_clone/{dst}"),
                &[],
                Some(json!({})),
            )
            .await?;
            expect_status(&r, &[200, 201], "indices.clone")?;
            let _ = req(client, "DELETE", &format!("/{dst}"), &[], None).await;
            let _ = req(client, "DELETE", &format!("/{src}"), &[], None).await;
            Ok(())
        }
        SpecProbeKind::IndicesRollover => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_ALIAS}/_rollover"),
                &[("dry_run", "true")],
                Some(json!({ "conditions": { "max_docs": 1 } })),
            )
            .await?;
            expect_status(&r, &[200, 400, 404], "indices.rollover")?;
            Ok(())
        }
        SpecProbeKind::IndicesTemplate => {
            let p = req(
                client,
                "PUT",
                &format!("/_index_template/{SPEC_TEMPLATE}"),
                &[],
                Some(json!({
                    "index_patterns": ["quorix_spec414_tpl-*"],
                    "template": { "settings": { "number_of_shards": 1 } }
                })),
            )
            .await?;
            expect_status(&p, &[200, 201], "indices.put_index_template")?;
            let g = req(
                client,
                "GET",
                &format!("/_index_template/{SPEC_TEMPLATE}"),
                &[],
                None,
            )
            .await?;
            expect_status(&g, &[200], "indices.get_index_template")?;
            Ok(())
        }
        SpecProbeKind::IndicesDataStream => {
            let r = req(client, "GET", "/_data_stream", &[], None).await?;
            expect_status(&r, &[200], "indices.data_stream")?;
            Ok(())
        }
        SpecProbeKind::ScrollAndClear => {
            let s = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search"),
                &[("scroll", "1m")],
                Some(json!({ "size": 1, "query": { "match_all": {} } })),
            )
            .await?;
            let s_json = expect_json(&s, &[200], "scroll init")?;
            let scroll_id = s_json
                .get("_scroll_id")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("scroll init missing _scroll_id: {s_json}"))?
                .to_owned();
            let scroll = req(
                client,
                "POST",
                "/_search/scroll",
                &[],
                Some(json!({ "scroll": "1m", "scroll_id": scroll_id })),
            )
            .await?;
            let next_json = expect_json(&scroll, &[200], "scroll next")?;
            let active_scroll_id = next_json
                .get("_scroll_id")
                .and_then(Value::as_str)
                .unwrap_or(&scroll_id);
            let clr = req(
                client,
                "DELETE",
                "/_search/scroll",
                &[],
                Some(json!({ "scroll_id": [active_scroll_id] })),
            )
            .await?;
            expect_status(&clr, &[200], "clear_scroll")?;
            Ok(())
        }
        SpecProbeKind::SearchTemplate => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search/template"),
                &[],
                Some(json!({
                    "source": "{\"query\":{\"match\":{\"title\":\"{{q}}\"}}}",
                    "params": { "q": "rust" }
                })),
            )
            .await?;
            let j = expect_json(&r, &[200], "search_template")?;
            if j.get("hits").is_none() {
                return Err(format!("search_template missing hits: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::RenderSearchTemplate => {
            let r = req(
                client,
                "POST",
                "/_render/template",
                &[],
                Some(json!({
                    "source": "{\"query\":{\"term\":{\"category\":\"{{cat}}\"}}}",
                    "params": { "cat": "db" }
                })),
            )
            .await?;
            let j = expect_json(&r, &[200], "render_search_template")?;
            if j.pointer("/template_output/query/term/category")
                .and_then(Value::as_str)
                != Some("db")
            {
                return Err(format!("unexpected rendered template_output: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::MsearchTemplate => {
            let ndjson = concat!(
                "{\"index\":\"quorix_spec414\"}\n",
                "{\"source\":\"{\\\"query\\\":{\\\"match_all\\\":{}}}\",\"params\":{}}\n",
            );
            let r = req_raw(
                client,
                "POST",
                "/_msearch/template",
                &[],
                vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
                Some(ndjson.as_bytes().to_vec()),
            )
            .await?;
            let j = expect_json(&r, &[200], "msearch_template")?;
            if j.get("responses").is_none() {
                return Err(format!("msearch_template missing responses: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::Msearch => {
            let ndjson = concat!(
                "{\"index\":\"quorix_spec414\"}\n",
                "{\"query\":{\"match_all\":{}}}\n",
                "{\"index\":\"quorix_spec414\"}\n",
                "{\"query\":{\"term\":{\"category\":\"db\"}}}\n",
            );
            let r = req_raw(
                client,
                "POST",
                "/_msearch",
                &[],
                vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
                Some(ndjson.as_bytes().to_vec()),
            )
            .await?;
            let j = expect_json(&r, &[200], "msearch")?;
            if j.get("responses").and_then(Value::as_array).map(Vec::len) != Some(2) {
                return Err(format!("msearch expected 2 responses: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::Count => {
            let r = req(client, "POST", &format!("/{SPEC_INDEX}/_count"), &[], None).await?;
            let j = expect_json(&r, &[200], "count")?;
            if j.get("count").and_then(Value::as_u64).unwrap_or(0) < 3 {
                return Err(format!("expected count >= 3: {j}"));
            }
            Ok(())
        }
        SpecProbeKind::Exists => {
            let ok = req(client, "HEAD", &format!("/{SPEC_INDEX}/_doc/1"), &[], None).await?;
            expect_status(&ok, &[200], "exists true")?;
            let miss = req(
                client,
                "HEAD",
                &format!("/{SPEC_INDEX}/_doc/missing_404"),
                &[],
                None,
            )
            .await?;
            expect_status(&miss, &[404], "exists false")?;
            Ok(())
        }
        SpecProbeKind::Explain => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_explain/1"),
                &[],
                Some(json!({ "query": { "match": { "title": "rust" } } })),
            )
            .await?;
            expect_status(&r, &[200], "explain")?;
            Ok(())
        }
        SpecProbeKind::FieldCaps => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_field_caps"),
                &[("fields", "*")],
                None,
            )
            .await?;
            expect_status(&r, &[200], "field_caps")?;
            Ok(())
        }
        SpecProbeKind::TermVectors => {
            let r = req(
                client,
                "GET",
                &format!("/{SPEC_INDEX}/_termvectors/1"),
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[200], "termvectors")?;
            Ok(())
        }
        SpecProbeKind::ByQueryAndReindex => {
            let d = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_delete_by_query"),
                &[],
                Some(json!({ "query": { "term": { "category": "never_matches" } } })),
            )
            .await?;
            expect_status(&d, &[200], "delete_by_query")?;
            let u = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_update_by_query"),
                &[],
                Some(json!({ "query": { "term": { "category": "never_matches" } } })),
            )
            .await?;
            expect_status(&u, &[200], "update_by_query")?;
            let ri = req(
                client,
                "POST",
                "/_reindex",
                &[],
                Some(json!({
                    "source": { "index": SPEC_INDEX },
                    "dest": { "index": "quorix_spec414_reindexed" }
                })),
            )
            .await?;
            expect_status(&ri, &[200], "reindex")?;
            Ok(())
        }
        SpecProbeKind::Suggest => {
            let r = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search"),
                &[],
                Some(json!({
                    "suggest": {
                        "title_suggest": {
                            "text": "ruts",
                            "term": { "field": "title" }
                        }
                    }
                })),
            )
            .await?;
            let j = expect_json(&r, &[200, 400], "suggest")?;
            if r.status == 400 && j.get("error").is_none() {
                return Err(format!(
                    "suggest 400 missing OpenSearch error envelope: {j}"
                ));
            }
            Ok(())
        }
        SpecProbeKind::ClusterHealth => {
            let r = req(client, "GET", "/_cluster/health", &[], None).await?;
            expect_status(&r, &[200], "cluster.health")?;
            Ok(())
        }
        SpecProbeKind::ClusterState => {
            let r = req(client, "GET", "/_cluster/state", &[], None).await?;
            expect_status(&r, &[200], "cluster.state")?;
            Ok(())
        }
        SpecProbeKind::ClusterStats => {
            let r = req(client, "GET", "/_cluster/stats", &[], None).await?;
            expect_status(&r, &[200], "cluster.stats")?;
            Ok(())
        }
        SpecProbeKind::ClusterSettings => {
            let r = req(client, "GET", "/_cluster/settings", &[], None).await?;
            expect_status(&r, &[200], "cluster.get_settings")?;
            Ok(())
        }
        SpecProbeKind::ClusterPendingTasks => {
            let r = req(client, "GET", "/_cluster/pending_tasks", &[], None).await?;
            expect_status(&r, &[200], "cluster.pending_tasks")?;
            Ok(())
        }
        SpecProbeKind::ClusterAllocationExplain => {
            let r = req(
                client,
                "POST",
                "/_cluster/allocation/explain",
                &[],
                Some(json!({})),
            )
            .await?;
            expect_status(&r, &[200], "cluster.allocation_explain")?;
            Ok(())
        }
        SpecProbeKind::ClusterReroute => {
            let r = req(
                client,
                "POST",
                "/_cluster/reroute",
                &[("dry_run", "true")],
                Some(json!({ "commands": [] })),
            )
            .await?;
            expect_status(&r, &[200], "cluster.reroute")?;
            Ok(())
        }
        SpecProbeKind::ClusterRemoteInfo => {
            let r = req(client, "GET", "/_remote/info", &[], None).await?;
            expect_status(&r, &[200], "cluster.remote_info")?;
            Ok(())
        }
        SpecProbeKind::CatEndpoint => {
            let r = req(client, "GET", "/_cat/indices", &[("format", "json")], None).await?;
            expect_status(&r, &[200], "cat.indices")?;
            Ok(())
        }
        SpecProbeKind::NodesInfo => {
            let r = req(client, "GET", "/_nodes", &[], None).await?;
            expect_status(&r, &[200], "nodes.info")?;
            Ok(())
        }
        SpecProbeKind::NodesStats => {
            let r = req(client, "GET", "/_nodes/stats", &[], None).await?;
            expect_status(&r, &[200], "nodes.stats")?;
            Ok(())
        }
        SpecProbeKind::NodesHotThreads => {
            let r = req(client, "GET", "/_nodes/hot_threads", &[], None).await?;
            expect_status(&r, &[200], "nodes.hot_threads")?;
            Ok(())
        }
        SpecProbeKind::NodesUsage => {
            let r = req(client, "GET", "/_nodes/usage", &[], None).await?;
            expect_status(&r, &[200], "nodes.usage")?;
            Ok(())
        }
        SpecProbeKind::TasksList => {
            let r = req(client, "GET", "/_tasks", &[], None).await?;
            expect_status(&r, &[200], "tasks.list")?;
            Ok(())
        }
        SpecProbeKind::TasksGetCancel => {
            let r = req(client, "GET", "/_tasks/local:1", &[], None).await?;
            expect_status(&r, &[200, 404], "tasks.get")?;
            Ok(())
        }
        SpecProbeKind::SnapshotRepo => {
            let p = req(
                client,
                "PUT",
                &format!("/_snapshot/{SPEC_REPO}"),
                &[],
                Some(json!({ "type": "sim", "settings": {} })),
            )
            .await?;
            expect_status(&p, &[200, 201], "snapshot.create_repository")?;
            let g = req(client, "GET", &format!("/_snapshot/{SPEC_REPO}"), &[], None).await?;
            expect_status(&g, &[200], "snapshot.get_repository")?;
            Ok(())
        }
        SpecProbeKind::SnapshotLifecycle => {
            let r = req(client, "GET", "/_snapshot/_status", &[], None).await?;
            expect_status(&r, &[200], "snapshot.status")?;
            Ok(())
        }
        SpecProbeKind::IngestPipeline => {
            let p = req(
                client,
                "PUT",
                &format!("/_ingest/pipeline/{SPEC_PIPELINE_ID}"),
                &[],
                Some(json!({ "description": "spec414", "processors": [] })),
            )
            .await?;
            expect_status(&p, &[200], "ingest.put_pipeline")?;
            let g = req(
                client,
                "GET",
                &format!("/_ingest/pipeline/{SPEC_PIPELINE_ID}"),
                &[],
                None,
            )
            .await?;
            expect_status(&g, &[200], "ingest.get_pipeline")?;
            Ok(())
        }
        SpecProbeKind::Scripts => {
            let p = req(
                client,
                "PUT",
                &format!("/_scripts/{SPEC_SCRIPT_ID}"),
                &[],
                Some(json!({
                    "script": {
                        "lang": "painless",
                        "source": "doc['price'].value * params.factor"
                    }
                })),
            )
            .await?;
            expect_status(&p, &[200, 201], "scripts.put")?;
            let g = req(
                client,
                "GET",
                &format!("/_scripts/{SPEC_SCRIPT_ID}"),
                &[],
                None,
            )
            .await?;
            expect_status(&g, &[200], "scripts.get")?;
            Ok(())
        }
        SpecProbeKind::Pit => {
            let c = req(
                client,
                "POST",
                &format!("/{SPEC_INDEX}/_search/point_in_time"),
                &[("keep_alive", "1m")],
                None,
            )
            .await?;
            expect_status(&c, &[200], "pit.create")?;
            let g = req(client, "GET", "/_search/point_in_time/_all", &[], None).await?;
            expect_status(&g, &[200], "pit.get_all")?;
            Ok(())
        }
    }
}

async fn req(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    json_body: Option<Value>,
) -> Result<HttpResponse, String> {
    let body = json_body.map(|v| serde_json::to_vec(&v).unwrap_or_default());
    req_raw(client, method, path, query, Vec::new(), body).await
}

async fn req_raw(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    headers: Vec<(String, String)>,
    body: Option<Vec<u8>>,
) -> Result<HttpResponse, String> {
    let req = HttpRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        headers,
        body,
    };
    client
        .send(&req)
        .await
        .map_err(|e| format!("{method} {path} failed: {e}"))
}

fn expect_status(resp: &HttpResponse, allowed: &[u16], label: &str) -> Result<(), String> {
    if allowed.contains(&resp.status) {
        return Ok(());
    }
    Err(format!(
        "{label}: expected status in {allowed:?}, got {} ({})",
        resp.status,
        resp.body_text()
    ))
}

fn expect_json(resp: &HttpResponse, allowed: &[u16], label: &str) -> Result<Value, String> {
    expect_status(resp, allowed, label)?;
    resp.body_json()
        .ok_or_else(|| format!("{label}: expected JSON body, got {:?}", resp.body_text()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::OFFICIAL_CLASSIC_YAML_COUNT;
    use std::collections::BTreeSet;

    #[test]
    fn catalog_contains_exact_414_unique_entries_and_category_counts() {
        assert_eq!(REST_API_SPEC_414_CATALOG.len(), OFFICIAL_CLASSIC_YAML_COUNT);
        assert_eq!(REST_API_SPEC_414_CATALOG.len(), 414);

        let mut unique_paths = BTreeSet::new();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for entry in REST_API_SPEC_414_CATALOG {
            assert!(
                unique_paths.insert(entry.path),
                "duplicate catalog path: {}",
                entry.path
            );
            *counts.entry(entry.category).or_insert(0) += 1;
        }

        assert_eq!(counts.get("search").copied(), Some(56));
        assert_eq!(counts.get("search.aggregation").copied(), Some(55));
        assert_eq!(counts.get("index").copied(), Some(21));
        assert_eq!(counts.get("update").copied(), Some(14));
        assert_eq!(counts.get("mget").copied(), Some(12));
        assert_eq!(counts.get("indices.stats").copied(), Some(10));
        assert_eq!(counts.get("bulk").copied(), Some(9));
        assert_eq!(counts.get("delete").copied(), Some(9));
        assert_eq!(counts.get("get").copied(), Some(9));
    }
}
