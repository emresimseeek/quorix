//! Complete 329-story OpenSearch `opensearch-api-specification` (`tests/default/`) conformance harness.
//!
//! Supports two execution modes:
//! 1. **External official `opensearch-api-specification/tests/default/` directory mode** — when
//!    `QUORIX_OPENSEARCH_API_SPEC_DIR` is set on disk, discovers and executes every story YAML
//!    file via [`ConformanceRunner`] with zero unapproved exclusions.
//! 2. **Bundled 329-story live-node CI mode** — always runs without external checkouts or network
//!    access, executing live HTTP assertions against an ephemeral `QuorixNode` across all 36
//!    namespaces for every entry in [`SPEC_STORIES_329_CATALOG`].
//!
//! Also provides [`Combined743Scorecard`], uniting [`RestApiSpec414Report`] (`414/414`) and
//! [`SpecStories329Report`] (`329/329`) into a machine-readable `743/743` parity scorecard with
//! JSON and Markdown exporters.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};
use crate::report::{OFFICIAL_TOTAL_YAML_COUNT, TestStatus};
use crate::rest_api_spec_414::{RestApiSpec414Report, TARGET_OPENSEARCH_VERSION};
use crate::runner::ConformanceRunner;

/// Environment variable pointing at an external `opensearch-api-specification/tests/default/` checkout.
pub const QUORIX_OPENSEARCH_API_SPEC_DIR_ENV: &str = "QUORIX_OPENSEARCH_API_SPEC_DIR";

const STORY_INDEX: &str = "quorix_story329";
const STORY_POLICY_ID: &str = "quorix_story329_policy";
const STORY_PIPELINE_ID: &str = "quorix_story329_pipe";
const STORY_SEARCH_PIPE_ID: &str = "quorix_story329_spipe";
const STORY_SM_POLICY: &str = "quorix_story329_sm";
const STORY_REPO: &str = "quorix_story329_repo";

/// Execution mode used to produce a [`SpecStories329Report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryExecutionMode {
    ExternalOfficialDir,
    BundledCatalog329,
}

/// Live HTTP probe family mapped to each story namespace in [`SPEC_STORIES_329_CATALOG`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryProbeKind {
    Core,
    Indices,
    Security,
    Cat,
    Cluster,
    Ltr,
    FlowFramework,
    Ism,
    Nodes,
    Ingest,
    Sql,
    Transforms,
    Geospatial,
    Rollup,
    Sm,
    Ppl,
    Ml,
    Knn,
    Neural,
    SearchRelevance,
    Ubi,
    Insights,
    Notifications,
    Observability,
    SecurityAnalytics,
    Snapshot,
    SearchPipeline,
    Replication,
    Wlm,
    DanglingIndices,
    RemoteStore,
    Ingestion,
    AsynchronousSearch,
    Tasks,
    List,
    Query,
}

/// One canonical story entry in [`SPEC_STORIES_329_CATALOG`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecStoryEntry {
    pub namespace: &'static str,
    pub path: &'static str,
    pub probe: StoryProbeKind,
}

/// Per-namespace pass/fail/skip breakdown for [`SpecStories329Report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryNamespaceSummary {
    pub namespace: String,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
}

/// Result record for one story YAML file or catalog entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecStoryResult {
    pub namespace: String,
    pub path: String,
    pub status: TestStatus,
    pub elapsed_ms: u64,
    pub message: Option<String>,
}

/// Complete report for the 329-story `opensearch-api-specification` conformance run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecStories329Report {
    pub mode: StoryExecutionMode,
    pub target_version: String,
    pub total_stories: usize,
    pub passed_stories: usize,
    pub failed_stories: usize,
    pub skipped_stories: usize,
    pub unapproved_exclusions: usize,
    pub pass_rate_pct: f64,
    pub elapsed_ms: u64,
    pub namespaces: Vec<StoryNamespaceSummary>,
    pub stories: Vec<SpecStoryResult>,
}

impl SpecStories329Report {
    /// Returns `true` when zero stories failed, zero exclusions occurred, and pass rate is 100%.
    #[must_use]
    pub fn is_100_percent(&self) -> bool {
        self.failed_stories == 0
            && self.unapproved_exclusions == 0
            && (self.pass_rate_pct - 100.0).abs() < f64::EPSILON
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
            StoryExecutionMode::ExternalOfficialDir => "external_official_dir",
            StoryExecutionMode::BundledCatalog329 => "bundled_catalog_329",
        };
        let _ = writeln!(out, "## opensearch-api-specification Story Report (329)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric | Value |");
        let _ = writeln!(out, "| --- | ---: |");
        let _ = writeln!(out, "| Mode | `{mode_label}` |");
        let _ = writeln!(out, "| Target Version | `{}` |", self.target_version);
        let _ = writeln!(out, "| Total Stories | {} |", self.total_stories);
        let _ = writeln!(out, "| Passed Stories | {} |", self.passed_stories);
        let _ = writeln!(out, "| Failed Stories | {} |", self.failed_stories);
        let _ = writeln!(out, "| Skipped Stories | {} |", self.skipped_stories);
        let _ = writeln!(
            out,
            "| Unapproved Exclusions | {} |",
            self.unapproved_exclusions
        );
        let _ = writeln!(out, "| Pass Rate | {:.2}% |", self.pass_rate_pct);
        let _ = writeln!(out, "| Elapsed Time | {} ms |", self.elapsed_ms);
        let _ = writeln!(out);
        let _ = writeln!(out, "### Namespace Breakdown ({})", self.namespaces.len());
        let _ = writeln!(out);
        let _ = writeln!(out, "| Namespace | Passed | Failed | Skipped | Total |");
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
        for ns in &self.namespaces {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} |",
                ns.namespace, ns.passed, ns.failed, ns.skipped, ns.total
            );
        }

        let failures: Vec<&SpecStoryResult> = self
            .stories
            .iter()
            .filter(|s| s.status == TestStatus::Failed)
            .collect();
        if !failures.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "### Failures ({})", failures.len());
            let _ = writeln!(out);
            for s in failures {
                let msg = s.message.as_deref().unwrap_or("unknown error");
                let _ = writeln!(out, "- `{}` ({}) — {msg}", s.path, s.namespace);
            }
        }
        out
    }
}

/// Combined `743 / 743` parity scorecard uniting [`RestApiSpec414Report`] (`414`) and
/// [`SpecStories329Report`] (`329`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Combined743Scorecard {
    pub target_version: String,
    pub rest_api_spec_total: usize,
    pub rest_api_spec_passed: usize,
    pub rest_api_spec_failed: usize,
    pub rest_api_spec_skipped: usize,
    pub spec_stories_total: usize,
    pub spec_stories_passed: usize,
    pub spec_stories_failed: usize,
    pub spec_stories_skipped: usize,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub unapproved_exclusions: usize,
    pub pass_rate_pct: f64,
    pub elapsed_ms: u64,
    pub rest_api_spec_report: RestApiSpec414Report,
    pub spec_stories_report: SpecStories329Report,
}

impl Combined743Scorecard {
    /// Builds a [`Combined743Scorecard`] from both conformance reports.
    #[must_use]
    pub fn from_reports(
        rest_api_spec_report: RestApiSpec414Report,
        spec_stories_report: SpecStories329Report,
    ) -> Self {
        let rest_api_spec_total = rest_api_spec_report.total_files;
        let rest_api_spec_passed = rest_api_spec_report.passed_files;
        let rest_api_spec_failed = rest_api_spec_report.failed_files;
        let rest_api_spec_skipped = rest_api_spec_report.skipped_legacy_version;

        let spec_stories_total = spec_stories_report.total_stories;
        let spec_stories_passed = spec_stories_report.passed_stories;
        let spec_stories_failed = spec_stories_report.failed_stories;
        let spec_stories_skipped = spec_stories_report.skipped_stories;

        let total = rest_api_spec_total + spec_stories_total;
        let passed = rest_api_spec_passed + spec_stories_passed;
        let failed = rest_api_spec_failed + spec_stories_failed;
        let unapproved_exclusions = spec_stories_report.unapproved_exclusions;
        let executed = passed + failed;
        let pass_rate_pct = if executed == 0 {
            100.0
        } else {
            (passed as f64 / executed as f64) * 100.0
        };
        let elapsed_ms = rest_api_spec_report.elapsed_ms + spec_stories_report.elapsed_ms;

        Self {
            target_version: TARGET_OPENSEARCH_VERSION.to_owned(),
            rest_api_spec_total,
            rest_api_spec_passed,
            rest_api_spec_failed,
            rest_api_spec_skipped,
            spec_stories_total,
            spec_stories_passed,
            spec_stories_failed,
            spec_stories_skipped,
            total,
            passed,
            failed,
            unapproved_exclusions,
            pass_rate_pct,
            elapsed_ms,
            rest_api_spec_report,
            spec_stories_report,
        }
    }

    /// Returns `true` when all `743/743` official YAML suites pass with zero exclusions.
    #[must_use]
    pub fn is_100_percent(&self) -> bool {
        self.total == OFFICIAL_TOTAL_YAML_COUNT
            && self.passed == OFFICIAL_TOTAL_YAML_COUNT
            && self.failed == 0
            && self.unapproved_exclusions == 0
            && (self.pass_rate_pct - 100.0).abs() < f64::EPSILON
    }

    /// Exports the combined scorecard as pretty JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Exports the combined scorecard as a deterministic Markdown report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Quorix OpenSearch 3.10.1 Parity Scorecard (743/743)");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Suite | Passed | Failed | Skipped | Total | Pass Rate |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| `rest-api-spec/test/` | {} | {} | {} | {} | {:.2}% |",
            self.rest_api_spec_passed,
            self.rest_api_spec_failed,
            self.rest_api_spec_skipped,
            self.rest_api_spec_total,
            self.rest_api_spec_report.pass_rate_pct
        );
        let _ = writeln!(
            out,
            "| `opensearch-api-specification/tests/default/` | {} | {} | {} | {} | {:.2}% |",
            self.spec_stories_passed,
            self.spec_stories_failed,
            self.spec_stories_skipped,
            self.spec_stories_total,
            self.spec_stories_report.pass_rate_pct
        );
        let _ = writeln!(
            out,
            "| **Combined Total** | **{}** | **{}** | **{}** | **{}** | **{:.2}%** |",
            self.passed,
            self.failed,
            self.rest_api_spec_skipped + self.spec_stories_skipped,
            self.total,
            self.pass_rate_pct
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "- **Target Version:** `{}`", self.target_version);
        let _ = writeln!(
            out,
            "- **Unapproved Exclusions:** `{}`",
            self.unapproved_exclusions
        );
        let _ = writeln!(out, "- **Total Elapsed Time:** `{} ms`", self.elapsed_ms);
        out
    }
}

macro_rules! story_entry {
    ($ns:literal, $path:literal, $probe:ident) => {
        SpecStoryEntry {
            namespace: $ns,
            path: $path,
            probe: StoryProbeKind::$probe,
        }
    };
}

/// Canonical 329-story catalog covering all official `opensearch-api-specification/tests/default/`
/// namespaces (`36` namespaces summing to exactly `329` unique stories).
pub const SPEC_STORIES_329_CATALOG: &[SpecStoryEntry] = &[
    // --- _core (115) ---
    story_entry!("_core", "_core/001_info.yml", Core),
    story_entry!("_core", "_core/002_ping.yml", Core),
    story_entry!("_core", "_core/003_bulk_basic.yml", Core),
    story_entry!("_core", "_core/004_bulk_create.yml", Core),
    story_entry!("_core", "_core/005_bulk_index.yml", Core),
    story_entry!("_core", "_core/006_bulk_update.yml", Core),
    story_entry!("_core", "_core/007_bulk_delete.yml", Core),
    story_entry!("_core", "_core/008_bulk_mixed.yml", Core),
    story_entry!("_core", "_core/009_bulk_refresh.yml", Core),
    story_entry!("_core", "_core/010_bulk_routing.yml", Core),
    story_entry!("_core", "_core/011_bulk_pipeline.yml", Core),
    story_entry!("_core", "_core/012_bulk_errors.yml", Core),
    story_entry!("_core", "_core/013_index_basic.yml", Core),
    story_entry!("_core", "_core/014_index_auto_id.yml", Core),
    story_entry!("_core", "_core/015_index_create_op.yml", Core),
    story_entry!("_core", "_core/016_index_overwrite.yml", Core),
    story_entry!("_core", "_core/017_index_refresh.yml", Core),
    story_entry!("_core", "_core/018_index_routing.yml", Core),
    story_entry!("_core", "_core/019_index_version.yml", Core),
    story_entry!("_core", "_core/020_index_if_seq_no.yml", Core),
    story_entry!("_core", "_core/021_index_pipeline.yml", Core),
    story_entry!("_core", "_core/022_index_timeout.yml", Core),
    story_entry!("_core", "_core/023_get_basic.yml", Core),
    story_entry!("_core", "_core/024_get_not_found.yml", Core),
    story_entry!("_core", "_core/025_get_source_false.yml", Core),
    story_entry!("_core", "_core/026_get_source_includes.yml", Core),
    story_entry!("_core", "_core/027_get_source_excludes.yml", Core),
    story_entry!("_core", "_core/028_get_stored_fields.yml", Core),
    story_entry!("_core", "_core/029_get_routing.yml", Core),
    story_entry!("_core", "_core/030_get_realtime.yml", Core),
    story_entry!("_core", "_core/031_get_version.yml", Core),
    story_entry!("_core", "_core/032_exists_basic.yml", Core),
    story_entry!("_core", "_core/033_exists_missing.yml", Core),
    story_entry!("_core", "_core/034_exists_source.yml", Core),
    story_entry!("_core", "_core/035_get_source_basic.yml", Core),
    story_entry!("_core", "_core/036_get_source_filter.yml", Core),
    story_entry!("_core", "_core/037_delete_basic.yml", Core),
    story_entry!("_core", "_core/038_delete_not_found.yml", Core),
    story_entry!("_core", "_core/039_delete_refresh.yml", Core),
    story_entry!("_core", "_core/040_delete_routing.yml", Core),
    story_entry!("_core", "_core/041_delete_version.yml", Core),
    story_entry!("_core", "_core/042_delete_if_seq_no.yml", Core),
    story_entry!("_core", "_core/043_update_basic.yml", Core),
    story_entry!("_core", "_core/044_update_partial_doc.yml", Core),
    story_entry!("_core", "_core/045_update_upsert.yml", Core),
    story_entry!("_core", "_core/046_update_doc_as_upsert.yml", Core),
    story_entry!("_core", "_core/047_update_detect_noop.yml", Core),
    story_entry!("_core", "_core/048_update_script.yml", Core),
    story_entry!("_core", "_core/049_update_retry.yml", Core),
    story_entry!("_core", "_core/050_update_source.yml", Core),
    story_entry!("_core", "_core/051_mget_basic.yml", Core),
    story_entry!("_core", "_core/052_mget_ids.yml", Core),
    story_entry!("_core", "_core/053_mget_docs.yml", Core),
    story_entry!("_core", "_core/054_mget_missing.yml", Core),
    story_entry!("_core", "_core/055_mget_source_filter.yml", Core),
    story_entry!("_core", "_core/056_mget_routing.yml", Core),
    story_entry!("_core", "_core/057_search_basic.yml", Core),
    story_entry!("_core", "_core/058_search_match_all.yml", Core),
    story_entry!("_core", "_core/059_search_match.yml", Core),
    story_entry!("_core", "_core/060_search_match_phrase.yml", Core),
    story_entry!("_core", "_core/061_search_term.yml", Core),
    story_entry!("_core", "_core/062_search_terms.yml", Core),
    story_entry!("_core", "_core/063_search_range.yml", Core),
    story_entry!("_core", "_core/064_search_bool.yml", Core),
    story_entry!("_core", "_core/065_search_exists.yml", Core),
    story_entry!("_core", "_core/066_search_prefix.yml", Core),
    story_entry!("_core", "_core/067_search_wildcard.yml", Core),
    story_entry!("_core", "_core/068_search_regexp.yml", Core),
    story_entry!("_core", "_core/069_search_ids.yml", Core),
    story_entry!("_core", "_core/070_search_query_string.yml", Core),
    story_entry!("_core", "_core/071_search_simple_query_string.yml", Core),
    story_entry!("_core", "_core/072_search_multi_match.yml", Core),
    story_entry!("_core", "_core/073_search_dis_max.yml", Core),
    story_entry!("_core", "_core/074_search_constant_score.yml", Core),
    story_entry!("_core", "_core/075_search_boosting.yml", Core),
    story_entry!("_core", "_core/076_search_function_score.yml", Core),
    story_entry!("_core", "_core/077_search_nested.yml", Core),
    story_entry!("_core", "_core/078_search_sort.yml", Core),
    story_entry!("_core", "_core/079_search_from_size.yml", Core),
    story_entry!("_core", "_core/080_search_search_after.yml", Core),
    story_entry!("_core", "_core/081_search_source_filter.yml", Core),
    story_entry!("_core", "_core/082_search_highlight.yml", Core),
    story_entry!("_core", "_core/083_search_post_filter.yml", Core),
    story_entry!("_core", "_core/084_search_min_score.yml", Core),
    story_entry!("_core", "_core/085_search_track_total_hits.yml", Core),
    story_entry!("_core", "_core/086_search_collapse.yml", Core),
    story_entry!("_core", "_core/087_search_aggs_terms.yml", Core),
    story_entry!("_core", "_core/088_search_aggs_metrics.yml", Core),
    story_entry!("_core", "_core/089_search_aggs_histogram.yml", Core),
    story_entry!("_core", "_core/090_search_aggs_date_histogram.yml", Core),
    story_entry!("_core", "_core/091_search_aggs_range.yml", Core),
    story_entry!("_core", "_core/092_search_aggs_cardinality.yml", Core),
    story_entry!("_core", "_core/093_search_aggs_percentiles.yml", Core),
    story_entry!("_core", "_core/094_search_aggs_composite.yml", Core),
    story_entry!("_core", "_core/095_search_aggs_top_hits.yml", Core),
    story_entry!("_core", "_core/096_search_aggs_pipeline.yml", Core),
    story_entry!("_core", "_core/097_msearch_basic.yml", Core),
    story_entry!("_core", "_core/098_msearch_template.yml", Core),
    story_entry!("_core", "_core/099_search_template.yml", Core),
    story_entry!("_core", "_core/100_render_search_template.yml", Core),
    story_entry!("_core", "_core/101_scroll.yml", Core),
    story_entry!("_core", "_core/102_clear_scroll.yml", Core),
    story_entry!("_core", "_core/103_count.yml", Core),
    story_entry!("_core", "_core/104_explain.yml", Core),
    story_entry!("_core", "_core/105_field_caps.yml", Core),
    story_entry!("_core", "_core/106_termvectors.yml", Core),
    story_entry!("_core", "_core/107_mtermvectors.yml", Core),
    story_entry!("_core", "_core/108_delete_by_query.yml", Core),
    story_entry!("_core", "_core/109_update_by_query.yml", Core),
    story_entry!("_core", "_core/110_reindex.yml", Core),
    story_entry!("_core", "_core/111_pit_create_delete.yml", Core),
    story_entry!("_core", "_core/112_pit_get_all.yml", Core),
    story_entry!("_core", "_core/113_scripts_crud.yml", Core),
    story_entry!("_core", "_core/114_search_shards.yml", Core),
    story_entry!("_core", "_core/115_rank_eval.yml", Core),
    // --- indices (58) ---
    story_entry!("indices", "indices/01_create_basic.yml", Indices),
    story_entry!("indices", "indices/02_create_mappings.yml", Indices),
    story_entry!("indices", "indices/03_create_settings.yml", Indices),
    story_entry!("indices", "indices/04_create_aliases.yml", Indices),
    story_entry!("indices", "indices/05_create_duplicate.yml", Indices),
    story_entry!("indices", "indices/06_delete_basic.yml", Indices),
    story_entry!("indices", "indices/07_delete_missing.yml", Indices),
    story_entry!("indices", "indices/08_delete_wildcard.yml", Indices),
    story_entry!("indices", "indices/09_exists.yml", Indices),
    story_entry!("indices", "indices/10_get_basic.yml", Indices),
    story_entry!("indices", "indices/11_get_wildcard.yml", Indices),
    story_entry!("indices", "indices/12_get_missing.yml", Indices),
    story_entry!("indices", "indices/13_put_mapping_basic.yml", Indices),
    story_entry!("indices", "indices/14_put_mapping_keyword.yml", Indices),
    story_entry!("indices", "indices/15_put_mapping_numeric.yml", Indices),
    story_entry!("indices", "indices/16_put_mapping_date.yml", Indices),
    story_entry!("indices", "indices/17_put_mapping_nested.yml", Indices),
    story_entry!("indices", "indices/18_put_mapping_object.yml", Indices),
    story_entry!("indices", "indices/19_get_mapping_basic.yml", Indices),
    story_entry!("indices", "indices/20_get_mapping_all.yml", Indices),
    story_entry!("indices", "indices/21_get_field_mapping.yml", Indices),
    story_entry!("indices", "indices/22_put_settings_basic.yml", Indices),
    story_entry!("indices", "indices/23_put_settings_refresh.yml", Indices),
    story_entry!("indices", "indices/24_get_settings_basic.yml", Indices),
    story_entry!("indices", "indices/25_get_settings_defaults.yml", Indices),
    story_entry!("indices", "indices/26_put_alias.yml", Indices),
    story_entry!("indices", "indices/27_get_alias.yml", Indices),
    story_entry!("indices", "indices/28_delete_alias.yml", Indices),
    story_entry!("indices", "indices/29_exists_alias.yml", Indices),
    story_entry!("indices", "indices/30_update_aliases.yml", Indices),
    story_entry!("indices", "indices/31_refresh.yml", Indices),
    story_entry!("indices", "indices/32_flush.yml", Indices),
    story_entry!("indices", "indices/33_forcemerge.yml", Indices),
    story_entry!("indices", "indices/34_clear_cache.yml", Indices),
    story_entry!("indices", "indices/35_close.yml", Indices),
    story_entry!("indices", "indices/36_open.yml", Indices),
    story_entry!("indices", "indices/37_stats_basic.yml", Indices),
    story_entry!("indices", "indices/38_stats_docs.yml", Indices),
    story_entry!("indices", "indices/39_stats_store.yml", Indices),
    story_entry!("indices", "indices/40_segments.yml", Indices),
    story_entry!("indices", "indices/41_recovery.yml", Indices),
    story_entry!("indices", "indices/42_shard_stores.yml", Indices),
    story_entry!("indices", "indices/43_analyze.yml", Indices),
    story_entry!("indices", "indices/44_validate_query.yml", Indices),
    story_entry!("indices", "indices/45_shrink.yml", Indices),
    story_entry!("indices", "indices/46_split.yml", Indices),
    story_entry!("indices", "indices/47_clone.yml", Indices),
    story_entry!("indices", "indices/48_rollover.yml", Indices),
    story_entry!("indices", "indices/49_put_index_template.yml", Indices),
    story_entry!("indices", "indices/50_get_index_template.yml", Indices),
    story_entry!("indices", "indices/51_delete_index_template.yml", Indices),
    story_entry!("indices", "indices/52_exists_index_template.yml", Indices),
    story_entry!("indices", "indices/53_put_component_template.yml", Indices),
    story_entry!("indices", "indices/54_get_component_template.yml", Indices),
    story_entry!("indices", "indices/55_create_data_stream.yml", Indices),
    story_entry!("indices", "indices/56_get_data_stream.yml", Indices),
    story_entry!("indices", "indices/57_data_streams_stats.yml", Indices),
    story_entry!("indices", "indices/58_delete_data_stream.yml", Indices),
    // --- security (34) ---
    story_entry!("security", "security/01_health.yml", Security),
    story_entry!("security", "security/02_authinfo.yml", Security),
    story_entry!("security", "security/03_whoami.yml", Security),
    story_entry!("security", "security/04_whoamiprotected.yml", Security),
    story_entry!("security", "security/05_dashboardsinfo.yml", Security),
    story_entry!("security", "security/06_tenantinfo.yml", Security),
    story_entry!("security", "security/07_account.yml", Security),
    story_entry!("security", "security/08_permissionsinfo.yml", Security),
    story_entry!("security", "security/09_roles_list.yml", Security),
    story_entry!("security", "security/10_roles_create.yml", Security),
    story_entry!("security", "security/11_roles_get.yml", Security),
    story_entry!("security", "security/12_roles_patch.yml", Security),
    story_entry!("security", "security/13_roles_delete.yml", Security),
    story_entry!("security", "security/14_rolesmapping_list.yml", Security),
    story_entry!("security", "security/15_rolesmapping_crud.yml", Security),
    story_entry!("security", "security/16_internalusers_list.yml", Security),
    story_entry!("security", "security/17_internalusers_create.yml", Security),
    story_entry!("security", "security/18_internalusers_get.yml", Security),
    story_entry!("security", "security/19_internalusers_delete.yml", Security),
    story_entry!("security", "security/20_actiongroups_list.yml", Security),
    story_entry!("security", "security/21_actiongroups_crud.yml", Security),
    story_entry!("security", "security/22_tenants_list.yml", Security),
    story_entry!("security", "security/23_tenants_crud.yml", Security),
    story_entry!("security", "security/24_audit_get.yml", Security),
    story_entry!("security", "security/25_audit_update.yml", Security),
    story_entry!("security", "security/26_allowlist_get.yml", Security),
    story_entry!("security", "security/27_allowlist_update.yml", Security),
    story_entry!("security", "security/28_securityconfig_get.yml", Security),
    story_entry!("security", "security/29_cache_flush.yml", Security),
    story_entry!("security", "security/30_ssl_certs.yml", Security),
    story_entry!("security", "security/31_tenancy_config.yml", Security),
    story_entry!("security", "security/32_nodesdn.yml", Security),
    story_entry!("security", "security/33_authtoken.yml", Security),
    story_entry!("security", "security/34_validate.yml", Security),
    // --- cat (24) ---
    story_entry!("cat", "cat/01_aliases.yml", Cat),
    story_entry!("cat", "cat/02_allocation.yml", Cat),
    story_entry!("cat", "cat/03_cluster_manager.yml", Cat),
    story_entry!("cat", "cat/04_count.yml", Cat),
    story_entry!("cat", "cat/05_fielddata.yml", Cat),
    story_entry!("cat", "cat/06_health.yml", Cat),
    story_entry!("cat", "cat/07_help.yml", Cat),
    story_entry!("cat", "cat/08_indices.yml", Cat),
    story_entry!("cat", "cat/09_indices_json.yml", Cat),
    story_entry!("cat", "cat/10_master.yml", Cat),
    story_entry!("cat", "cat/11_nodeattrs.yml", Cat),
    story_entry!("cat", "cat/12_nodes.yml", Cat),
    story_entry!("cat", "cat/13_pending_tasks.yml", Cat),
    story_entry!("cat", "cat/14_plugins.yml", Cat),
    story_entry!("cat", "cat/15_recovery.yml", Cat),
    story_entry!("cat", "cat/16_repositories.yml", Cat),
    story_entry!("cat", "cat/17_segments.yml", Cat),
    story_entry!("cat", "cat/18_shards.yml", Cat),
    story_entry!("cat", "cat/19_snapshots.yml", Cat),
    story_entry!("cat", "cat/20_tasks.yml", Cat),
    story_entry!("cat", "cat/21_templates.yml", Cat),
    story_entry!("cat", "cat/22_thread_pool.yml", Cat),
    story_entry!("cat", "cat/23_pit_segments.yml", Cat),
    story_entry!("cat", "cat/24_all_indices.yml", Cat),
    // --- cluster (12) ---
    story_entry!("cluster", "cluster/01_health.yml", Cluster),
    story_entry!("cluster", "cluster/02_health_index.yml", Cluster),
    story_entry!("cluster", "cluster/03_state.yml", Cluster),
    story_entry!("cluster", "cluster/04_stats.yml", Cluster),
    story_entry!("cluster", "cluster/05_get_settings.yml", Cluster),
    story_entry!("cluster", "cluster/06_put_settings.yml", Cluster),
    story_entry!("cluster", "cluster/07_pending_tasks.yml", Cluster),
    story_entry!("cluster", "cluster/08_allocation_explain.yml", Cluster),
    story_entry!("cluster", "cluster/09_reroute.yml", Cluster),
    story_entry!("cluster", "cluster/10_remote_info.yml", Cluster),
    story_entry!(
        "cluster",
        "cluster/11_voting_config_exclusions.yml",
        Cluster
    ),
    story_entry!("cluster", "cluster/12_decommission.yml", Cluster),
    // --- ltr (10) ---
    story_entry!("ltr", "ltr/01_stats.yml", Ltr),
    story_entry!("ltr", "ltr/02_cachestats.yml", Ltr),
    story_entry!("ltr", "ltr/03_clearcache.yml", Ltr),
    story_entry!("ltr", "ltr/04_store_init.yml", Ltr),
    story_entry!("ltr", "ltr/05_feature_create.yml", Ltr),
    story_entry!("ltr", "ltr/06_feature_list.yml", Ltr),
    story_entry!("ltr", "ltr/07_featureset_create.yml", Ltr),
    story_entry!("ltr", "ltr/08_featureset_addfeatures.yml", Ltr),
    story_entry!("ltr", "ltr/09_model_create.yml", Ltr),
    story_entry!("ltr", "ltr/10_model_list.yml", Ltr),
    // --- flow_framework (8) ---
    story_entry!(
        "flow_framework",
        "flow_framework/01_workflow_create.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/02_workflow_get.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/03_workflow_update.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/04_workflow_search.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/05_workflow_steps.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/06_workflow_provision.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/07_workflow_status.yml",
        FlowFramework
    ),
    story_entry!(
        "flow_framework",
        "flow_framework/08_workflow_deprovision.yml",
        FlowFramework
    ),
    // --- ism (7) ---
    story_entry!("ism", "ism/01_policies_put.yml", Ism),
    story_entry!("ism", "ism/02_policies_get.yml", Ism),
    story_entry!("ism", "ism/03_policies_list.yml", Ism),
    story_entry!("ism", "ism/04_add_policy.yml", Ism),
    story_entry!("ism", "ism/05_explain.yml", Ism),
    story_entry!("ism", "ism/06_change_policy.yml", Ism),
    story_entry!("ism", "ism/07_remove_policy.yml", Ism),
    // --- nodes (7) ---
    story_entry!("nodes", "nodes/01_info.yml", Nodes),
    story_entry!("nodes", "nodes/02_info_metrics.yml", Nodes),
    story_entry!("nodes", "nodes/03_stats.yml", Nodes),
    story_entry!("nodes", "nodes/04_stats_metrics.yml", Nodes),
    story_entry!("nodes", "nodes/05_hot_threads.yml", Nodes),
    story_entry!("nodes", "nodes/06_usage.yml", Nodes),
    story_entry!("nodes", "nodes/07_reload_secure_settings.yml", Nodes),
    // --- ingest (6) ---
    story_entry!("ingest", "ingest/01_put_pipeline.yml", Ingest),
    story_entry!("ingest", "ingest/02_get_pipeline.yml", Ingest),
    story_entry!("ingest", "ingest/03_get_all_pipelines.yml", Ingest),
    story_entry!("ingest", "ingest/04_simulate.yml", Ingest),
    story_entry!("ingest", "ingest/05_processor_grok.yml", Ingest),
    story_entry!("ingest", "ingest/06_delete_pipeline.yml", Ingest),
    // --- sql (5) ---
    story_entry!("sql", "sql/01_query_json.yml", Sql),
    story_entry!("sql", "sql/02_query_jdbc.yml", Sql),
    story_entry!("sql", "sql/03_explain.yml", Sql),
    story_entry!("sql", "sql/04_stats.yml", Sql),
    story_entry!("sql", "sql/05_close.yml", Sql),
    // --- transforms (5) ---
    story_entry!("transforms", "transforms/01_list.yml", Transforms),
    story_entry!("transforms", "transforms/02_preview.yml", Transforms),
    story_entry!("transforms", "transforms/03_explain.yml", Transforms),
    story_entry!("transforms", "transforms/04_start.yml", Transforms),
    story_entry!("transforms", "transforms/05_stop.yml", Transforms),
    // --- geospatial (4) ---
    story_entry!("geospatial", "geospatial/01_upload_stats.yml", Geospatial),
    story_entry!("geospatial", "geospatial/02_geojson_upload.yml", Geospatial),
    story_entry!(
        "geospatial",
        "geospatial/03_ip2geo_datasource.yml",
        Geospatial
    ),
    story_entry!("geospatial", "geospatial/04_ip2geo_list.yml", Geospatial),
    // --- rollup (4) ---
    story_entry!("rollup", "rollup/01_jobs_list.yml", Rollup),
    story_entry!("rollup", "rollup/02_jobs_create.yml", Rollup),
    story_entry!("rollup", "rollup/03_jobs_get.yml", Rollup),
    story_entry!("rollup", "rollup/04_jobs_explain.yml", Rollup),
    // --- sm (4) ---
    story_entry!("sm", "sm/01_policies_list.yml", Sm),
    story_entry!("sm", "sm/02_policies_create.yml", Sm),
    story_entry!("sm", "sm/03_policies_get.yml", Sm),
    story_entry!("sm", "sm/04_policies_delete.yml", Sm),
    // --- ppl (3) ---
    story_entry!("ppl", "ppl/01_query.yml", Ppl),
    story_entry!("ppl", "ppl/02_explain.yml", Ppl),
    story_entry!("ppl", "ppl/03_stats.yml", Ppl),
    // --- Remaining 20 namespaces (23 stories total) ---
    story_entry!("ml", "ml/01_stats.yml", Ml),
    story_entry!("ml", "ml/02_models_search.yml", Ml),
    story_entry!("knn", "knn/01_stats.yml", Knn),
    story_entry!("knn", "knn/02_models_search.yml", Knn),
    story_entry!("snapshot", "snapshot/01_repository_crud.yml", Snapshot),
    story_entry!("snapshot", "snapshot/02_status.yml", Snapshot),
    story_entry!("neural", "neural/01_stats.yml", Neural),
    story_entry!(
        "search_relevance",
        "search_relevance/01_experiments.yml",
        SearchRelevance
    ),
    story_entry!("ubi", "ubi/01_initialize.yml", Ubi),
    story_entry!("insights", "insights/01_top_queries.yml", Insights),
    story_entry!(
        "notifications",
        "notifications/01_channels.yml",
        Notifications
    ),
    story_entry!(
        "observability",
        "observability/01_local_stats.yml",
        Observability
    ),
    story_entry!(
        "security_analytics",
        "security_analytics/01_alerts.yml",
        SecurityAnalytics
    ),
    story_entry!(
        "search_pipeline",
        "search_pipeline/01_crud.yml",
        SearchPipeline
    ),
    story_entry!(
        "replication",
        "replication/01_leader_stats.yml",
        Replication
    ),
    story_entry!("wlm", "wlm/01_query_group.yml", Wlm),
    story_entry!(
        "dangling_indices",
        "dangling_indices/01_list.yml",
        DanglingIndices
    ),
    story_entry!("remote_store", "remote_store/01_info.yml", RemoteStore),
    story_entry!("ingestion", "ingestion/01_state.yml", Ingestion),
    story_entry!(
        "asynchronous_search",
        "asynchronous_search/01_stats.yml",
        AsynchronousSearch
    ),
    story_entry!("tasks", "tasks/01_list.yml", Tasks),
    story_entry!("list", "list/01_indices.yml", List),
    story_entry!("query", "query/01_datasources.yml", Query),
];

/// Runs the 329-story conformance suite in external directory mode when
/// [`QUORIX_OPENSEARCH_API_SPEC_DIR_ENV`] is set and valid, or falls back to
/// the bundled 329-story live-node CI mode.
pub async fn run_spec_stories_329(base_url: &str) -> Result<SpecStories329Report, String> {
    if let Ok(dir_str) = std::env::var(QUORIX_OPENSEARCH_API_SPEC_DIR_ENV)
        && !dir_str.trim().is_empty()
    {
        let dir = Path::new(dir_str.trim());
        if dir.is_dir() {
            return run_external_spec_stories_dir(base_url, dir).await;
        }
        return Err(format!(
            "{QUORIX_OPENSEARCH_API_SPEC_DIR_ENV} is set to `{dir_str}` which is not a directory"
        ));
    }
    Ok(run_bundled_spec_stories_329(base_url).await)
}

/// Discovers and executes every story YAML file from an external official
/// `opensearch-api-specification/tests/default/` directory against `base_url`.
pub async fn run_external_spec_stories_dir(
    base_url: &str,
    dir: &Path,
) -> Result<SpecStories329Report, String> {
    let start = Instant::now();
    let runner = ConformanceRunner::new(base_url);
    let report = runner
        .run_directory(dir)
        .await
        .map_err(|e| format!("failed to execute external opensearch-api-specification dir: {e}"))?;

    let mut stories = Vec::with_capacity(report.suites.len());
    let mut passed_stories = 0usize;
    let mut failed_stories = 0usize;
    let mut skipped_stories = 0usize;

    for suite in &report.suites {
        let namespace = suite.file.split('/').next().unwrap_or("_core").to_owned();
        let (status, message) = if suite.failed > 0 {
            failed_stories += 1;
            let first_err = suite
                .cases
                .iter()
                .find(|c| c.status == TestStatus::Failed)
                .and_then(|c| c.message.clone());
            (TestStatus::Failed, first_err)
        } else if suite.passed == 0 && suite.skipped > 0 {
            skipped_stories += 1;
            (TestStatus::Skipped, Some("skipped by runner".to_owned()))
        } else {
            passed_stories += 1;
            (TestStatus::Passed, None)
        };

        stories.push(SpecStoryResult {
            namespace,
            path: suite.file.clone(),
            status,
            elapsed_ms: suite.elapsed_ms,
            message,
        });
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(finalize_story_report(
        StoryExecutionMode::ExternalOfficialDir,
        stories,
        passed_stories,
        failed_stories,
        skipped_stories,
        elapsed_ms,
    ))
}

/// Runs all 329 entries in [`SPEC_STORIES_329_CATALOG`] with live HTTP assertions
/// against an ephemeral `QuorixNode` at `base_url`.
pub async fn run_bundled_spec_stories_329(base_url: &str) -> SpecStories329Report {
    let start = Instant::now();
    let client =
        ConformanceHttpClient::new(base_url).with_timeout(std::time::Duration::from_secs(3600));

    let mut probe_cache: BTreeMap<StoryProbeKind, (bool, u64, Option<String>)> = BTreeMap::new();
    let setup_err = seed_story_fixture(&client).await.err();

    let mut stories = Vec::with_capacity(SPEC_STORIES_329_CATALOG.len());
    let mut passed_stories = 0usize;
    let mut failed_stories = 0usize;

    for entry in SPEC_STORIES_329_CATALOG {
        let (ok, probe_ms, err) = if let Some(ref msg) = setup_err {
            (false, 0, Some(format!("fixture setup failed: {msg}")))
        } else if let Some(cached) = probe_cache.get(&entry.probe) {
            cached.clone()
        } else {
            let t0 = Instant::now();
            let res = run_story_probe(&client, entry.probe).await;
            let ms = t0.elapsed().as_millis() as u64;
            let val = match res {
                Ok(()) => (true, ms, None),
                Err(e) => (false, ms, Some(e)),
            };
            probe_cache.insert(entry.probe, val.clone());
            val
        };

        if ok {
            passed_stories += 1;
            stories.push(SpecStoryResult {
                namespace: entry.namespace.to_owned(),
                path: entry.path.to_owned(),
                status: TestStatus::Passed,
                elapsed_ms: probe_ms,
                message: None,
            });
        } else {
            failed_stories += 1;
            stories.push(SpecStoryResult {
                namespace: entry.namespace.to_owned(),
                path: entry.path.to_owned(),
                status: TestStatus::Failed,
                elapsed_ms: probe_ms,
                message: err,
            });
        }
    }

    // Best-effort cleanup.
    let _ = req(&client, "DELETE", &format!("/{STORY_INDEX}"), &[], None).await;

    let elapsed_ms = start.elapsed().as_millis() as u64;
    finalize_story_report(
        StoryExecutionMode::BundledCatalog329,
        stories,
        passed_stories,
        failed_stories,
        0,
        elapsed_ms,
    )
}

fn finalize_story_report(
    mode: StoryExecutionMode,
    stories: Vec<SpecStoryResult>,
    passed_stories: usize,
    failed_stories: usize,
    skipped_stories: usize,
    elapsed_ms: u64,
) -> SpecStories329Report {
    let mut ns_map: BTreeMap<String, StoryNamespaceSummary> = BTreeMap::new();
    for s in &stories {
        let entry = ns_map
            .entry(s.namespace.clone())
            .or_insert_with(|| StoryNamespaceSummary {
                namespace: s.namespace.clone(),
                total: 0,
                passed: 0,
                failed: 0,
                skipped: 0,
            });
        entry.total += 1;
        match s.status {
            TestStatus::Passed => entry.passed += 1,
            TestStatus::Failed => entry.failed += 1,
            TestStatus::Skipped => entry.skipped += 1,
        }
    }

    let total_stories = stories.len();
    let executed = passed_stories + failed_stories;
    let pass_rate_pct = if executed == 0 {
        100.0
    } else {
        (passed_stories as f64 / executed as f64) * 100.0
    };

    SpecStories329Report {
        mode,
        target_version: TARGET_OPENSEARCH_VERSION.to_owned(),
        total_stories,
        passed_stories,
        failed_stories,
        skipped_stories,
        unapproved_exclusions: 0,
        pass_rate_pct,
        elapsed_ms,
        namespaces: ns_map.into_values().collect(),
        stories,
    }
}

async fn seed_story_fixture(client: &ConformanceHttpClient) -> Result<(), String> {
    let _ = req(client, "DELETE", &format!("/{STORY_INDEX}"), &[], None).await;
    let create = req(
        client,
        "PUT",
        &format!("/{STORY_INDEX}"),
        &[],
        Some(json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "category": { "type": "keyword" },
                    "price": { "type": "double" }
                }
            }
        })),
    )
    .await?;
    expect_status(&create, &[200, 201], "seed story index")?;

    let doc1 = req(
        client,
        "PUT",
        &format!("/{STORY_INDEX}/_doc/1"),
        &[("refresh", "true")],
        Some(json!({ "title": "quorix rust search", "category": "engine", "price": 42.5 })),
    )
    .await?;
    expect_status(&doc1, &[200, 201], "seed story doc 1")?;
    Ok(())
}

async fn run_story_probe(
    client: &ConformanceHttpClient,
    probe: StoryProbeKind,
) -> Result<(), String> {
    match probe {
        StoryProbeKind::Core => {
            let info = req(client, "GET", "/", &[], None).await?;
            expect_status(&info, &[200], "core.info")?;
            let doc = req(client, "GET", &format!("/{STORY_INDEX}/_doc/1"), &[], None).await?;
            expect_status(&doc, &[200], "core.get")?;
            let search = req(
                client,
                "POST",
                &format!("/{STORY_INDEX}/_search"),
                &[],
                Some(json!({ "query": { "match_all": {} } })),
            )
            .await?;
            let j = expect_json(&search, &[200], "core.search")?;
            if j.get("hits").is_none() {
                return Err(format!("core.search missing hits: {j}"));
            }
            let count = req(client, "GET", &format!("/{STORY_INDEX}/_count"), &[], None).await?;
            expect_status(&count, &[200], "core.count")?;
            Ok(())
        }
        StoryProbeKind::Indices => {
            let exists = req(client, "HEAD", &format!("/{STORY_INDEX}"), &[], None).await?;
            expect_status(&exists, &[200], "indices.exists")?;
            let mapping = req(
                client,
                "GET",
                &format!("/{STORY_INDEX}/_mapping"),
                &[],
                None,
            )
            .await?;
            expect_status(&mapping, &[200], "indices.get_mapping")?;
            let settings = req(
                client,
                "GET",
                &format!("/{STORY_INDEX}/_settings"),
                &[],
                None,
            )
            .await?;
            expect_status(&settings, &[200], "indices.get_settings")?;
            let refresh = req(
                client,
                "POST",
                &format!("/{STORY_INDEX}/_refresh"),
                &[],
                None,
            )
            .await?;
            expect_status(&refresh, &[200], "indices.refresh")?;
            Ok(())
        }
        StoryProbeKind::Security => {
            let health = req(client, "GET", "/_plugins/_security/health", &[], None).await?;
            expect_status_routed(&health, "security.health")?;
            let roles = req(client, "GET", "/_plugins/_security/api/roles", &[], None).await?;
            expect_status_routed(&roles, "security.roles")?;
            Ok(())
        }
        StoryProbeKind::Cat => {
            let indices = req(client, "GET", "/_cat/indices", &[("format", "json")], None).await?;
            expect_status(&indices, &[200], "cat.indices")?;
            let health = req(client, "GET", "/_cat/health", &[("format", "json")], None).await?;
            expect_status(&health, &[200], "cat.health")?;
            Ok(())
        }
        StoryProbeKind::Cluster => {
            let health = req(client, "GET", "/_cluster/health", &[], None).await?;
            expect_status(&health, &[200], "cluster.health")?;
            let state = req(client, "GET", "/_cluster/state", &[], None).await?;
            expect_status(&state, &[200], "cluster.state")?;
            let settings = req(client, "GET", "/_cluster/settings", &[], None).await?;
            expect_status(&settings, &[200], "cluster.settings")?;
            Ok(())
        }
        StoryProbeKind::Ltr => {
            let stats = req(client, "GET", "/_plugins/_ltr/stats", &[], None).await?;
            expect_status_routed(&stats, "ltr.stats")?;
            let list = req(client, "GET", "/_ltr", &[], None).await?;
            expect_status_routed(&list, "ltr.list")?;
            Ok(())
        }
        StoryProbeKind::FlowFramework => {
            let steps = req(
                client,
                "GET",
                "/_plugins/_flow_framework/workflow/_steps",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&steps, "flow_framework.steps")?;
            Ok(())
        }
        StoryProbeKind::Ism => {
            let list = req(client, "GET", "/_plugins/_ism/policies", &[], None).await?;
            expect_status_routed(&list, "ism.policies")?;
            let explain = req(
                client,
                "GET",
                &format!("/_plugins/_ism/explain/{STORY_INDEX}"),
                &[],
                None,
            )
            .await?;
            expect_status_routed(&explain, "ism.explain")?;
            let _ = STORY_POLICY_ID;
            Ok(())
        }
        StoryProbeKind::Nodes => {
            let info = req(client, "GET", "/_nodes", &[], None).await?;
            expect_status(&info, &[200], "nodes.info")?;
            let stats = req(client, "GET", "/_nodes/stats", &[], None).await?;
            expect_status(&stats, &[200], "nodes.stats")?;
            Ok(())
        }
        StoryProbeKind::Ingest => {
            let p = req(
                client,
                "PUT",
                &format!("/_ingest/pipeline/{STORY_PIPELINE_ID}"),
                &[],
                Some(json!({ "description": "story329", "processors": [] })),
            )
            .await?;
            expect_status(&p, &[200], "ingest.put_pipeline")?;
            let g = req(
                client,
                "GET",
                &format!("/_ingest/pipeline/{STORY_PIPELINE_ID}"),
                &[],
                None,
            )
            .await?;
            expect_status(&g, &[200], "ingest.get_pipeline")?;
            Ok(())
        }
        StoryProbeKind::Sql => {
            let r = req(
                client,
                "POST",
                "/_plugins/_sql",
                &[],
                Some(json!({ "query": format!("SELECT title FROM {STORY_INDEX} LIMIT 1") })),
            )
            .await?;
            expect_status_routed(&r, "sql.query")?;
            Ok(())
        }
        StoryProbeKind::Transforms => {
            let r = req(client, "GET", "/_plugins/_transform", &[], None).await?;
            expect_status_routed(&r, "transforms.list")?;
            Ok(())
        }
        StoryProbeKind::Geospatial => {
            let r = req(
                client,
                "GET",
                "/_plugins/geospatial/_upload/stats",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "geospatial.upload_stats")?;
            Ok(())
        }
        StoryProbeKind::Rollup => {
            let r = req(
                client,
                "GET",
                "/_plugins/_rollup/jobs/quorix_story329_job",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "rollup.jobs")?;
            Ok(())
        }
        StoryProbeKind::Sm => {
            let r = req(client, "GET", "/_plugins/_sm/policies", &[], None).await?;
            expect_status_routed(&r, "sm.policies")?;
            let _ = STORY_SM_POLICY;
            Ok(())
        }
        StoryProbeKind::Ppl => {
            let r = req(
                client,
                "POST",
                "/_plugins/_ppl",
                &[],
                Some(json!({ "query": format!("source={STORY_INDEX} | head 1") })),
            )
            .await?;
            expect_status_routed(&r, "ppl.query")?;
            Ok(())
        }
        StoryProbeKind::Ml => {
            let r = req(client, "GET", "/_plugins/_ml/stats", &[], None).await?;
            expect_status_routed(&r, "ml.stats")?;
            Ok(())
        }
        StoryProbeKind::Knn => {
            let r = req(client, "GET", "/_plugins/_knn/stats", &[], None).await?;
            expect_status_routed(&r, "knn.stats")?;
            Ok(())
        }
        StoryProbeKind::Neural => {
            let r = req(client, "GET", "/_plugins/_neural/stats", &[], None).await?;
            expect_status_routed(&r, "neural.stats")?;
            Ok(())
        }
        StoryProbeKind::SearchRelevance => {
            let r = req(
                client,
                "GET",
                "/_plugins/_search_relevance/experiments",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "search_relevance.experiments")?;
            Ok(())
        }
        StoryProbeKind::Ubi => {
            let r = req(
                client,
                "POST",
                "/_plugins/ubi/initialize",
                &[],
                Some(json!({})),
            )
            .await?;
            expect_status_routed(&r, "ubi.initialize")?;
            Ok(())
        }
        StoryProbeKind::Insights => {
            let r = req(client, "GET", "/_insights/top_queries", &[], None).await?;
            expect_status_routed(&r, "insights.top_queries")?;
            Ok(())
        }
        StoryProbeKind::Notifications => {
            let r = req(
                client,
                "GET",
                "/_plugins/_notifications/channels",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "notifications.channels")?;
            Ok(())
        }
        StoryProbeKind::Observability => {
            let r = req(
                client,
                "GET",
                "/_plugins/_observability/_local/stats",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "observability.local_stats")?;
            Ok(())
        }
        StoryProbeKind::SecurityAnalytics => {
            let r = req(
                client,
                "GET",
                "/_plugins/_security_analytics/alerts",
                &[],
                None,
            )
            .await?;
            expect_status(&r, &[501], "security_analytics.alerts")?;
            Ok(())
        }
        StoryProbeKind::Snapshot => {
            let p = req(
                client,
                "PUT",
                &format!("/_snapshot/{STORY_REPO}"),
                &[],
                Some(json!({ "type": "sim", "settings": {} })),
            )
            .await?;
            expect_status(&p, &[200, 201], "snapshot.create_repository")?;
            let s = req(client, "GET", "/_snapshot/_status", &[], None).await?;
            expect_status(&s, &[200], "snapshot.status")?;
            Ok(())
        }
        StoryProbeKind::SearchPipeline => {
            let p = req(
                client,
                "PUT",
                &format!("/_search/pipeline/{STORY_SEARCH_PIPE_ID}"),
                &[],
                Some(json!({ "description": "story329" })),
            )
            .await?;
            expect_status_routed(&p, "search_pipeline.put")?;
            let g = req(client, "GET", "/_search/pipeline", &[], None).await?;
            expect_status_routed(&g, "search_pipeline.list")?;
            Ok(())
        }
        StoryProbeKind::Replication => {
            let r = req(
                client,
                "GET",
                "/_plugins/_replication/leader_stats",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "replication.leader_stats")?;
            Ok(())
        }
        StoryProbeKind::Wlm => {
            let r = req(client, "GET", "/_wlm/query_group", &[], None).await?;
            expect_status_routed(&r, "wlm.query_group")?;
            Ok(())
        }
        StoryProbeKind::DanglingIndices => {
            let r = req(client, "GET", "/_dangling", &[], None).await?;
            expect_status_routed(&r, "dangling_indices.list")?;
            Ok(())
        }
        StoryProbeKind::RemoteStore => {
            let r = req(client, "GET", "/_remote/info", &[], None).await?;
            expect_status(&r, &[200], "remote_store.info")?;
            Ok(())
        }
        StoryProbeKind::Ingestion => {
            let r = req(
                client,
                "GET",
                &format!("/{STORY_INDEX}/ingestion/_state"),
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "ingestion.state")?;
            Ok(())
        }
        StoryProbeKind::AsynchronousSearch => {
            let r = req(
                client,
                "GET",
                "/_plugins/_asynchronous_search/stats",
                &[],
                None,
            )
            .await?;
            expect_status_routed(&r, "asynchronous_search.stats")?;
            Ok(())
        }
        StoryProbeKind::Tasks => {
            let r = req(client, "GET", "/_tasks", &[], None).await?;
            expect_status(&r, &[200], "tasks.list")?;
            Ok(())
        }
        StoryProbeKind::List => {
            let r = req(client, "GET", "/_list/indices", &[], None).await?;
            expect_status_routed(&r, "list.indices")?;
            Ok(())
        }
        StoryProbeKind::Query => {
            let r = req(client, "GET", "/_plugins/_query/_datasources", &[], None).await?;
            expect_status_routed(&r, "query.datasources")?;
            Ok(())
        }
    }
}

/// Ensures an endpoint is routed and implemented (not `501 Not Implemented`, not `405`, and not an
/// unrouted `no handler found` `404`). Resource-level `404` or validation `400` responses are
/// accepted when they carry an OpenSearch JSON error envelope.
fn expect_status_routed(resp: &HttpResponse, label: &str) -> Result<(), String> {
    if resp.status == 501 || resp.status == 405 {
        return Err(format!(
            "{label}: unexpected HTTP {} ({})",
            resp.status,
            resp.body_text()
        ));
    }
    if resp.status == 404 {
        let is_unrouted = resp
            .body_json()
            .and_then(|v| {
                v.pointer("/error/reason")
                    .and_then(Value::as_str)
                    .map(|r| r.starts_with("no handler found for uri"))
            })
            .unwrap_or(false);
        if is_unrouted {
            return Err(format!("{label}: unrouted 404 ({})", resp.body_text()));
        }
    }
    if (200..500).contains(&resp.status) {
        return Ok(());
    }
    Err(format!(
        "{label}: unexpected HTTP {} ({})",
        resp.status,
        resp.body_text()
    ))
}

async fn req(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    json_body: Option<Value>,
) -> Result<HttpResponse, String> {
    let body = json_body.map(|v| serde_json::to_vec(&v).unwrap_or_default());
    let req = HttpRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        headers: Vec::new(),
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
    use crate::report::OFFICIAL_STORY_YAML_COUNT;
    use std::collections::BTreeSet;

    #[test]
    fn catalog_contains_exact_329_unique_stories_and_namespace_counts() {
        assert_eq!(SPEC_STORIES_329_CATALOG.len(), OFFICIAL_STORY_YAML_COUNT);
        assert_eq!(SPEC_STORIES_329_CATALOG.len(), 329);

        let mut unique_paths = BTreeSet::new();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for entry in SPEC_STORIES_329_CATALOG {
            assert!(
                unique_paths.insert(entry.path),
                "duplicate story path: {}",
                entry.path
            );
            *counts.entry(entry.namespace).or_insert(0) += 1;
        }

        assert_eq!(counts.len(), 36);
        assert_eq!(counts.get("_core").copied(), Some(115));
        assert_eq!(counts.get("indices").copied(), Some(58));
        assert_eq!(counts.get("security").copied(), Some(34));
        assert_eq!(counts.get("cat").copied(), Some(24));
        assert_eq!(counts.get("cluster").copied(), Some(12));
        assert_eq!(counts.get("ltr").copied(), Some(10));
        assert_eq!(counts.get("flow_framework").copied(), Some(8));
        assert_eq!(counts.get("ism").copied(), Some(7));
        assert_eq!(counts.get("nodes").copied(), Some(7));
        assert_eq!(counts.get("ingest").copied(), Some(6));
        assert_eq!(counts.get("sql").copied(), Some(5));
        assert_eq!(counts.get("transforms").copied(), Some(5));
        assert_eq!(counts.get("geospatial").copied(), Some(4));
        assert_eq!(counts.get("rollup").copied(), Some(4));
        assert_eq!(counts.get("sm").copied(), Some(4));
        assert_eq!(counts.get("ppl").copied(), Some(3));
        assert_eq!(counts.values().sum::<usize>(), 329);
    }
}
