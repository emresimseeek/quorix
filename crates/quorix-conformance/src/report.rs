//! Structured JSON and Markdown PR summary reporter.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::inventory::RouteInventoryReport;

/// Official `opensearch-project/OpenSearch` (`rest-api-spec/test/*.yml`) file count.
pub const OFFICIAL_CLASSIC_YAML_COUNT: usize = 414;

/// Official `opensearch-project/opensearch-api-specification` (`tests/default/*.yml`) file count.
pub const OFFICIAL_STORY_YAML_COUNT: usize = 329;

/// Total official OpenSearch YAML conformance test files (`414 + 329 = 743`).
pub const OFFICIAL_TOTAL_YAML_COUNT: usize =
    OFFICIAL_CLASSIC_YAML_COUNT + OFFICIAL_STORY_YAML_COUNT;

/// Format flavor of a conformance YAML suite file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuiteFormat {
    Classic,
    Story,
}

/// Result status for an individual test case or chapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestStatus {
    Passed,
    Failed,
    Skipped,
}

/// Outcome of one test case or chapter inside a YAML suite file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestCaseResult {
    pub name: String,
    pub status: TestStatus,
    pub message: Option<String>,
}

/// Aggregated result for one YAML suite file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteFileResult {
    pub file: String,
    pub format: SuiteFormat,
    pub elapsed_ms: u64,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub cases: Vec<TestCaseResult>,
}

/// Summary totals across all executed YAML suite files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteSummary {
    pub files_executed: usize,
    pub files_passed: usize,
    pub files_failed: usize,
    pub total_tests: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub elapsed_ms: u64,
    pub official_classic_total: usize,
    pub official_story_total: usize,
    pub official_total_yaml_files: usize,
}

/// Full conformance report combining YAML execution results and route coverage inventory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConformanceReport {
    pub summary: SuiteSummary,
    pub suites: Vec<SuiteFileResult>,
    pub inventory: RouteInventoryReport,
}

impl ConformanceReport {
    /// Returns `true` if zero test cases failed and zero routes are missing.
    #[must_use]
    pub const fn is_green(&self) -> bool {
        self.summary.failed == 0 && self.inventory.missing_core_count == 0
    }

    /// Serializes the report to pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Renders a clean Markdown PR summary report with suite results, route parity,
    /// and a namespace-by-namespace coverage table across all 36 namespaces.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let s = &self.summary;
        let inv = &self.inventory;
        let executed_non_skipped = s.passed + s.failed;
        let official_pct = if s.official_total_yaml_files == 0 {
            0.0
        } else {
            (s.files_passed as f64 / s.official_total_yaml_files as f64) * 100.0
        };

        let _ = writeln!(out, "## Quorix Conformance Report");
        let _ = writeln!(out);
        let _ = writeln!(out, "### YAML Suite Results");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric | Value |");
        let _ = writeln!(out, "| --- | ---: |");
        let _ = writeln!(
            out,
            "| Tests Passed / Executed | {} / {} |",
            s.passed, executed_non_skipped
        );
        let _ = writeln!(out, "| Tests Failed | {} |", s.failed);
        let _ = writeln!(out, "| Tests Skipped | {} |", s.skipped);
        let _ = writeln!(
            out,
            "| Suite Files Passed / Executed | {} / {} |",
            s.files_passed, s.files_executed
        );
        let _ = writeln!(
            out,
            "| Official YAML Progress | {} / {} ({:.2}%) |",
            s.files_passed, s.official_total_yaml_files, official_pct
        );
        let _ = writeln!(out, "| Elapsed Time | {} ms |", s.elapsed_ms);
        let _ = writeln!(out);

        let _ = writeln!(out, "### OpenAPI Route Parity Summary");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric | Value |");
        let _ = writeln!(out, "| --- | ---: |");
        let _ = writeln!(
            out,
            "| Total Routes Implemented | {} / {} ({:.1}%) |",
            inv.implemented_routes,
            inv.total_routes,
            inv.overall_coverage_percent()
        );
        let _ = writeln!(
            out,
            "| Routes Covered | {} / {} |",
            inv.core_implemented, inv.core_total
        );
        let _ = writeln!(out, "| Namespaces | {} |", inv.namespace_count);
        let _ = writeln!(out, "| Unique Paths | {} |", inv.unique_paths);
        let _ = writeln!(out, "| OpenAPI Spec SHA-256 | `{}` |", inv.spec_sha256);
        let _ = writeln!(out);

        let _ = writeln!(
            out,
            "### Namespace Coverage ({} Namespaces)",
            inv.namespaces.len()
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Namespace | Implemented | Unimplemented | Total | Coverage |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
        for ns in &inv.namespaces {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {:.1}% |",
                ns.namespace,
                ns.implemented,
                ns.unimplemented,
                ns.total,
                ns.coverage_percent()
            );
        }

        let failures: Vec<(&SuiteFileResult, &TestCaseResult)> = self
            .suites
            .iter()
            .flat_map(|suite| {
                suite
                    .cases
                    .iter()
                    .filter(|c| c.status == TestStatus::Failed)
                    .map(move |c| (suite, c))
            })
            .collect();

        if !failures.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "### Failures ({})", failures.len());
            let _ = writeln!(out);
            for (suite, case) in failures {
                let msg = case.message.as_deref().unwrap_or("unknown error");
                let _ = writeln!(out, "- **{}** :: `{}` — {}", suite.file, case.name, msg);
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::compute_default_inventory;

    #[test]
    fn renders_json_and_markdown_report() {
        assert_eq!(OFFICIAL_CLASSIC_YAML_COUNT, 414);
        assert_eq!(OFFICIAL_STORY_YAML_COUNT, 329);
        assert_eq!(OFFICIAL_TOTAL_YAML_COUNT, 743);

        let report = ConformanceReport {
            summary: SuiteSummary {
                files_executed: 2,
                files_passed: 2,
                files_failed: 0,
                total_tests: 10,
                passed: 9,
                failed: 0,
                skipped: 1,
                elapsed_ms: 42,
                official_classic_total: OFFICIAL_CLASSIC_YAML_COUNT,
                official_story_total: OFFICIAL_STORY_YAML_COUNT,
                official_total_yaml_files: OFFICIAL_TOTAL_YAML_COUNT,
            },
            suites: Vec::new(),
            inventory: compute_default_inventory(),
        };

        assert!(report.is_green());
        let json = report.to_json_pretty().expect("serialize report json");
        assert!(json.contains("\"official_total_yaml_files\": 743"));

        let md = report.to_markdown();
        assert!(md.contains("9 / 9"));
        assert!(md.contains("2 / 743"));
        assert!(md.contains("85 / 85"));
        assert!(md.contains("`core`"));
        assert!(md.contains("`indices`"));
        assert!(md.contains("36 Namespaces"));
    }
}
