//! Deterministic YAML conformance runner orchestrating classic and story suites.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::classic::{parse_classic_suite, run_classic_suite};
use crate::client::ConformanceHttpClient;
use crate::inventory::compute_default_inventory;
use crate::report::{
    ConformanceReport, OFFICIAL_CLASSIC_YAML_COUNT, OFFICIAL_STORY_YAML_COUNT,
    OFFICIAL_TOTAL_YAML_COUNT, SuiteFileResult, SuiteFormat, SuiteSummary, TestCaseResult,
    TestStatus,
};
use crate::story::{parse_story_suite, run_story_suite};
use crate::yaml::parse_yaml_documents;

/// Runs classic REST YAML and OpenAPI story YAML suites deterministically against a target URL.
#[derive(Debug, Clone)]
pub struct ConformanceRunner {
    client: ConformanceHttpClient,
}

impl ConformanceRunner {
    /// Creates a runner targeting `base_url` (e.g. `http://127.0.0.1:9200`).
    #[must_use]
    pub fn new(base_url: &str) -> Self {
        Self {
            client: ConformanceHttpClient::new(base_url),
        }
    }

    /// Creates a runner wrapping an existing [`ConformanceHttpClient`].
    #[must_use]
    pub const fn with_client(client: ConformanceHttpClient) -> Self {
        Self { client }
    }

    /// Executes a single YAML suite string, auto-detecting classic vs story format.
    pub async fn run_yaml_str(&self, label: &str, yaml: &str) -> SuiteFileResult {
        let format = detect_suite_format(yaml);
        self.run_yaml_str_with_format(label, yaml, format).await
    }

    /// Executes a single YAML suite string with an explicit [`SuiteFormat`].
    pub async fn run_yaml_str_with_format(
        &self,
        label: &str,
        yaml: &str,
        format: SuiteFormat,
    ) -> SuiteFileResult {
        let start = Instant::now();
        let mut cases = Vec::new();
        let mut passed = 0usize;
        let mut failed = 0usize;
        let mut skipped = 0usize;

        match format {
            SuiteFormat::Classic => match parse_classic_suite(yaml) {
                Ok(suite) => {
                    for outcome in run_classic_suite(&self.client, &suite).await {
                        if outcome.skipped {
                            skipped += 1;
                            cases.push(TestCaseResult {
                                name: outcome.name,
                                status: TestStatus::Skipped,
                                message: outcome.skip_reason,
                            });
                        } else if let Some(err) = outcome.error {
                            failed += 1;
                            cases.push(TestCaseResult {
                                name: outcome.name,
                                status: TestStatus::Failed,
                                message: Some(err),
                            });
                        } else {
                            passed += 1;
                            cases.push(TestCaseResult {
                                name: outcome.name,
                                status: TestStatus::Passed,
                                message: None,
                            });
                        }
                    }
                }
                Err(err) => {
                    failed += 1;
                    cases.push(TestCaseResult {
                        name: "<parse>".to_owned(),
                        status: TestStatus::Failed,
                        message: Some(err.to_string()),
                    });
                }
            },
            SuiteFormat::Story => match parse_story_suite(yaml) {
                Ok(suite) => {
                    for outcome in run_story_suite(&self.client, &suite).await {
                        if outcome.skipped {
                            skipped += 1;
                            cases.push(TestCaseResult {
                                name: outcome.synopsis,
                                status: TestStatus::Skipped,
                                message: outcome.skip_reason,
                            });
                        } else if let Some(err) = outcome.error {
                            failed += 1;
                            cases.push(TestCaseResult {
                                name: outcome.synopsis,
                                status: TestStatus::Failed,
                                message: Some(err),
                            });
                        } else {
                            passed += 1;
                            cases.push(TestCaseResult {
                                name: outcome.synopsis,
                                status: TestStatus::Passed,
                                message: None,
                            });
                        }
                    }
                }
                Err(err) => {
                    failed += 1;
                    cases.push(TestCaseResult {
                        name: "<parse>".to_owned(),
                        status: TestStatus::Failed,
                        message: Some(err.to_string()),
                    });
                }
            },
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        SuiteFileResult {
            file: label.to_owned(),
            format,
            elapsed_ms,
            passed,
            failed,
            skipped,
            cases,
        }
    }

    /// Recursively discovers and executes all `.yml`/`.yaml` files under `dir` in sorted order.
    pub async fn run_directory(&self, dir: &Path) -> std::io::Result<ConformanceReport> {
        let mut files = Vec::new();
        collect_yaml_files(dir, &mut files)?;
        files.sort();

        let start = Instant::now();
        let mut suites = Vec::with_capacity(files.len());
        let mut files_passed = 0usize;
        let mut files_failed = 0usize;
        let mut total_passed = 0usize;
        let mut total_failed = 0usize;
        let mut total_skipped = 0usize;

        for path in &files {
            let content = tokio::fs::read_to_string(path).await?;
            let label = path
                .strip_prefix(dir)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let res = self.run_yaml_str(&label, &content).await;
            if res.failed == 0 {
                files_passed += 1;
            } else {
                files_failed += 1;
            }
            total_passed += res.passed;
            total_failed += res.failed;
            total_skipped += res.skipped;
            suites.push(res);
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        let total_tests = total_passed + total_failed + total_skipped;

        Ok(ConformanceReport {
            summary: SuiteSummary {
                files_executed: suites.len(),
                files_passed,
                files_failed,
                total_tests,
                passed: total_passed,
                failed: total_failed,
                skipped: total_skipped,
                elapsed_ms,
                official_classic_total: OFFICIAL_CLASSIC_YAML_COUNT,
                official_story_total: OFFICIAL_STORY_YAML_COUNT,
                official_total_yaml_files: OFFICIAL_TOTAL_YAML_COUNT,
            },
            suites,
            inventory: compute_default_inventory(),
        })
    }
}

/// Auto-detects whether a YAML document follows the OpenAPI `Story` or classic REST format.
#[must_use]
pub fn detect_suite_format(yaml: &str) -> SuiteFormat {
    if let Ok(docs) = parse_yaml_documents(yaml)
        && docs.len() == 1
        && (docs[0].get("chapters").is_some()
            || docs[0].get("prologues").is_some()
            || docs[0].get("epilogues").is_some())
    {
        return SuiteFormat::Story;
    }
    SuiteFormat::Classic
}

fn collect_yaml_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_yaml_files(&path, out)?;
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && (ext.eq_ignore_ascii_case("yml") || ext.eq_ignore_ascii_case("yaml"))
        {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_detects_story_vs_classic_format() {
        let story = "description: test\nchapters:\n  - path: /\n    method: GET\n";
        assert_eq!(detect_suite_format(story), SuiteFormat::Story);

        let classic = "---\n\"info check\":\n  - do:\n      info: {}\n";
        assert_eq!(detect_suite_format(classic), SuiteFormat::Classic);
    }
}
