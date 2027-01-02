//! Pure-Rust workspace automation and 25-crate acyclic DAG verification (`cargo xtask`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde::{Deserialize, Serialize};

mod chaos;
mod release_pipeline;

/// Allowed internal dependency edges for all 25 Quorix workspace crates (24 production/conformance plus dev-only `quorix-test-tls`).
///
/// Key architectural invariant: `quorix-agg -> quorix-query` is strictly one-way,
/// and `quorix-search` coordinates above both.
const ALLOWED_DAG: &[(&str, &[&str])] = &[
    ("quorix-test-tls", &[]),
    ("quorix-common", &["quorix-test-tls"]),
    ("quorix-storage", &["quorix-common"]),
    ("quorix-analysis", &["quorix-common"]),
    ("quorix-painless", &["quorix-common"]),
    ("quorix-vector", &["quorix-common", "quorix-storage"]),
    ("quorix-transport", &["quorix-common", "quorix-storage"]),
    (
        "quorix-index",
        &[
            "quorix-common",
            "quorix-storage",
            "quorix-analysis",
            "quorix-vector",
        ],
    ),
    (
        "quorix-raft",
        &["quorix-common", "quorix-storage", "quorix-transport"],
    ),
    (
        "quorix-query",
        &[
            "quorix-common",
            "quorix-analysis",
            "quorix-index",
            "quorix-vector",
            "quorix-painless",
        ],
    ),
    (
        "quorix-agg",
        &[
            "quorix-common",
            "quorix-index",
            "quorix-query",
            "quorix-painless",
        ],
    ),
    (
        "quorix-security",
        &["quorix-common", "quorix-index", "quorix-query"],
    ),
    (
        "quorix-search",
        &[
            "quorix-common",
            "quorix-test-tls",
            "quorix-index",
            "quorix-query",
            "quorix-agg",
            "quorix-vector",
            "quorix-painless",
        ],
    ),
    (
        "quorix-cluster",
        &[
            "quorix-common",
            "quorix-storage",
            "quorix-index",
            "quorix-search",
            "quorix-transport",
            "quorix-raft",
        ],
    ),
    (
        "quorix-sql-ppl",
        &[
            "quorix-common",
            "quorix-index",
            "quorix-query",
            "quorix-agg",
            "quorix-search",
        ],
    ),
    (
        "quorix-ml",
        &[
            "quorix-common",
            "quorix-test-tls",
            "quorix-vector",
            "quorix-search",
        ],
    ),
    (
        "quorix-plugins",
        &[
            "quorix-common",
            "quorix-test-tls",
            "quorix-storage",
            "quorix-index",
            "quorix-search",
            "quorix-raft",
            "quorix-cluster",
            "quorix-security",
            "quorix-sql-ppl",
            "quorix-ml",
        ],
    ),
    ("quorix-http-router", &["quorix-common"]),
    ("quorix-http-codec", &["quorix-common"]),
    ("quorix-http-cat", &["quorix-common", "quorix-http-codec"]),
    (
        "quorix-http-proto",
        &["quorix-common", "quorix-http-router", "quorix-http-codec"],
    ),
    (
        "quorix-engine",
        &[
            "quorix-http-proto",
            "quorix-http-cat",
            "quorix-http-codec",
            "quorix-common",
            "quorix-analysis",
            "quorix-index",
            "quorix-query",
            "quorix-agg",
            "quorix-search",
            "quorix-cluster",
            "quorix-security",
            "quorix-plugins",
        ],
    ),
    (
        "quorix-http",
        &[
            "quorix-engine",
            "quorix-http-proto",
            "quorix-http-cat",
            "quorix-http-codec",
            "quorix-http-router",
            "quorix-common",
            "quorix-test-tls",
            "quorix-analysis",
            "quorix-index",
            "quorix-query",
            "quorix-agg",
            "quorix-search",
            "quorix-cluster",
            "quorix-security",
            "quorix-plugins",
        ],
    ),
    (
        "quorix-cli",
        &[
            "quorix-common",
            "quorix-storage",
            "quorix-index",
            "quorix-search",
            "quorix-transport",
            "quorix-raft",
            "quorix-cluster",
            "quorix-security",
            "quorix-plugins",
            "quorix-http",
        ],
    ),
    (
        "quorix-conformance",
        &[
            "quorix-common",
            "quorix-storage",
            "quorix-transport",
            "quorix-raft",
            "quorix-index",
            "quorix-search",
            "quorix-cluster",
            "quorix-http",
            "quorix-cli",
        ],
    ),
];

#[derive(Debug, Deserialize)]
struct CargoMetadata {
    packages: Vec<MetadataPackage>,
    workspace_members: Vec<String>,
    workspace_root: String,
}

#[derive(Debug, Deserialize)]
struct MetadataPackage {
    id: String,
    name: String,
    dependencies: Vec<MetadataDependency>,
    targets: Vec<MetadataTarget>,
}

#[derive(Debug, Deserialize)]
struct MetadataTarget {
    name: String,
    kind: Vec<String>,
    src_path: String,
}

#[derive(Debug, Deserialize)]
struct MetadataDependency {
    name: String,
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("check-dag") => match run_check_dag() {
            Ok(summary) => {
                println!("{summary}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("DAG verification failed:\n{err}");
                ExitCode::FAILURE
            }
        },
        Some("bench-all") => match run_bench_all() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("bench-all failed: {err}");
                ExitCode::FAILURE
            }
        },
        Some("bench-check") => {
            match parse_bench_check_args(args.collect()).and_then(|opts| run_bench_check(&opts)) {
                Ok(report) => {
                    println!("{report}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("bench-check failed:\n{err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("cluster-chaos") => match chaos::run(args.collect()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("cluster-chaos failed: {err}");
                ExitCode::FAILURE
            }
        },
        Some("verify-release-pipeline") => match release_pipeline::run_verify_release_pipeline() {
            Ok(report) => {
                println!("{report}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("release pipeline verification failed:\n{err}");
                ExitCode::FAILURE
            }
        },
        Some("ci") => match run_ci() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("CI gate failed: {err}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!(
                "Usage: cargo xtask <check-dag | bench-all | bench-check | cluster-chaos | verify-release-pipeline | ci>"
            );
            ExitCode::FAILURE
        }
    }
}

/// Hard per-crate `src/` `.rs` line ceilings (ratchet down after each split step; never raised).
const LINE_CEILINGS: &[(&str, usize)] = &[
    ("quorix-http", 110_000),
    ("quorix-engine", 75_000),
    ("quorix-http-proto", 4_500),
    ("quorix-index", 130_000),
    ("quorix-query", 89_000),
    ("quorix-cli", 76_000),
    ("quorix-plugins", 68_000),
    ("quorix-painless", 65_000),
    ("quorix-agg", 55_000),
    ("quorix-analysis", 46_000),
    ("quorix-common", 40_000),
    ("quorix-search", 38_000),
    ("quorix-conformance", 30_000),
    ("quorix-storage", 28_000),
    ("quorix-sql-ppl", 28_000),
    ("quorix-vector", 21_000),
    ("quorix-http-router", 20_000),
    ("quorix-cluster", 19_000),
    ("quorix-transport", 16_000),
    ("quorix-security", 15_000),
    ("quorix-ml", 14_000),
    ("quorix-raft", 11_000),
    ("quorix-http-codec", 7_000),
    ("quorix-http-cat", 5_000),
    ("quorix-test-tls", 300),
];

fn count_rs_lines(dir: &Path) -> Result<usize, String> {
    let mut total = 0usize;
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|e| format!("failed to read entry in {}: {e}", dir.display()))?
            .path();
        if path.is_dir() {
            total += count_rs_lines(&path)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let bytes =
                fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            total += bytes.iter().filter(|&&b| b == b'\n').count();
        }
    }
    Ok(total)
}

/// Hard non-test line ceiling for `crates/quorix-engine/src/engine.rs` and each file under `engine/`.
const ENGINE_FILE_NON_TEST_CEILING: usize = 2_800;

fn count_non_test_lines(source: &str) -> usize {
    let lines: Vec<&str> = source.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() == "#[cfg(test)]"
            && lines
                .get(i + 1)
                .is_some_and(|next| next.trim().starts_with("mod tests"))
        {
            return i;
        }
    }
    lines.len()
}

fn check_engine_file_ceilings(root: &Path) -> Result<(), String> {
    let src_dir = root.join("crates/quorix-engine/src");
    let mut paths = vec![src_dir.join("engine.rs")];
    let engine_dir = src_dir.join("engine");
    if engine_dir.is_dir() {
        let mut sub: Vec<_> = fs::read_dir(&engine_dir)
            .map_err(|e| format!("failed to read {}: {e}", engine_dir.display()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("failed to read entry in {}: {e}", engine_dir.display()))?
            .into_iter()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()) == Some("rs")
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| !n.ends_with("_tests.rs") && n != "test_helpers.rs")
            })
            .collect();
        sub.sort();
        paths.extend(sub);
    }

    let mut errors = Vec::new();
    for path in paths {
        if !path.is_file() {
            continue;
        }
        let source = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let non_test = count_non_test_lines(&source);
        if non_test > ENGINE_FILE_NON_TEST_CEILING {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            errors.push(format!(
                "engine file `{}` has {non_test} non-test lines, exceeding ceiling {ENGINE_FILE_NON_TEST_CEILING}",
                rel.display()
            ));
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(())
}

fn check_line_ceilings(counts: &BTreeMap<String, usize>) -> Result<Vec<String>, String> {
    let mut errors = Vec::new();
    let mut notes = Vec::new();
    let ceilings: BTreeMap<&str, usize> = LINE_CEILINGS.iter().copied().collect();

    for name in counts.keys() {
        if !ceilings.contains_key(name.as_str()) {
            errors.push(format!("missing line ceiling entry for crate `{name}`"));
        }
    }
    for (&name, &ceiling) in &ceilings {
        let Some(&actual) = counts.get(name) else {
            errors.push(format!("line ceiling entry for missing crate `{name}`"));
            continue;
        };
        if actual > ceiling {
            errors.push(format!(
                "crate `{name}` src has {actual} lines, exceeding ceiling {ceiling} (split instead of raising)"
            ));
        } else if actual * 10 < ceiling * 9 {
            notes.push(format!(
                "note: `{name}` is at {actual} lines (>10% below ceiling {ceiling}); ratchet ceiling down"
            ));
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(notes)
}

fn run_check_dag() -> Result<String, String> {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()
        .map_err(|e| format!("failed to run `cargo metadata`: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "`cargo metadata` exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let metadata: CargoMetadata = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("failed to parse `cargo metadata` JSON: {e}"))?;

    let member_ids: BTreeSet<&str> = metadata
        .workspace_members
        .iter()
        .map(String::as_str)
        .collect();

    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let all_member_names: BTreeSet<String> = metadata
        .packages
        .iter()
        .filter(|pkg| member_ids.contains(pkg.id.as_str()))
        .map(|pkg| pkg.name.clone())
        .collect();

    for pkg in &metadata.packages {
        if !member_ids.contains(pkg.id.as_str()) {
            continue;
        }
        let internal_deps: BTreeSet<String> = pkg
            .dependencies
            .iter()
            .filter(|dep| all_member_names.contains(&dep.name))
            .map(|dep| dep.name.clone())
            .collect();
        graph.insert(pkg.name.clone(), internal_deps);
    }

    let mut summary = validate_workspace_dag(&graph)?;
    let root = Path::new(&metadata.workspace_root);
    check_unscoped_mapping_allowlist(root)?;
    let mut src_counts = BTreeMap::new();
    for name in graph.keys().filter(|n| n.starts_with("quorix-")) {
        src_counts.insert(
            name.clone(),
            count_rs_lines(&root.join("crates").join(name).join("src"))?,
        );
    }
    for note in check_line_ceilings(&src_counts)? {
        summary.push('\n');
        summary.push_str(&note);
    }
    check_engine_file_ceilings(root)?;
    for pkg in &metadata.packages {
        for target in &pkg.targets {
            if member_ids.contains(pkg.id.as_str()) && target.kind.iter().any(|k| k == "test") {
                let source = fs::read_to_string(&target.src_path)
                    .map_err(|e| format!("failed to read {}: {e}", target.src_path))?;
                check_test_program(&pkg.name, &target.name, &source)?;
            }
        }
    }
    Ok(summary)
}

const UNSCOPED_MAPPING_ALLOWLIST: &[&str] = &[
    "by_query.rs",
    "core_handler.rs",
    "derived_overlay.rs",
    "engine/bulk.rs",
    "engine/index_lifecycle.rs",
    "engine/partial_aggs.rs",
    "engine/query_rewrite.rs",
    "engine/replica.rs",
    "engine/search.rs",
    "engine/search_scope.rs",
    "engine/shard.rs",
    "engine/stats.rs",
    "engine/writes.rs",
    "fetch_fields.rs",
    "inner_hits.rs",
    "ltr_sltr.rs",
    "percolate_body.rs",
    "profile.rs",
    "stored_hit_fields.rs",
    "term_vectors.rs",
    "user_scope.rs",
];

fn check_unscoped_mapping_allowlist(root: &Path) -> Result<(), String> {
    let mut violations = Vec::new();
    for crate_name in ["quorix-engine", "quorix-http"] {
        let src_dir = root.join("crates").join(crate_name).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect_rs_files(&src_dir, &mut files)?;
        for path in files {
            let rel = path
                .strip_prefix(&src_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "field_rules.rs" {
                continue;
            }
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            check_unscoped_mapping_source(&rel, &text, &mut violations);
        }
    }
    if violations.is_empty() {
        return Ok(());
    }
    Err(format!(
        "unscoped mapping or field-type helper violations:\n{}",
        violations.join("\n")
    ))
}

fn check_unscoped_mapping_source(rel: &str, text: &str, violations: &mut Vec<String>) {
    if text.contains("unscoped_mapping") && !UNSCOPED_MAPPING_ALLOWLIST.contains(&rel) {
        violations.push(format!("{rel}: unexpected unscoped_mapping access"));
    }
    if text.contains("field_or_flat_leaf_type_for_targets(") && rel != "engine/field_validation.rs"
    {
        violations.push(format!(
            "{rel}: use field_or_flat_leaf_type_for_targets_sec"
        ));
    }
    if text.contains(".field_kind(") && !matches!(rel, "cluster_settings.rs" | "scripts_handler.rs")
    {
        violations.push(format!("{rel}: use field_kind_sec"));
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|e| format!("failed to read entry in {}: {e}", dir.display()))?
            .path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Every test program links the whole engine again, so a crate has one, `tests/it`. Any other
/// must need its own process and say why in its documentation.
fn check_test_program(package: &str, name: &str, source: &str) -> Result<(), String> {
    if name == "it" || source.lines().any(|l| l.starts_with("//! Own program: ")) {
        return Ok(());
    }
    Err(format!(
        "`{package}` has the separate test program `{name}`: make it a module of tests/it/main.rs, \
         or give the reason in a line `//! Own program: ...`"
    ))
}

fn validate_workspace_dag(graph: &BTreeMap<String, BTreeSet<String>>) -> Result<String, String> {
    let mut errors = Vec::new();
    let allowed: BTreeMap<&str, BTreeSet<&str>> = ALLOWED_DAG
        .iter()
        .map(|(crate_name, deps)| (*crate_name, deps.iter().copied().collect()))
        .collect();

    let quorix_crates: BTreeSet<&str> = graph
        .keys()
        .map(String::as_str)
        .filter(|name| name.starts_with("quorix-"))
        .collect();

    if quorix_crates.len() != ALLOWED_DAG.len() {
        errors.push(format!(
            "expected exactly {} `quorix-*` workspace crates, found {}",
            ALLOWED_DAG.len(),
            quorix_crates.len()
        ));
    }

    for &expected in allowed.keys() {
        if !quorix_crates.contains(expected) {
            errors.push(format!("missing expected workspace crate `{expected}`"));
        }
    }

    for &actual in &quorix_crates {
        if !allowed.contains_key(actual) {
            errors.push(format!("unexpected `quorix-*` workspace crate `{actual}`"));
        }
    }

    let mut edge_count = 0usize;
    for (crate_name, deps) in graph {
        if crate_name == "xtask" {
            for dep in deps {
                if dep.starts_with("quorix-") {
                    errors.push(format!(
                        "`xtask` must remain decoupled from production crate `{dep}`"
                    ));
                }
            }
            continue;
        }

        if let Some(allowed_deps) = allowed.get(crate_name.as_str()) {
            for dep in deps {
                if dep == crate_name {
                    errors.push(format!("self-dependency in `{crate_name}`"));
                    continue;
                }
                if dep == "xtask" {
                    errors.push(format!(
                        "production crate `{crate_name}` must not depend on `xtask`"
                    ));
                    continue;
                }
                if !allowed_deps.contains(dep.as_str()) {
                    errors.push(format!(
                        "disallowed workspace dependency edge: `{crate_name}` -> `{dep}`"
                    ));
                } else {
                    edge_count += 1;
                }
            }
        }
    }

    if let Err(cycle_msg) = verify_acyclic(graph) {
        errors.push(cycle_msg);
    }

    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }

    Ok(format!(
        "DAG verified: {} `quorix-*` crates, {} internal edges, 0 cycles, 0 forbidden edges.",
        quorix_crates.len(),
        edge_count
    ))
}

fn verify_acyclic(graph: &BTreeMap<String, BTreeSet<String>>) -> Result<(), String> {
    let mut in_degree: BTreeMap<&str, usize> =
        graph.keys().map(|name| (name.as_str(), 0)).collect();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

    for (node, deps) in graph {
        for dep in deps {
            if graph.contains_key(dep) {
                *in_degree.entry(node.as_str()).or_insert(0) += 1;
                dependents
                    .entry(dep.as_str())
                    .or_default()
                    .push(node.as_str());
            }
        }
    }

    let mut queue: VecDeque<&str> = in_degree
        .iter()
        .filter_map(|(&node, &deg)| (deg == 0).then_some(node))
        .collect();

    let mut visited = 0usize;
    while let Some(node) = queue.pop_front() {
        visited += 1;
        if let Some(children) = dependents.get(node) {
            for &child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        queue.push_back(child);
                    }
                }
            }
        }
    }

    if visited != graph.len() {
        let cyclic: Vec<&str> = in_degree
            .into_iter()
            .filter_map(|(node, deg)| (deg > 0).then_some(node))
            .collect();
        return Err(format!(
            "dependency cycle detected among workspace crates: {}",
            cyclic.join(", ")
        ));
    }

    Ok(())
}

const LOCKED_BENCHES: &[(&str, &str)] = &[
    ("quorix-storage", "wal_group_commit"),
    ("quorix-index", "dwpt_indexing"),
    ("quorix-index", "simd_bp128_decode"),
    ("quorix-query", "bm25_scoring"),
    ("quorix-http", "dfa_routing"),
];

const DEFAULT_BENCH_THRESHOLD_PCT: f64 = 5.0;
const DEFAULT_CRITERION_DIR: &str = "target/criterion";
const DEFAULT_BASELINE_PATH: &str = "benches/baseline.json";

#[derive(Debug, Clone, PartialEq)]
struct BenchCheckOptions {
    record: bool,
    threshold_pct: f64,
    criterion_dir: PathBuf,
    baseline_path: PathBuf,
}

#[derive(Debug, Deserialize)]
struct CriterionEstimateFile {
    median: CriterionPointEstimate,
}

#[derive(Debug, Deserialize)]
struct CriterionPointEstimate {
    point_estimate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct BenchBaseline {
    threshold_pct: f64,
    benchmarks: BTreeMap<String, f64>,
}

fn parse_bench_check_args(args: Vec<String>) -> Result<BenchCheckOptions, String> {
    let mut record = false;
    let mut threshold_pct = DEFAULT_BENCH_THRESHOLD_PCT;
    let mut criterion_dir = PathBuf::from(DEFAULT_CRITERION_DIR);
    let mut baseline_path = PathBuf::from(DEFAULT_BASELINE_PATH);

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--record" => record = true,
            "--threshold" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value after `--threshold`".to_owned())?;
                threshold_pct = raw
                    .parse::<f64>()
                    .map_err(|e| format!("invalid `--threshold` value `{raw}`: {e}"))?;
                if !threshold_pct.is_finite() || threshold_pct < 0.0 {
                    return Err(format!(
                        "`--threshold` must be a finite non-negative percentage, got `{raw}`"
                    ));
                }
            }
            "--criterion-dir" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value after `--criterion-dir`".to_owned())?;
                criterion_dir = PathBuf::from(raw);
            }
            "--baseline" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value after `--baseline`".to_owned())?;
                baseline_path = PathBuf::from(raw);
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` (expected --record, --threshold <pct>, --criterion-dir <dir>, --baseline <path>)"
                ));
            }
        }
    }

    Ok(BenchCheckOptions {
        record,
        threshold_pct,
        criterion_dir,
        baseline_path,
    })
}

fn run_bench_all() -> Result<(), String> {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    for &(pkg, bench) in LOCKED_BENCHES {
        println!(">>> cargo bench -p {pkg} --bench {bench}");
        let status = Command::new(&cargo)
            .args(["bench", "-p", pkg, "--bench", bench])
            .status()
            .map_err(|e| format!("failed to run `cargo bench -p {pkg} --bench {bench}`: {e}"))?;
        if !status.success() {
            return Err(format!(
                "`cargo bench -p {pkg} --bench {bench}` failed with status {status}"
            ));
        }
    }
    Ok(())
}

fn collect_criterion_estimates(criterion_dir: &Path) -> Result<BTreeMap<String, f64>, String> {
    let mut results = BTreeMap::new();
    collect_criterion_estimates_recursive(criterion_dir, criterion_dir, &mut results)?;
    Ok(results)
}

fn collect_criterion_estimates_recursive(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory `{}`: {e}", dir.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| format!("failed to read entry inside `{}`: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_criterion_estimates_recursive(root, &path, out)?;
        } else if path.file_name().and_then(|s| s.to_str()) == Some("estimates.json")
            && path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                == Some("new")
        {
            let bench_dir = path
                .parent()
                .and_then(Path::parent)
                .ok_or_else(|| format!("unexpected estimate path `{}`", path.display()))?;
            let rel = bench_dir
                .strip_prefix(root)
                .map_err(|e| format!("failed to strip prefix for `{}`: {e}", path.display()))?;
            let name = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            let raw =
                fs::read(&path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
            let parsed: CriterionEstimateFile = serde_json::from_slice(&raw)
                .map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
            let value = parsed.median.point_estimate;
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "invalid median point_estimate `{value}` in `{}`",
                    path.display()
                ));
            }
            out.insert(name, value);
        }
    }
    Ok(())
}

fn evaluate_benchmarks(
    baseline: &BTreeMap<String, f64>,
    current: &BTreeMap<String, f64>,
    threshold_pct: f64,
) -> Result<String, String> {
    let mut lines = vec![
        "| Benchmark | Baseline (ns) | Current (ns) | Delta % | Status |".to_owned(),
        "| --- | ---: | ---: | ---: | --- |".to_owned(),
    ];
    let mut failures = Vec::new();

    for (name, &base_ns) in baseline {
        if !base_ns.is_finite() || base_ns <= 0.0 {
            failures.push(format!(
                "{name}: invalid baseline value {base_ns} ns (must be > 0)"
            ));
            continue;
        }
        match current.get(name) {
            None => {
                lines.push(format!(
                    "| `{name}` | {base_ns:.2} | MISSING | N/A | FAIL |"
                ));
                failures.push(format!("{name}: missing from current Criterion results"));
            }
            Some(&curr_ns) => {
                let delta_pct = ((curr_ns - base_ns) / base_ns) * 100.0;
                let regressed = delta_pct > threshold_pct;
                let status = if regressed { "FAIL" } else { "PASS" };
                lines.push(format!(
                    "| `{name}` | {base_ns:.2} | {curr_ns:.2} | {delta_pct:+.2}% | {status} |"
                ));
                if regressed {
                    failures.push(format!(
                        "{name}: regressed by {delta_pct:+.2}% (threshold: +{threshold_pct:.2}%)"
                    ));
                }
            }
        }
    }

    let table = lines.join("\n");
    if !failures.is_empty() {
        return Err(format!(
            "{table}\n\nRegressions/missing:\n- {}",
            failures.join("\n- ")
        ));
    }
    Ok(table)
}

fn run_bench_check(opts: &BenchCheckOptions) -> Result<String, String> {
    let current = collect_criterion_estimates(&opts.criterion_dir)?;
    if current.is_empty() {
        return Err(format!(
            "no `**/new/estimates.json` files found under `{}`",
            opts.criterion_dir.display()
        ));
    }

    if opts.record {
        let baseline = BenchBaseline {
            threshold_pct: opts.threshold_pct,
            benchmarks: current.clone(),
        };
        if let Some(parent) = opts.baseline_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create `{}`: {e}", parent.display()))?;
        }
        let mut json = serde_json::to_string_pretty(&baseline)
            .map_err(|e| format!("failed to serialize baseline JSON: {e}"))?;
        json.push('\n');
        fs::write(&opts.baseline_path, json)
            .map_err(|e| format!("failed to write `{}`: {e}", opts.baseline_path.display()))?;
        let table = evaluate_benchmarks(&current, &current, opts.threshold_pct)?;
        return Ok(format!(
            "Recorded {} benchmark baselines to `{}`.\n\n{table}",
            current.len(),
            opts.baseline_path.display()
        ));
    }

    let raw = fs::read(&opts.baseline_path).map_err(|e| {
        format!(
            "failed to read baseline `{}`: {e}",
            opts.baseline_path.display()
        )
    })?;
    let baseline: BenchBaseline = serde_json::from_slice(&raw).map_err(|e| {
        format!(
            "failed to parse baseline `{}`: {e}",
            opts.baseline_path.display()
        )
    })?;
    evaluate_benchmarks(&baseline.benchmarks, &current, opts.threshold_pct)
}

fn run_ci() -> Result<(), String> {
    println!("{}", run_check_dag()?);

    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let checks: &[&[&str]] = &[
        &["fmt", "--all", "--", "--check"],
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        &["nextest", "run", "--workspace", "--tests"],
        &["deny", "check"],
    ];

    for cmd_args in checks {
        println!(">>> cargo {}", cmd_args.join(" "));
        let status = Command::new(&cargo)
            .args(*cmd_args)
            .status()
            .map_err(|e| format!("failed to run `cargo {}`: {e}", cmd_args.join(" ")))?;
        if !status.success() {
            return Err(format!(
                "`cargo {}` failed with status {status}",
                cmd_args.join(" ")
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical_graph() -> BTreeMap<String, BTreeSet<String>> {
        let mut graph = BTreeMap::new();
        for (crate_name, deps) in ALLOWED_DAG {
            graph.insert(
                (*crate_name).to_owned(),
                deps.iter().map(|d| (*d).to_owned()).collect(),
            );
        }
        graph.insert("xtask".to_owned(), BTreeSet::new());
        graph
    }

    #[test]
    fn canonical_24_crate_dag_passes() {
        let res = validate_workspace_dag(&canonical_graph());
        assert!(res.is_ok(), "unexpected error: {res:?}");
    }

    #[test]
    fn line_ceiling_blocks_growth() {
        let mut counts = BTreeMap::new();
        for &(name, ceiling) in LINE_CEILINGS {
            counts.insert(name.to_owned(), ceiling);
        }
        assert!(check_line_ceilings(&counts).is_ok());
        counts.insert("quorix-http-cat".to_owned(), 5_001);
        let err = check_line_ceilings(&counts).expect_err("exceeding ceiling must fail");
        assert!(err.contains("quorix-http-cat"), "{err}");
    }

    #[test]
    fn engine_non_test_line_count_stops_at_cfg_test_mod() {
        let src = "fn a() {}\nfn b() {}\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n";
        assert_eq!(count_non_test_lines(src), 2);
        let no_tests = "fn a() {}\nfn b() {}\nfn c() {}\n";
        assert_eq!(count_non_test_lines(no_tests), 3);
    }

    #[test]
    fn separate_test_program_needs_a_reason() {
        assert!(check_test_program("quorix-http", "it", "mod routes;").is_ok());
        let reason = "//! Own program: it replaces the allocator.\n";
        assert!(check_test_program("quorix-http", "zero_alloc", reason).is_ok());
        let err = check_test_program("quorix-http", "routes", "//! Routes.\n")
            .expect_err("a second program without a reason");
        assert!(err.contains("tests/it/main.rs"), "{err}");
    }

    #[test]
    fn illegal_query_to_agg_edge_fails() {
        let mut graph = canonical_graph();
        graph
            .get_mut("quorix-query")
            .expect("quorix-query must exist")
            .insert("quorix-agg".to_owned());
        let err = validate_workspace_dag(&graph).expect_err("illegal edge must fail");
        assert!(
            err.contains("disallowed workspace dependency edge: `quorix-query` -> `quorix-agg`")
        );
        assert!(err.contains("cycle detected"));
    }

    #[test]
    fn cycle_without_query_agg_still_fails() {
        let mut graph = canonical_graph();
        graph
            .get_mut("quorix-common")
            .expect("quorix-common must exist")
            .insert("quorix-storage".to_owned());
        let err = validate_workspace_dag(&graph).expect_err("cycle must fail");
        assert!(err.contains("cycle detected"));
    }

    #[test]
    fn production_crate_depending_on_xtask_fails() {
        let mut graph = canonical_graph();
        graph
            .get_mut("quorix-cli")
            .expect("quorix-cli must exist")
            .insert("xtask".to_owned());
        let err = validate_workspace_dag(&graph).expect_err("xtask dep must fail");
        assert!(err.contains("must not depend on `xtask`"));
    }

    #[test]
    fn bench_check_at_threshold_boundary_passes() {
        let baseline = BTreeMap::from([("bm25".to_owned(), 100.0)]);
        let current = BTreeMap::from([("bm25".to_owned(), 105.0)]);
        let table = evaluate_benchmarks(&baseline, &current, 5.0).expect("5.0% should pass");
        assert!(table.contains("+5.00%"));
        assert!(table.contains("| PASS |"));
    }

    #[test]
    fn bench_check_regression_above_threshold_fails_with_exact_name_and_pct() {
        let baseline = BTreeMap::from([("lucene10_bm25_scoring/score".to_owned(), 1000.0)]);
        let current = BTreeMap::from([("lucene10_bm25_scoring/score".to_owned(), 1051.0)]);
        let err = evaluate_benchmarks(&baseline, &current, 5.0).expect_err("5.1% must fail");
        assert!(err.contains("lucene10_bm25_scoring/score"));
        assert!(err.contains("+5.10%"));
        assert!(err.contains("| FAIL |"));
    }

    #[test]
    fn bench_check_improvement_passes() {
        let baseline = BTreeMap::from([("simd_bp128_decode/bw".to_owned(), 200.0)]);
        let current = BTreeMap::from([("simd_bp128_decode/bw".to_owned(), 180.0)]);
        let table = evaluate_benchmarks(&baseline, &current, 5.0).expect("-10% should pass");
        assert!(table.contains("-10.00%"));
        assert!(table.contains("| PASS |"));
    }

    #[test]
    fn bench_check_missing_benchmark_fails() {
        let baseline = BTreeMap::from([
            ("wal_group_commit/frame".to_owned(), 100.0),
            ("priority_dfa_routing/mixed".to_owned(), 50.0),
        ]);
        let current = BTreeMap::from([("wal_group_commit/frame".to_owned(), 100.0)]);
        let err = evaluate_benchmarks(&baseline, &current, 5.0).expect_err("missing must fail");
        assert!(err.contains("priority_dfa_routing/mixed"));
        assert!(err.contains("MISSING"));
    }

    #[test]
    fn unscoped_mapping_check_enforces_engine_and_http_allowlists() {
        let mut v = Vec::new();
        check_unscoped_mapping_source("engine/search.rs", "x.unscoped_mapping()", &mut v);
        assert!(v.is_empty());
        check_unscoped_mapping_source("new_handler.rs", "x.unscoped_mapping()", &mut v);
        check_unscoped_mapping_source(
            "engine/search.rs",
            "field_or_flat_leaf_type_for_targets(a)",
            &mut v,
        );
        check_unscoped_mapping_source(
            "engine/field_validation.rs",
            "field_or_flat_leaf_type_for_targets(a)",
            &mut v,
        );
        assert_eq!(v.len(), 2, "{v:?}");
    }
}
