//! GA security audit gate:
//! 1. Automated workspace `unsafe` inventory & `// SAFETY:` invariant scanner.
//! 2. Deterministic in-process fuzz smoke harness across all 7 target surfaces.
//! 3. Verification that the isolated `fuzz/` sub-workspace contains all 7 targets.

#![deny(unsafe_code)]

use std::path::PathBuf;

use quorix_conformance::security_audit::{
    DEFAULT_SECURITY_FUZZ_ITERATIONS, DEFAULT_SECURITY_FUZZ_SEED, FUZZ_TARGET_NAMES,
    audit_workspace_unsafe, run_security_fuzz_smoke_all,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root must resolve")
}

#[test]
fn workspace_unsafe_audit_has_zero_violations() {
    let root = workspace_root();
    let report = audit_workspace_unsafe(&root).expect("unsafe audit scan must succeed");

    println!(
        "unsafe_audit: crates={} files={} allow_unsafe_modules={} total_unsafe_items={} documented_unsafe_items={} target_feature_unsafe_fns={} unsafe_extern_blocks={} unauthorized={} undocumented={}",
        report.crate_count,
        report.files_scanned,
        report.allow_unsafe_modules.len(),
        report.total_unsafe_items,
        report.documented_unsafe_items,
        report.target_feature_unsafe_fns,
        report.unsafe_extern_blocks,
        report.unauthorized_allow_modules.len(),
        report.undocumented_unsafe_locations.len(),
    );

    let members = std::fs::read_dir(root.join("crates"))
        .expect("crates/ must be readable")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().join("Cargo.toml").is_file())
        .count();
    assert!(members > 0, "crates/ holds no crate");
    assert_eq!(
        report.crate_count, members,
        "the audit must read every crate of the workspace"
    );
    assert!(
        report.unauthorized_allow_modules.is_empty(),
        "unauthorized #![allow(unsafe_code)] modules found: {:?}",
        report.unauthorized_allow_modules
    );
    assert!(
        report.undocumented_unsafe_locations.is_empty(),
        "undocumented unsafe items found:\n{}",
        report.undocumented_unsafe_locations.join("\n")
    );
    assert!(report.is_clean());
}

#[test]
fn fuzz_subworkspace_defines_all_seven_targets() {
    let root = workspace_root();
    let fuzz_dir = root.join("fuzz");
    let cargo_toml =
        std::fs::read_to_string(fuzz_dir.join("Cargo.toml")).expect("fuzz/Cargo.toml must exist");

    for target in FUZZ_TARGET_NAMES {
        let target_path = fuzz_dir.join("fuzz_targets").join(format!("{target}.rs"));
        assert!(
            target_path.is_file(),
            "missing fuzz target source: {}",
            target_path.display()
        );
        assert!(
            cargo_toml.contains(&format!("name = \"{target}\"")),
            "fuzz/Cargo.toml missing binary entry for {target}"
        );
    }

    let script = root.join("scripts/security/run-ga-security-audit.sh");
    assert!(
        script.is_file(),
        "missing GA security audit script: {}",
        script.display()
    );
}

#[test]
fn in_process_fuzz_smoke_all_seven_targets_are_panic_free() {
    let report =
        run_security_fuzz_smoke_all(DEFAULT_SECURITY_FUZZ_SEED, DEFAULT_SECURITY_FUZZ_ITERATIONS);

    assert_eq!(report.results.len(), FUZZ_TARGET_NAMES.len());
    for res in &report.results {
        println!(
            "fuzz_smoke: target={} iterations={} elapsed_ms={:.2}",
            res.target, res.iterations, res.elapsed_ms
        );
        assert!(res.iterations >= 1_000);
    }
}
