//! Validation for the release PGO + LLVM BOLT pipeline (`cargo xtask verify-release-pipeline`).
//!
//! Checks the release scripts, workflow trigger/structure, macOS JIT entitlement plist,
//! portability output parsers, and runs a live portability audit against a locally built
//! `quorix` binary when one is present.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const ENTITLEMENTS_REL_PATH: &str = "config/entitlements/quorix-macos.entitlements";
const WORKFLOW_REL_PATH: &str = ".github/workflows/release-pgo-bolt.yml";
const MAX_GLIBC: (u32, u32) = (2, 28);

const RELEASE_SCRIPTS: &[(&str, &[&str])] = &[
    (
        "scripts/release/build-pgo-bolt.sh",
        &[
            "set -euo pipefail",
            "instrument",
            "train",
            "pgo-optimize",
            "llvm-bolt",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-apple-darwin",
            "-C target-cpu=x86-64-v2",
            "JEMALLOC_SYS_WITH_LG_PAGE=16",
            "codesign",
            "config/entitlements/quorix-macos.entitlements",
            "cargo pgo instrument build",
            "cargo pgo optimize build",
            "cargo pgo bolt build --with-pgo",
            "cargo pgo bolt optimize --with-pgo",
            "SOURCE_DATE_EPOCH",
            "--locked",
            "verify-portability.sh",
        ],
    ),
    (
        "scripts/release/pgo-training-workload.sh",
        &[
            "set -euo pipefail",
            "big5",
            "http_logs",
            "vectorsearch",
            "knn",
            "script_score",
            "LLVM_PROFILE_FILE",
            "SIGTERM",
            "QUORIX_TRAIN_DOCS",
        ],
    ),
    (
        "scripts/release/verify-portability.sh",
        &[
            "set -euo pipefail",
            "ldd",
            "objdump -T",
            "GLIBC_2.28",
            "zmm",
            "otool -L",
            "codesign -d --entitlements -",
            "com.apple.security.cs.allow-jit",
            "statically linked",
        ],
    ),
    (
        "scripts/release/README.md",
        &[
            "scripts/release/build-pgo-bolt.sh",
            "scripts/release/pgo-training-workload.sh",
            "scripts/release/verify-portability.sh",
            "cargo xtask verify-release-pipeline",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-apple-darwin",
            "manylinux_2_28",
            "SHA-256",
        ],
    ),
];

/// Verifies entitlements XML grants `com.apple.security.cs.allow-jit` as `<true/>`.
pub fn validate_entitlements_xml(xml: &str) -> Result<(), String> {
    let trimmed = xml.trim();
    if !trimmed.starts_with("<?xml") {
        return Err("entitlements plist must start with an XML declaration".to_owned());
    }
    if !trimmed.contains("<plist") || !trimmed.contains("</plist>") {
        return Err("entitlements file is missing a plist root element".to_owned());
    }
    if !trimmed.contains("<dict>") || !trimmed.contains("</dict>") {
        return Err("entitlements file is missing a dictionary".to_owned());
    }
    let key = "<key>com.apple.security.cs.allow-jit</key>";
    let count = trimmed.matches(key).count();
    if count != 1 {
        return Err(format!(
            "entitlements must contain exactly one `com.apple.security.cs.allow-jit` key, found {count}"
        ));
    }
    let Some(key_pos) = trimmed.find(key) else {
        return Err("missing `com.apple.security.cs.allow-jit` key".to_owned());
    };
    let after_key = trimmed[key_pos + key.len()..].trim_start();
    if !(after_key.starts_with("<true/>") || after_key.starts_with("<true />")) {
        return Err("`com.apple.security.cs.allow-jit` must be set to <true/>".to_owned());
    }
    if trimmed.contains("<false/>") || trimmed.contains("<false />") {
        return Err("entitlements must not contain false values".to_owned());
    }
    Ok(())
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => {
                let prev_is_space = idx == 0
                    || line[..idx]
                        .chars()
                        .next_back()
                        .is_some_and(char::is_whitespace);
                if prev_is_space {
                    return &line[..idx];
                }
            }
            _ => {}
        }
    }
    line
}

/// Validates the release workflow structure without external YAML dependencies.
pub fn validate_release_workflow_yaml(content: &str) -> Result<(), String> {
    let mut saw_name = false;
    let mut saw_jobs = false;
    let mut saw_workflow_dispatch = false;
    let mut in_on_block = false;
    let mut trigger_keys = Vec::new();

    for (line_no, raw) in content.lines().enumerate() {
        let no_comment = strip_yaml_comment(raw).trim_end_matches('\r');
        if no_comment.trim().is_empty() {
            continue;
        }
        let leading = no_comment.len() - no_comment.trim_start_matches([' ', '\t']).len();
        let prefix = &no_comment[..leading];
        if prefix.contains('\t') {
            return Err(format!(
                "workflow line {} uses tabs for indentation",
                line_no + 1
            ));
        }
        let trimmed = no_comment.trim();

        if leading == 0 {
            in_on_block = false;
            if trimmed == "name:" || trimmed.starts_with("name: ") {
                saw_name = true;
            } else if trimmed == "jobs:" {
                saw_jobs = true;
            } else if trimmed == "on:" {
                in_on_block = true;
            } else if trimmed.starts_with("on:") {
                return Err(format!(
                    "workflow line {} must use block `on:` with `workflow_dispatch` only",
                    line_no + 1
                ));
            }
        } else if in_on_block && leading == 2 {
            if let Some(key) = trimmed.strip_suffix(':') {
                trigger_keys.push(key.trim().to_owned());
            } else if let Some((key, _)) = trimmed.split_once(':') {
                trigger_keys.push(key.trim().to_owned());
            }
            if trimmed.starts_with("workflow_dispatch:") {
                saw_workflow_dispatch = true;
            }
        }
    }

    if !saw_name {
        return Err("workflow is missing top-level `name:`".to_owned());
    }
    if !saw_jobs {
        return Err("workflow is missing top-level `jobs:`".to_owned());
    }
    if !saw_workflow_dispatch {
        return Err("workflow must define `on: workflow_dispatch:`".to_owned());
    }
    let disallowed: Vec<&str> = trigger_keys
        .iter()
        .map(String::as_str)
        .filter(|key| *key != "workflow_dispatch" && *key != "workflow_call")
        .collect();
    if !disallowed.is_empty() {
        return Err(format!(
            "workflow `on:` triggers must be workflow_dispatch only (plus workflow_call); found: {}",
            disallowed.join(", ")
        ));
    }

    let required_tokens = [
        "workflow_dispatch:",
        "matrix:",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "aarch64-apple-darwin",
        "manylinux_2_28",
        "scripts/release/build-pgo-bolt.sh",
        "scripts/release/verify-portability.sh",
        "cargo xtask verify-release-pipeline",
        "cargo-pgo",
        "llvm-tools-preview",
        "llvm-bolt",
        "actions/upload-artifact@",
        "sha256",
    ];
    for token in required_tokens {
        if !content.contains(token) {
            return Err(format!("workflow is missing required content `{token}`"));
        }
    }
    for forbidden in ["pull_request:", "push:", "schedule:"] {
        // Only check non-comment lines so policy comments remain allowed.
        for (line_no, raw) in content.lines().enumerate() {
            let stripped = strip_yaml_comment(raw);
            if stripped.trim_start().starts_with(forbidden) {
                return Err(format!(
                    "workflow line {} contains disallowed automatic trigger `{forbidden}`",
                    line_no + 1
                ));
            }
        }
    }
    Ok(())
}

/// Parses `ldd` output into shared-library basenames.
pub fn parse_ldd_libraries(output: &str) -> Result<Vec<String>, String> {
    let mut libs = Vec::new();
    for raw in output.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("not a dynamic executable")
            || lower.contains("statically linked")
            || lower.contains("not a valid dynamic program")
        {
            return Err(format!(
                "expected a dynamic executable, ldd reported: {line}"
            ));
        }
        if line.contains("not found") {
            return Err(format!("unresolved shared library dependency: {line}"));
        }
        if line.starts_with("ldd:") {
            return Err(format!("ldd reported an error: {line}"));
        }
        let Some(token) = line.split_whitespace().next() else {
            continue;
        };
        let base = token.rsplit('/').next().unwrap_or(token);
        libs.push(base.to_owned());
    }
    if libs.is_empty() {
        return Err("ldd output contained no shared library lines".to_owned());
    }
    Ok(libs)
}

/// Validates glibc `ldd` output allows only the approved system libraries.
pub fn validate_glibc_ldd_output(output: &str) -> Result<Vec<String>, String> {
    let libs = parse_ldd_libraries(output)?;
    let mut saw_libc = false;
    for lib in &libs {
        if lib == "libc.so.6" {
            saw_libc = true;
        }
        let allowed = matches!(
            lib.as_str(),
            "libc.so.6" | "libm.so.6" | "libdl.so.2" | "libpthread.so.0" | "linux-vdso.so.1"
        ) || lib.starts_with("ld-linux");
        if !allowed {
            return Err(format!("unexpected glibc shared library dependency: {lib}"));
        }
    }
    if !saw_libc {
        return Err("ldd output did not list libc.so.6".to_owned());
    }
    Ok(libs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct GlibcVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl GlibcVersion {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut parts = spec.split('.');
        let major = parts
            .next()
            .ok_or_else(|| format!("missing GLIBC major version in `{spec}`"))?
            .parse::<u32>()
            .map_err(|e| format!("invalid GLIBC major version in `{spec}`: {e}"))?;
        let minor = parts
            .next()
            .ok_or_else(|| format!("missing GLIBC minor version in `{spec}`"))?
            .parse::<u32>()
            .map_err(|e| format!("invalid GLIBC minor version in `{spec}`: {e}"))?;
        let patch = match parts.next() {
            Some(raw) => raw
                .parse::<u32>()
                .map_err(|e| format!("invalid GLIBC patch version in `{spec}`: {e}"))?,
            None => 0,
        };
        if parts.next().is_some() {
            return Err(format!(
                "invalid GLIBC version with too many components `{spec}`"
            ));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

/// Extracts every `GLIBC_x.y[.z]` symbol version from `objdump -T` output.
pub fn parse_glibc_versions(objdump_t_output: &str) -> Result<Vec<GlibcVersion>, String> {
    let mut versions = BTreeSet::new();
    let mut search_from = 0usize;
    while let Some(rel) = objdump_t_output[search_from..].find("GLIBC_") {
        let start = search_from + rel + "GLIBC_".len();
        let rest = &objdump_t_output[start..];
        let numeric_len = rest
            .char_indices()
            .take_while(|(_, ch)| ch.is_ascii_digit() || *ch == '.')
            .map(|(idx, ch)| idx + ch.len_utf8())
            .last()
            .unwrap_or(0);
        if numeric_len == 0 {
            let ident: String = rest
                .chars()
                .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_')
                .collect();
            return Err(format!(
                "unsupported GLIBC symbol version `GLIBC_{ident}` (only numeric <= GLIBC_2.28 allowed)"
            ));
        }
        let spec = &rest[..numeric_len];
        versions.insert(GlibcVersion::parse(spec)?);
        search_from = start + numeric_len;
    }
    if versions.is_empty() {
        return Err("objdump -T output contained no GLIBC_* symbol versions".to_owned());
    }
    Ok(versions.into_iter().collect())
}

/// Validates all GLIBC symbol versions are <= the expected max (default `GLIBC_2.28`).
pub fn validate_glibc_versions(
    objdump_t_output: &str,
    expected_major: u32,
    expected_minor: u32,
) -> Result<String, String> {
    if objdump_t_output.contains("GLIBC_PRIVATE") || objdump_t_output.contains("GLIBC_ABI_") {
        return Err("found disallowed GLIBC_PRIVATE/GLIBC_ABI symbol version".to_owned());
    }
    let versions = parse_glibc_versions(objdump_t_output)?;
    let limit = (expected_major, expected_minor, 0);
    let max = versions
        .iter()
        .max()
        .copied()
        .ok_or_else(|| "objdump -T output contained no GLIBC_* symbol versions".to_owned())?;
    if (max.major, max.minor, max.patch) > limit {
        return Err(format!(
            "glibc symbol version GLIBC_{}.{} exceeds allowed GLIBC_{}.{}",
            max.major, max.minor, expected_major, expected_minor
        ));
    }
    Ok(format!("GLIBC_{}.{}", max.major, max.minor))
}

/// Validates Linux musl `file` output confirms static linking.
pub fn validate_static_file_output(output: &str) -> Result<(), String> {
    let lower = output.to_ascii_lowercase();
    if lower.contains("dynamically linked") {
        return Err(format!("musl binary is dynamically linked: {output}"));
    }
    if !lower.contains("statically linked") && !lower.contains("static-pie linked") {
        return Err(format!("musl binary is not statically linked: {output}"));
    }
    Ok(())
}

/// Validates Linux musl `ldd` output confirms no dynamic dependencies.
pub fn validate_static_ldd_output(output: &str) -> Result<(), String> {
    let lower = output.to_ascii_lowercase();
    if output.contains("=>") || lower.contains("libc.so.6") {
        return Err(format!(
            "ldd reported dynamic dependencies for static musl binary: {output}"
        ));
    }
    if lower.contains("not a dynamic executable")
        || lower.contains("statically linked")
        || lower.contains("not a valid dynamic program")
        || lower.contains("not a dynamic")
    {
        return Ok(());
    }
    if output.trim().is_empty() {
        return Ok(());
    }
    Err(format!("ldd did not confirm a static executable: {output}"))
}

fn parse_objdump_symbol_heading(line: &str) -> Option<String> {
    let (addr, rest) = line.split_once(" <")?;
    if addr.is_empty() || !addr.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return None;
    }
    let symbol = rest.strip_suffix(">:")?;
    Some(symbol.to_owned())
}

fn contains_zmm_register(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = lower[start..].find("zmm") {
        let idx = start + pos;
        if bytes.get(idx + 3).is_some_and(|byte| byte.is_ascii_digit()) {
            return true;
        }
        start = idx + 3;
    }
    false
}

fn symbol_is_guarded_avx512(symbol: &str) -> bool {
    let lower = symbol.to_ascii_lowercase();
    lower.contains("avx512")
        || lower.contains("avx_512")
        || lower.contains("x86::v4")
        || lower.contains("x86_64::v4")
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Avx512Audit {
    current_symbol: String,
    guarded_zmm: usize,
    unguarded: Vec<String>,
}

impl Avx512Audit {
    pub fn observe_line(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(symbol) = parse_objdump_symbol_heading(trimmed) {
            self.current_symbol = symbol;
            return;
        }
        if contains_zmm_register(trimmed) {
            if symbol_is_guarded_avx512(&self.current_symbol) {
                self.guarded_zmm += 1;
            } else {
                self.unguarded
                    .push(format!("<{}>: {}", self.current_symbol, trimmed));
            }
        }
    }

    pub fn finish(self) -> Result<usize, String> {
        if self.unguarded.is_empty() {
            Ok(self.guarded_zmm)
        } else {
            let sample: Vec<&str> = self.unguarded.iter().take(5).map(String::as_str).collect();
            Err(format!(
                "detected {} unguarded AVX-512 (zmm) instruction(s) in x86-64-v2 baseline build: {}",
                self.unguarded.len(),
                sample.join("; ")
            ))
        }
    }
}

/// Validates `objdump -d` disassembly has no unguarded static AVX-512 (`zmm`) instructions.
#[cfg(test)]
pub fn validate_avx512_disassembly(disasm: &str) -> Result<usize, String> {
    let mut audit = Avx512Audit::default();
    for line in disasm.lines() {
        audit.observe_line(line);
    }
    audit.finish()
}

/// Parses `otool -L` output into dylib paths.
pub fn parse_otool_libraries(output: &str) -> Result<Vec<String>, String> {
    let mut libs = Vec::new();
    for raw in output.lines() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        // Mach-O header line (binary path, usually ending in ':') has no indentation.
        if !line.starts_with(char::is_whitespace) {
            continue;
        }
        let trimmed = line.trim();
        let Some(token) = trimmed.split_whitespace().next() else {
            continue;
        };
        libs.push(token.to_owned());
    }
    if libs.is_empty() {
        return Err("otool -L output contained no dylib lines".to_owned());
    }
    Ok(libs)
}

/// Validates macOS `otool -L` output links only libSystem and standard Apple frameworks.
pub fn validate_macos_otool_output(output: &str) -> Result<Vec<String>, String> {
    let libs = parse_otool_libraries(output)?;
    let mut saw_libsystem = false;
    for lib in &libs {
        if lib == "/usr/lib/libSystem.B.dylib" {
            saw_libsystem = true;
            continue;
        }
        if lib.starts_with("/System/Library/Frameworks/") {
            continue;
        }
        return Err(format!("unexpected macOS dylib dependency: {lib}"));
    }
    if !saw_libsystem {
        return Err("otool -L output did not list /usr/lib/libSystem.B.dylib".to_owned());
    }
    Ok(libs)
}

/// Validates `codesign -d --entitlements -` output grants allow-jit as true.
pub fn validate_codesign_entitlements_output(output: &str) -> Result<(), String> {
    let key = "<key>com.apple.security.cs.allow-jit</key>";
    if !output.contains("com.apple.security.cs.allow-jit") {
        return Err("code signature is missing com.apple.security.cs.allow-jit".to_owned());
    }
    let Some(pos) = output.find(key) else {
        return Err(
            "codesign entitlements output lacks an XML key for com.apple.security.cs.allow-jit"
                .to_owned(),
        );
    };
    let after = output[pos + key.len()..].trim_start();
    if after.starts_with("<true/>") || after.starts_with("<true />") {
        Ok(())
    } else {
        Err("com.apple.security.cs.allow-jit entitlement is not granted (true)".to_owned())
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

fn read_repo_file(root: &Path, rel: &str) -> Result<String, String> {
    let path = root.join(rel);
    fs::read_to_string(&path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))
}

pub fn validate_release_repo(root: &Path) -> Result<Vec<String>, String> {
    let mut checked = Vec::new();
    for (rel_path, required_tokens) in RELEASE_SCRIPTS {
        let content = read_repo_file(root, rel_path)?;
        for token in *required_tokens {
            if !content.contains(token) {
                return Err(format!(
                    "`{rel_path}` is missing required content `{token}`"
                ));
            }
        }
        if rel_path.ends_with(".sh") && !content.starts_with("#!/usr/bin/env bash") {
            return Err(format!(
                "`{rel_path}` must start with `#!/usr/bin/env bash`"
            ));
        }
        #[cfg(unix)]
        if rel_path.ends_with(".sh") {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(root.join(rel_path))
                .map_err(|e| format!("failed to stat `{rel_path}`: {e}"))?
                .permissions()
                .mode();
            if mode & 0o111 == 0 {
                return Err(format!("`{rel_path}` must be executable (chmod +x)"));
            }
        }
        checked.push((*rel_path).to_owned());
    }

    let entitlements = read_repo_file(root, ENTITLEMENTS_REL_PATH)?;
    validate_entitlements_xml(&entitlements)
        .map_err(|e| format!("`{ENTITLEMENTS_REL_PATH}`: {e}"))?;
    checked.push(ENTITLEMENTS_REL_PATH.to_owned());

    let workflow = read_repo_file(root, WORKFLOW_REL_PATH)?;
    validate_release_workflow_yaml(&workflow).map_err(|e| format!("`{WORKFLOW_REL_PATH}`: {e}"))?;
    checked.push(WORKFLOW_REL_PATH.to_owned());

    Ok(checked)
}

fn check_shell_syntax(root: &Path) -> Result<(), String> {
    for (rel_path, _) in RELEASE_SCRIPTS {
        if !rel_path.ends_with(".sh") {
            continue;
        }
        let output = Command::new("bash")
            .arg("-n")
            .arg(root.join(rel_path))
            .output()
            .map_err(|e| format!("failed to invoke `bash -n {rel_path}`: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "`bash -n {rel_path}` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
    }
    Ok(())
}

fn host_release_target() -> &'static str {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else if cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "musl"
    )) {
        "x86_64-unknown-linux-musl"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "x86_64-unknown-linux-gnu"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "aarch64-unknown-linux-gnu"
    } else {
        "unknown"
    }
}

fn find_local_quorix(root: &Path, host: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(path) = env::var("QUORIX_RELEASE_BINARY")
        && !path.trim().is_empty()
    {
        candidates.push(PathBuf::from(path));
    }
    candidates.push(root.join("dist/release").join(format!("quorix-{host}")));
    candidates.push(root.join("target").join(host).join("release/quorix"));
    candidates.push(root.join("target/release/quorix"));
    candidates.into_iter().find(|path| path.is_file())
}

fn capture_command(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run `{program}`: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "`{program} {}` failed with {}: {}",
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn capture_command_any_status(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run `{program}`: {e}"))?;
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    Ok(combined)
}

fn live_linux_glibc(binary: &Path) -> Result<String, String> {
    let bin = binary.to_string_lossy().into_owned();
    let ldd = capture_command("ldd", &[&bin])?;
    validate_glibc_ldd_output(&ldd)?;
    let dynsym = capture_command("objdump", &["-T", &bin])?;
    let max = validate_glibc_versions(&dynsym, MAX_GLIBC.0, MAX_GLIBC.1)?;

    let mut child = Command::new("objdump")
        .args(["-d", "--no-show-raw-insn", &bin])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run `objdump -d`: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture `objdump -d` stdout".to_owned())?;
    let reader = BufReader::new(stdout);
    let mut audit = Avx512Audit::default();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("failed to read `objdump -d` output: {e}"))?;
        audit.observe_line(&line);
    }
    let status = child
        .wait()
        .map_err(|e| format!("failed to wait for `objdump -d`: {e}"))?;
    if !status.success() {
        return Err(format!("`objdump -d` failed with {status}"));
    }
    let guarded = audit.finish()?;
    Ok(format!(
        "Live Linux glibc check passed (max {max}, {guarded} guarded AVX-512 instruction(s))"
    ))
}

fn live_linux_musl(binary: &Path) -> Result<String, String> {
    let bin = binary.to_string_lossy().into_owned();
    let file_out = capture_command("file", &["-b", &bin])?;
    validate_static_file_output(&file_out)?;
    let ldd = capture_command_any_status("ldd", &[&bin])?;
    validate_static_ldd_output(&ldd)?;
    Ok("Live Linux musl static check passed".to_owned())
}

fn live_macos(binary: &Path) -> Result<String, String> {
    let bin = binary.to_string_lossy().into_owned();
    let otool = capture_command("otool", &["-L", &bin])?;
    validate_macos_otool_output(&otool)?;

    let verify = Command::new("codesign")
        .args(["--verify", "--strict", "--verbose=2", &bin])
        .output()
        .map_err(|e| format!("failed to run `codesign --verify`: {e}"))?;
    if !verify.status.success() {
        return Err(format!(
            "`codesign --verify --strict` failed: {}",
            String::from_utf8_lossy(&verify.stderr).trim()
        ));
    }

    let entitlements =
        capture_command_any_status("codesign", &["-d", "--entitlements", "-", "--xml", &bin])
            .or_else(|_| {
                capture_command_any_status("codesign", &["-d", "--entitlements", ":-", &bin])
            })?;
    validate_codesign_entitlements_output(&entitlements)?;
    Ok("Live macOS arm64 check passed (libSystem-only + allow-jit entitlement)".to_owned())
}

fn run_live_portability_check(root: &Path) -> Result<String, String> {
    let host = host_release_target();
    if host == "unknown" {
        return Ok("Live portability check skipped (unsupported host platform).".to_owned());
    }
    let Some(binary) = find_local_quorix(root, host) else {
        return Ok(format!(
            "Live portability check skipped (no local quorix binary for {host}; build with cargo build --release -p quorix-cli or run the release pipeline)."
        ));
    };
    let detail = match host {
        "x86_64-unknown-linux-gnu" => live_linux_glibc(&binary)?,
        "aarch64-unknown-linux-gnu" => live_linux_glibc(&binary)?,
        "x86_64-unknown-linux-musl" => live_linux_musl(&binary)?,
        "aarch64-apple-darwin" => live_macos(&binary)?,
        other => {
            return Err(format!(
                "unsupported live portability host target `{other}`"
            ));
        }
    };
    Ok(format!(
        "{detail} for `{}`.",
        binary.strip_prefix(root).unwrap_or(&binary).display()
    ))
}

/// Runs `cargo xtask verify-release-pipeline`.
pub fn run_verify_release_pipeline() -> Result<String, String> {
    let root = repo_root();
    let checked = validate_release_repo(&root)?;
    check_shell_syntax(&root)?;
    let live = run_live_portability_check(&root)?;
    let mut report = format!(
        "Release pipeline verified: {} files validated ({} shell scripts syntax-checked).\n{live}",
        checked.len(),
        checked.iter().filter(|path| path.ends_with(".sh")).count()
    );
    report.push_str("\nValidated: ");
    report.push_str(&checked.join(", "));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entitlements_accepts_allow_jit_true() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.cs.allow-jit</key>
    <true/>
</dict>
</plist>
"#;
        assert!(validate_entitlements_xml(xml).is_ok());
    }

    #[test]
    fn entitlements_rejects_missing_or_false_allow_jit() {
        let missing = r#"<?xml version="1.0"?>
<plist version="1.0"><dict><key>com.apple.security.cs.allow-unsigned-executable-memory</key><true/></dict></plist>"#;
        let err = validate_entitlements_xml(missing).expect_err("missing key must fail");
        assert!(err.contains("allow-jit"));

        let false_value = r#"<?xml version="1.0"?>
<plist version="1.0"><dict><key>com.apple.security.cs.allow-jit</key><false/></dict></plist>"#;
        let err = validate_entitlements_xml(false_value).expect_err("false must fail");
        assert!(err.contains("<true/>"));
    }

    fn minimal_valid_workflow() -> String {
        let matrix_targets = [
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-apple-darwin",
        ];
        let mut text = String::from(
            "name: Release\non:\n  workflow_dispatch:\n    inputs: {}\njobs:\n  build:\n    strategy:\n      matrix:\n        include:\n",
        );
        for target in matrix_targets {
            text.push_str(&format!("          - target: {target}\n"));
        }
        text.push_str(
            "    steps:\n      - run: scripts/release/build-pgo-bolt.sh\n      - run: scripts/release/verify-portability.sh\n      - run: cargo xtask verify-release-pipeline\n      - run: cargo install cargo-pgo\n      - run: rustup component add llvm-tools-preview\n      - run: apt-get install llvm-bolt\n      - run: echo manylinux_2_28 sha256\n      - uses: actions/upload-artifact@v4\n",
        );
        text
    }

    #[test]
    fn workflow_validator_accepts_workflow_dispatch_only() {
        assert!(validate_release_workflow_yaml(&minimal_valid_workflow()).is_ok());
    }

    #[test]
    fn workflow_validator_rejects_push_or_pull_request_triggers() {
        let mut workflow = minimal_valid_workflow();
        workflow = workflow.replace(
            "on:\n  workflow_dispatch:",
            "on:\n  push:\n  workflow_dispatch:",
        );
        let err = validate_release_workflow_yaml(&workflow).expect_err("push trigger must fail");
        assert!(err.contains("workflow_dispatch only"));

        let flow_trigger = minimal_valid_workflow().replace("on:\n", "on: [pull_request]\n");
        let err =
            validate_release_workflow_yaml(&flow_trigger).expect_err("flow trigger must fail");
        assert!(err.contains("block `on:`"));
    }

    #[test]
    fn workflow_validator_rejects_missing_target_or_upload() {
        let missing_target =
            minimal_valid_workflow().replace("aarch64-apple-darwin", "aarch64-unknown-freebsd");
        let err = validate_release_workflow_yaml(&missing_target).expect_err("target missing");
        assert!(err.contains("aarch64-apple-darwin"));

        let missing_upload =
            minimal_valid_workflow().replace("actions/upload-artifact@v4", "actions/cache@v4");
        let err = validate_release_workflow_yaml(&missing_upload).expect_err("upload missing");
        assert!(err.contains("upload-artifact"));
    }

    #[test]
    fn ldd_glibc_accepts_approved_system_libraries() {
        let output = "linux-vdso.so.1 (0x00007ffd1234)\n\
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f00)\n\
\tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x00007f01)\n\
\t/lib64/ld-linux-x86-64.so.2 (0x00007f02)\n";
        let libs = validate_glibc_ldd_output(output).expect("allowed libs must pass");
        assert!(libs.contains(&"libc.so.6".to_owned()));
        assert!(libs.contains(&"ld-linux-x86-64.so.2".to_owned()));
    }

    #[test]
    fn ldd_rejects_unexpected_library_and_unresolved() {
        let extra = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x1)\n\
\tlibgcc_s.so.1 => /lib/x86_64-linux-gnu/libgcc_s.so.1 (0x2)\n\
\t/lib64/ld-linux-x86-64.so.2 (0x3)\n";
        let err = validate_glibc_ldd_output(extra).expect_err("extra lib must fail");
        assert!(err.contains("libgcc_s.so.1"));

        let unresolved = "\tlibc.so.6 => not found\n";
        let err = validate_glibc_ldd_output(unresolved).expect_err("not found must fail");
        assert!(err.contains("not found"));

        let static_output = "not a dynamic executable\n";
        let err = parse_ldd_libraries(static_output).expect_err("static must fail glibc ldd");
        assert!(err.contains("expected a dynamic executable"));
    }

    #[test]
    fn glibc_version_parser_accepts_up_to_2_28() {
        let output = "0000 DF UND 0000 GLIBC_2.2.5\n\
0001 DF UND 0000 GLIBC_2.14\n\
0002 DF UND 0000 GLIBC_2.28\n";
        let max = validate_glibc_versions(output, 2, 28).expect("2.28 must pass");
        assert_eq!(max, "GLIBC_2.28");
    }

    #[test]
    fn glibc_version_parser_rejects_newer_private_and_empty() {
        let newer = "GLIBC_2.14\nGLIBC_2.29\n";
        let err = validate_glibc_versions(newer, 2, 28).expect_err("2.29 must fail");
        assert!(err.contains("GLIBC_2.29"));

        let private = "GLIBC_2.2.5\nGLIBC_PRIVATE\n";
        let err = validate_glibc_versions(private, 2, 28).expect_err("PRIVATE must fail");
        assert!(err.contains("GLIBC_PRIVATE"));

        let err = validate_glibc_versions("no versions here", 2, 28).expect_err("empty must fail");
        assert!(err.contains("no GLIBC_"));
    }

    #[test]
    fn avx512_audit_allows_runtime_guarded_kernels_only() {
        let disasm = "\
0000000000001000 <quorix_vector::simd_exact::dot_f32_avx512>:
    1000: vmovups %zmm0, (%rdi)
    1004: vfmadd231ps %zmm1, %zmm2, %zmm3
0000000000001100 <pulp::x86::V4::run>:
    1100: vaddps %zmm0, %zmm1, %zmm2
";
        let guarded = validate_avx512_disassembly(disasm).expect("guarded AVX-512 must pass");
        assert_eq!(guarded, 3);
    }

    #[test]
    fn avx512_audit_rejects_unguarded_zmm_in_baseline_symbol() {
        let disasm = "\
0000000000002000 <quorix_query::exec::score_batch>:
    2000: vmovups %zmm0, 0x40(%rdi)
";
        let err = validate_avx512_disassembly(disasm).expect_err("unguarded zmm must fail");
        assert!(err.contains("unguarded AVX-512"));
        assert!(err.contains("score_batch"));
    }

    #[test]
    fn otool_accepts_libsystem_and_standard_frameworks() {
        let output = "/tmp/quorix:\n\
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1359.40.3)\n\
\t/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation (compatibility version 150.0.0, current version 1.0.0)\n";
        let libs = validate_macos_otool_output(output).expect("stdlib + framework allowed");
        assert_eq!(libs[0], "/usr/lib/libSystem.B.dylib");
        assert!(
            libs.iter()
                .any(|lib| lib.contains("CoreFoundation.framework"))
        );
    }

    #[test]
    fn otool_rejects_non_system_dylibs() {
        let bad_homebrew = "/tmp/quorix:\n\
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n\
\t/opt/homebrew/lib/libfoo.dylib (compatibility version 1.0.0)\n";
        let err = validate_macos_otool_output(bad_homebrew).expect_err("homebrew lib must fail");
        assert!(err.contains("/opt/homebrew/lib/libfoo.dylib"));

        let err = validate_macos_otool_output(
            "/tmp/quorix:\n\t@rpath/libfoo.dylib (compatibility version 1.0.0)\n",
        )
        .expect_err("rpath lib must fail");
        assert!(err.contains("@rpath/libfoo.dylib"));
    }

    #[test]
    fn codesign_entitlements_parser_checks_allow_jit_true() {
        let good = "Executable=/tmp/quorix\n<?xml version=\"1.0\"?><plist><dict><key>com.apple.security.cs.allow-jit</key><true/></dict></plist>";
        assert!(validate_codesign_entitlements_output(good).is_ok());

        let missing = "Executable=/tmp/quorix\n";
        assert!(validate_codesign_entitlements_output(missing).is_err());

        let false_value = "<key>com.apple.security.cs.allow-jit</key>\n<false/>";
        assert!(validate_codesign_entitlements_output(false_value).is_err());
    }

    #[test]
    fn static_file_and_ldd_validation_rules() {
        assert!(
            validate_static_file_output(
                "ELF 64-bit LSB executable, x86-64, statically linked, stripped"
            )
            .is_ok()
        );
        assert!(
            validate_static_file_output(
                "ELF 64-bit LSB pie executable, x86-64, dynamically linked, interpreter /lib/ld-musl"
            )
            .is_err()
        );
        assert!(validate_static_ldd_output("not a dynamic executable").is_ok());
        assert!(validate_static_ldd_output("\tlibc.so.6 => /lib/libc.so.6").is_err());
    }

    #[test]
    fn repository_release_pipeline_files_validate() {
        let root = repo_root();
        let checked = validate_release_repo(&root).expect("release pipeline files must validate");
        assert!(checked.contains(&ENTITLEMENTS_REL_PATH.to_owned()));
        assert!(checked.contains(&WORKFLOW_REL_PATH.to_owned()));
        assert_eq!(
            checked.iter().filter(|path| path.ends_with(".sh")).count(),
            3
        );
    }

    #[test]
    fn shell_scripts_pass_bash_syntax_check() {
        check_shell_syntax(&repo_root()).expect("release shell scripts must pass bash -n");
    }
}
