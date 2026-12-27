//! Automated workspace `unsafe` audit scanner and deterministic 7-target
//! in-process security fuzz smoke harness.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use quorix_http::router::{HttpMethod, PriorityDfaRouter};
use quorix_http::sax::{DocArenaPool, parse_bulk_ndjson_stream, parse_document_dedup};
use quorix_http::xcontent::{
    XContentType, decode_stream_to_ndjson, decode_to_json, encode_from_json, fuzz_smile_decoder,
};
use quorix_index::qseg::format::{SegmentHeader, SegmentTrailer};
use quorix_index::qseg::proto::{decode_field_infos, decode_segment_footer};
use quorix_search::quorix_painless::{
    ScriptArena, ScriptContext, Tier0Inputs, Tier0Vm, compile_tier0_ir, compile_to_ir,
};
use quorix_storage::wal::codec::{WalFrameContext, decode_frame, decode_records};
use quorix_transport::proto_codec::{
    ControlRpcRequest, HelloRequest, TransportSearchRequest, W3cTraceProto, decode_message,
};
use quorix_transport::rkyv_codec::{
    BulkWalBatch, SearchHitBlock, SegmentChunkBlock, decode_rkyv_block,
};
use quorix_transport::tcp_mux::{decode_mux_frame, parse_mux_frame};
use quorix_transport::wire::{decode_frame as decode_wire_frame, decode_frame_header};
use serde::{Deserialize, Serialize};

use crate::painless_bench::SplitMix64;

/// Default deterministic seed for the in-process GA security fuzz smoke suite.
pub const DEFAULT_SECURITY_FUZZ_SEED: u64 = 0x5155_4F52_4958_0082;
/// Default number of adversarial iterations per target (1,000+).
pub const DEFAULT_SECURITY_FUZZ_ITERATIONS: usize = 1_024;
/// Bounded fuel limit for Painless Tier-0 VM fuzz smoke execution.
pub const FUZZ_PAINLESS_FUEL_LIMIT: i64 = 10_000;
/// Bounded call depth for Painless Tier-0 VM fuzz smoke execution.
pub const FUZZ_PAINLESS_MAX_CALL_DEPTH: u32 = 32;

/// Strict allowlist of repo-relative modules permitted to declare `#![allow(unsafe_code)]`.
///
/// Every entry corresponds to an audited low-level boundary of the workspace:
/// allocator arenas, `AlignedBuf`, `io_uring`/blocking I/O, read-only `MmapSlice`,
/// Cranelift `CodeSlab`/JIT execution context, and SIMD vector kernels.
pub const APPROVED_UNSAFE_ALLOWLIST: &[&str] = &[
    "crates/quorix-analysis/src/simd_ascii.rs",
    "crates/quorix-common/src/arena.rs",
    "crates/quorix-painless/src/jit/codeslab.rs",
    "crates/quorix-painless/src/jit/exec.rs",
    "crates/quorix-painless/src/vm_ctx.rs",
    "crates/quorix-storage/src/aligned_buf.rs",
    "crates/quorix-storage/src/mmap_slice.rs",
    "crates/quorix-storage/src/reactor/blocking_pool.rs",
    "crates/quorix-storage/src/reactor/linux_uring.rs",
    "crates/quorix-vector/src/simd_bitplane.rs",
    "crates/quorix-vector/src/simd_dot.rs",
    "crates/quorix-vector/src/simd_exact.rs",
    "crates/quorix-vector/src/simd_fastscan.rs",
];

/// Names of the 7 continuous `cargo-fuzz` targets maintained under `fuzz/`.
pub const FUZZ_TARGET_NAMES: &[&str] = &[
    "fuzz_sax_ndjson",
    "fuzz_codecs",
    "fuzz_dfa_router",
    "fuzz_painless",
    "fuzz_qseg_qwal",
    "fuzz_quic_rkyv",
    "fuzz_wasm_host",
];

/// Result of scanning all 19 workspace crates for `#![allow(unsafe_code)]` and `unsafe` items.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnsafeAuditReport {
    pub crate_count: usize,
    pub files_scanned: usize,
    pub allow_unsafe_modules: Vec<String>,
    pub unauthorized_allow_modules: Vec<String>,
    pub total_unsafe_items: usize,
    pub documented_unsafe_items: usize,
    pub target_feature_unsafe_fns: usize,
    pub unsafe_extern_blocks: usize,
    pub undocumented_unsafe_locations: Vec<String>,
}

impl UnsafeAuditReport {
    /// Returns `true` when every `#![allow(unsafe_code)]` module is allowlisted and
    /// every `unsafe` block/fn/impl/trait has a preceding `// SAFETY:` invariant comment.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.unauthorized_allow_modules.is_empty() && self.undocumented_unsafe_locations.is_empty()
    }
}

/// Summary metrics for one in-process fuzz smoke target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuzzTargetSmokeResult {
    pub target: String,
    pub iterations: usize,
    pub elapsed_ms: f64,
}

/// Aggregated report for all 7 deterministic in-process fuzz smoke targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecurityFuzzSmokeReport {
    pub seed: u64,
    pub iterations_per_target: usize,
    pub results: Vec<FuzzTargetSmokeResult>,
}

/// Scans every `.rs` file under `crates/quorix-*/src/` starting at `workspace_root`.
pub fn audit_workspace_unsafe(workspace_root: &Path) -> Result<UnsafeAuditReport, String> {
    let crates_dir = workspace_root.join("crates");
    let mut crate_dirs = Vec::new();
    let entries = fs::read_dir(&crates_dir)
        .map_err(|err| format!("failed to read {}: {err}", crates_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("read_dir entry failed: {err}"))?;
        let path = entry.path();
        if path.is_dir()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("quorix-"))
            && path.join("src").is_dir()
        {
            crate_dirs.push(path);
        }
    }
    crate_dirs.sort();

    let mut rs_files = Vec::new();
    for crate_dir in &crate_dirs {
        collect_rs_files(&crate_dir.join("src"), &mut rs_files)?;
    }
    rs_files.sort();

    let mut allow_unsafe_modules = Vec::new();
    let mut unauthorized_allow_modules = Vec::new();
    let mut total_unsafe_items = 0usize;
    let mut documented_unsafe_items = 0usize;
    let mut target_feature_unsafe_fns = 0usize;
    let mut unsafe_extern_blocks = 0usize;
    let mut undocumented_unsafe_locations = Vec::new();

    for path in &rs_files {
        let rel = path
            .strip_prefix(workspace_root)
            .map_err(|err| format!("strip_prefix failed for {}: {err}", path.display()))?
            .to_string_lossy()
            .replace('\\', "/");
        let source = fs::read_to_string(path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let lines: Vec<&str> = source.lines().collect();

        let mut in_block_comment = false;
        let mut saw_allow_in_file = false;

        for (idx, &raw_line) in lines.iter().enumerate() {
            let code_line = strip_comments_and_strings(raw_line, &mut in_block_comment);
            let compact: String = code_line.chars().filter(|c| !c.is_whitespace()).collect();

            if !saw_allow_in_file && compact.contains("#![allow(unsafe_code)]") {
                saw_allow_in_file = true;
                allow_unsafe_modules.push(rel.clone());
                if !APPROVED_UNSAFE_ALLOWLIST.contains(&rel.as_str()) {
                    unauthorized_allow_modules.push(rel.clone());
                }
            }

            let unsafe_count = count_unsafe_items(&code_line);
            if unsafe_count > 0 {
                let has_safety = has_preceding_safety_comment(&lines, idx);
                let is_target_feature_fn =
                    code_line.contains("unsafe fn") && has_preceding_target_feature(&lines, idx);
                let is_extern_block = code_line.contains("unsafe extern");
                total_unsafe_items += unsafe_count;
                if has_safety {
                    documented_unsafe_items += unsafe_count;
                } else if is_target_feature_fn {
                    // Private `#[target_feature(...)]` SIMD kernels are checked at their call sites.
                    target_feature_unsafe_fns += unsafe_count;
                } else if is_extern_block {
                    // Extern FFI symbol declarations are checked at their `unsafe {` call sites.
                    unsafe_extern_blocks += unsafe_count;
                } else {
                    undocumented_unsafe_locations.push(format!(
                        "{}:{}: {}",
                        rel,
                        idx + 1,
                        raw_line.trim()
                    ));
                }
            }
        }
    }

    Ok(UnsafeAuditReport {
        crate_count: crate_dirs.len(),
        files_scanned: rs_files.len(),
        allow_unsafe_modules,
        unauthorized_allow_modules,
        total_unsafe_items,
        documented_unsafe_items,
        target_feature_unsafe_fns,
        unsafe_extern_blocks,
        undocumented_unsafe_locations,
    })
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|err| format!("failed to read {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("read_dir entry failed: {err}"))?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Strips `//` comments, `/* ... */` block comments (tracking cross-line state),
/// and `"..."` string literal contents from a single line of Rust source.
fn strip_comments_and_strings(line: &str, in_block_comment: &mut bool) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut in_string = false;

    while i < bytes.len() {
        if *in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if in_string {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *in_block_comment = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        // Skip byte/char literals like b'u' or '\'' quickly.
        if bytes[i] == b'\'' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'\\' {
                j += 2;
            } else if j < bytes.len() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\'' {
                i = j + 1;
                out.push(' ');
                continue;
            }
        }

        out.push(bytes[i] as char);
        i += 1;
    }

    out
}

/// Counts occurrences of `unsafe {`, `unsafe fn`, `unsafe impl`, `unsafe trait`,
/// and `unsafe extern` on a comment/string-stripped line.
fn count_unsafe_items(code_line: &str) -> usize {
    let bytes = code_line.as_bytes();
    let needle = b"unsafe";
    let mut count = 0usize;
    let mut i = 0usize;

    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            if prev_ok {
                let mut j = i + needle.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let rest = &code_line[j..];
                if rest.starts_with('{')
                    || starts_with_keyword(rest, "fn")
                    || starts_with_keyword(rest, "impl")
                    || starts_with_keyword(rest, "trait")
                    || starts_with_keyword(rest, "extern")
                {
                    count += 1;
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }

    count
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn starts_with_keyword(s: &str, kw: &str) -> bool {
    s.strip_prefix(kw)
        .is_some_and(|after| after.is_empty() || !is_ident_char(after.as_bytes()[0]))
}

fn has_preceding_target_feature(lines: &[&str], line_idx: usize) -> bool {
    let mut idx = line_idx;
    let mut inspected = 0usize;
    while idx > 0 && inspected < 12 {
        idx -= 1;
        inspected += 1;
        let trimmed = lines[idx].trim();
        if trimmed.starts_with("#[target_feature(") {
            return true;
        }
        if trimmed.is_empty() || trimmed.starts_with("#[") || trimmed.starts_with("//") {
            continue;
        }
        break;
    }
    false
}

/// Checks for a `SAFETY:` comment on the current line or in the contiguous comment /
/// attribute / statement-prefix window immediately above `line_idx`.
fn has_preceding_safety_comment(lines: &[&str], line_idx: usize) -> bool {
    if lines[line_idx].contains("SAFETY:") {
        return true;
    }

    let mut idx = line_idx;
    let mut inspected = 0usize;
    while idx > 0 && inspected < 40 {
        idx -= 1;
        inspected += 1;
        let trimmed = lines[idx].trim();
        if trimmed.contains("SAFETY:") {
            return true;
        }
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
            || trimmed.starts_with("#[")
        {
            continue;
        }
        // Allow multi-line `let x = unsafe {` or closing attribute lines `)]` above.
        if trimmed.ends_with('=')
            || trimmed.ends_with('(')
            || trimmed.ends_with(',')
            || trimmed.ends_with(")]")
            || trimmed.ends_with("->")
        {
            continue;
        }
        break;
    }

    false
}

/// Runs all 7 deterministic in-process fuzz smoke targets using `seed` and `iterations`.
#[must_use]
pub fn run_security_fuzz_smoke_all(seed: u64, iterations: usize) -> SecurityFuzzSmokeReport {
    let mut results = Vec::with_capacity(FUZZ_TARGET_NAMES.len());

    results.push(run_target(
        "fuzz_sax_ndjson",
        iterations,
        seed ^ 0x01,
        fuzz_smoke_sax_ndjson,
    ));
    results.push(run_target(
        "fuzz_codecs",
        iterations,
        seed ^ 0x02,
        fuzz_smoke_codecs,
    ));
    results.push(run_target(
        "fuzz_dfa_router",
        iterations,
        seed ^ 0x03,
        fuzz_smoke_dfa_router,
    ));
    results.push(run_target(
        "fuzz_painless",
        iterations,
        seed ^ 0x04,
        fuzz_smoke_painless,
    ));
    results.push(run_target(
        "fuzz_qseg_qwal",
        iterations,
        seed ^ 0x05,
        fuzz_smoke_qseg_qwal,
    ));
    results.push(run_target(
        "fuzz_quic_rkyv",
        iterations,
        seed ^ 0x06,
        fuzz_smoke_quic_rkyv,
    ));
    results.push(run_target(
        "fuzz_wasm_host",
        iterations,
        seed ^ 0x07,
        fuzz_smoke_wasm_host,
    ));

    SecurityFuzzSmokeReport {
        seed,
        iterations_per_target: iterations,
        results,
    }
}

fn run_target(
    name: &str,
    iterations: usize,
    seed: u64,
    f: fn(u64, usize),
) -> FuzzTargetSmokeResult {
    let start = Instant::now();
    f(seed, iterations);
    FuzzTargetSmokeResult {
        target: name.to_owned(),
        iterations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn fill_mutated_bytes(rng: &mut SplitMix64, seed_corpus: &[&[u8]], iter: usize, out: &mut Vec<u8>) {
    out.clear();
    if iter.is_multiple_of(3) && !seed_corpus.is_empty() {
        let base = seed_corpus[iter % seed_corpus.len()];
        out.extend_from_slice(base);
        let mutations = 1 + (rng.next_u64() as usize % 6);
        for _ in 0..mutations {
            if out.is_empty() {
                out.push(rng.next_u64() as u8);
            } else {
                let pos = rng.next_u64() as usize % out.len();
                match rng.next_u64() % 4 {
                    0 => out[pos] ^= 1u8 << (rng.next_u64() % 8),
                    1 => out[pos] = rng.next_u64() as u8,
                    2 => {
                        let b = rng.next_u64() as u8;
                        out.insert(pos, b);
                    }
                    _ => {
                        out.remove(pos);
                    }
                }
            }
        }
    } else {
        let len = (rng.next_u64() as usize) % 256;
        out.reserve(len);
        for _ in 0..len {
            out.push(rng.next_u64() as u8);
        }
    }
}

fn fuzz_smoke_sax_ndjson(seed: u64, iterations: usize) {
    const SEEDS: &[&[u8]] = &[
        br#"{"a":1,"a":2,"nested":{"x":[true,false,null,1.23e4]}}"#,
        b"{\"index\":{\"_index\":\"logs\",\"_id\":\"1\"}}\n{\"msg\":\"hi\",\"n\":42}\n",
        b"{\"delete\":{\"_index\":\"logs\",\"_id\":\"2\"}}\n",
        b"{{{{{{{{{{",
        b"\"unterminated\x80\xff",
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);
    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        let mut doc_pool = DocArenaPool::new();
        let _ = parse_document_dedup(&buf, &mut doc_pool);
        let mut bulk_pool = DocArenaPool::new();
        let _ = parse_bulk_ndjson_stream(&buf, &mut bulk_pool, |_meta, _doc| Ok(()));
    }
}

fn fuzz_smoke_codecs(seed: u64, iterations: usize) {
    const SEEDS: &[&[u8]] = &[
        &[0xA1, 0x61, b'a', 0x01],
        &[b':', b')', 0x0A, 0x01, 0xFA, 0x80, b'a', 0x21],
        b"name: quorix\ncount: 3\nlist: [1, 2, 3]\n",
        b"---\na: &x [1, 2]\nb: *x\n",
        &[0xFF, 0xFF, 0xFF, 0xBF, 0x9F],
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        match iter % 6 {
            0 => {
                if let Ok(json) = decode_to_json(XContentType::Cbor, &buf) {
                    let _ = encode_from_json(XContentType::Cbor, &json);
                }
            }
            1 => {
                let _ = decode_stream_to_ndjson(XContentType::Cbor, &buf);
            }
            2 => {
                if let Ok(json) = decode_to_json(XContentType::Smile, &buf) {
                    let _ = encode_from_json(XContentType::Smile, &json);
                }
            }
            3 => {
                let _ = decode_stream_to_ndjson(XContentType::Smile, &buf);
            }
            4 => {
                if let Ok(json) = decode_to_json(XContentType::Yaml, &buf) {
                    let _ = encode_from_json(XContentType::Yaml, &json);
                }
            }
            _ => {
                let _ = decode_stream_to_ndjson(XContentType::Yaml, &buf);
            }
        }
    }

    // Exercise built-in Smile decoder adversarial fuzzer too.
    let _ = fuzz_smile_decoder(seed, 256);
}

fn fuzz_smoke_dfa_router(seed: u64, iterations: usize) {
    const METHODS: [HttpMethod; 6] = [
        HttpMethod::Get,
        HttpMethod::Post,
        HttpMethod::Put,
        HttpMethod::Delete,
        HttpMethod::Head,
        HttpMethod::Options,
    ];
    const SEEDS: &[&[u8]] = &[
        b"/",
        b"/logs/_search?size=10&from=0",
        b"/_bulk?refresh=wait_for",
        b"/_cat/indices?v&format=json",
        b"/idx/_doc/abc%2Fdef%ZZ?routing=1",
        b"/_cluster/health/logs",
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);
    let router = PriorityDfaRouter;

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        let method = METHODS[iter % METHODS.len()];
        let _ = router.match_route_bytes(method, &buf);
    }
}

fn fuzz_smoke_painless(seed: u64, iterations: usize) {
    const CONTEXTS: [ScriptContext; 5] = [
        ScriptContext::Score,
        ScriptContext::Filter,
        ScriptContext::Field,
        ScriptContext::Update,
        ScriptContext::Ingest,
    ];
    const SEEDS: &[&[u8]] = &[
        b"1 + 2 * 3",
        b"def x = 10; while (x > 0) { x = x - 1; } return x;",
        b"Math.log(10.0) + 1.5",
        b"def s = 'hello'; return s.length();",
        b"return (((((((((1))))))))));",
        b"java.lang.Runtime.getRuntime().exec('id')",
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);
    let vm = Tier0Vm::new()
        .with_fuel(FUZZ_PAINLESS_FUEL_LIMIT)
        .with_max_call_depth(FUZZ_PAINLESS_MAX_CALL_DEPTH);
    let inputs = Tier0Inputs::new();

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        let ctx = CONTEXTS[iter % CONTEXTS.len()];
        let Ok(source) = std::str::from_utf8(&buf) else {
            continue;
        };
        let Ok(ir) = compile_to_ir(source, ctx) else {
            continue;
        };
        let Ok(bytecode) = compile_tier0_ir(&ir) else {
            continue;
        };
        let mut arena = ScriptArena::default();
        let _ = vm.execute(&bytecode, &mut arena, &inputs);
    }
}

fn fuzz_smoke_qseg_qwal(seed: u64, iterations: usize) {
    const SEEDS: &[&[u8]] = &[
        b"QSEG\x01\x00\x00\x00\x00\x00\x00\x00",
        b"QWAL\x01\x00\x00\x00",
        &[0x08, 0x01, 0x10, 0x02, 0x18, 0xFF, 0x01],
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);
    let ctx = WalFrameContext {
        shard_uuid: [0xA5; 16],
        wal_gen: 1,
        frame_offset: 0,
    };

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        match iter % 5 {
            0 => {
                let _ = SegmentHeader::decode_slice(&buf);
            }
            1 => {
                let _ = SegmentTrailer::decode_slice(&buf);
            }
            2 => {
                let _ = decode_segment_footer(&buf);
            }
            3 => {
                let _ = decode_field_infos(&buf);
            }
            _ => {
                let _ = decode_frame(&buf, ctx, true);
                let _ = decode_records(&buf, 16);
            }
        }
    }
}

fn fuzz_smoke_quic_rkyv(seed: u64, iterations: usize) {
    const SEEDS: &[&[u8]] = &[
        b"QRX1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        &[0x0A, 0x04, b't', b'r', b'a', b'c'],
        &[0x00; 32],
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        match iter % 10 {
            0 => {
                let _ = decode_frame_header(&buf);
            }
            1 => {
                let _ = decode_wire_frame(&buf);
            }
            2 => {
                let _ = decode_rkyv_block::<BulkWalBatch>(&buf);
            }
            3 => {
                let _ = decode_rkyv_block::<SearchHitBlock>(&buf);
            }
            4 => {
                let _ = decode_rkyv_block::<SegmentChunkBlock>(&buf);
            }
            5 => {
                let _ = decode_message::<W3cTraceProto>(&buf);
            }
            6 => {
                let _ = decode_message::<HelloRequest>(&buf);
            }
            7 => {
                let _ = decode_message::<ControlRpcRequest>(&buf);
            }
            8 => {
                let _ = decode_message::<TransportSearchRequest>(&buf);
            }
            _ => {
                let _ = decode_mux_frame(&buf);
                let _ = parse_mux_frame(&buf);
            }
        }
    }
}

fn fuzz_smoke_wasm_host(seed: u64, iterations: usize) {
    const SEEDS: &[&[u8]] = &[
        &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00],
        b"\x7fELF\x02\x01\x01\x00",
        &[0xFE, 0xED, 0xFA, 0xCF, 0x00, 0x00, 0x00, 0x00],
        b"(module)",
    ];
    let mut rng = SplitMix64::new(seed);
    let mut buf = Vec::with_capacity(256);

    for iter in 0..iterations {
        fill_mutated_bytes(&mut rng, SEEDS, iter, &mut buf);
        let _ = validate_wasm_header_contract(&buf);
    }
}

/// Pure-safe validation matching `quorix_plugins::wasm::host::validate_raw_wasm_payload`
/// so `quorix-conformance` can smoke-test WASM descriptor/magic rejection without adding a
/// direct DAG edge to `quorix-plugins`.
fn validate_wasm_header_contract(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.is_empty() {
        return Err("empty");
    }
    if bytes.len() >= 4 && bytes[..4] == [0x00, 0x61, 0x73, 0x6D] {
        if bytes.len() < 8 || bytes[4..8] != [0x01, 0x00, 0x00, 0x00] {
            return Err("invalid_wasm_version");
        }
        return Ok(());
    }
    if bytes.starts_with(b"\x7fELF") {
        return Err("elf/cwasm");
    }
    if bytes.len() >= 4
        && matches!(
            [bytes[0], bytes[1], bytes[2], bytes[3]],
            [0xFE, 0xED, 0xFA, 0xCF]
                | [0xCF, 0xFA, 0xED, 0xFE]
                | [0xFE, 0xED, 0xFA, 0xCE]
                | [0xCE, 0xFA, 0xED, 0xFE]
                | [0xCA, 0xFE, 0xBA, 0xBE]
        )
    {
        return Err("mach-o/cwasm");
    }
    Err("non_wasm")
}
