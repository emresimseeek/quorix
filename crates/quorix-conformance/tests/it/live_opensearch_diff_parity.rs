//! Live OpenSearch 3.10.1 vs Quorix differential end-to-end parity suite.
//!
//! Runs the *exact same* HTTP requests side-by-side against a live OpenSearch 3.10.1 node
//! (`QUORIX_LIVE_OS_URL`, default `http://127.0.0.1:19200`, security disabled) and a fresh
//! ephemeral in-process [`QuorixNode`], then diffs status codes, `error.type` envelopes and full
//! JSON bodies (scores within `1e-5`). Every mismatch across all ten feature areas is collected
//! (the suite never stops at the first one) and rendered into a structured Markdown report
//! (`tmp/diff-parity-report.md`, override with `QUORIX_LIVE_PARITY_REPORT`).
//!
//! Safety: only indices / templates / data streams / scripts prefixed `diff_parity_` are ever
//! created or deleted on the OpenSearch side.
//!
//! The test is `#[ignore]`d so offline `cargo nextest run --workspace` stays green without a
//! live OpenSearch. Run it with:
//!
//! ```text
//! QUORIX_LIVE_OS_URL=http://127.0.0.1:19200 \
//!   cargo test -p quorix-conformance --test it live_opensearch_diff_parity:: -- --ignored --nocapture
//! ```
//!
//! Set `QUORIX_LIVE_PARITY_REPORT_ONLY=1` to write the report without failing on mismatches.

#![deny(unsafe_code)]
#![cfg(not(miri))]
#![allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::too_many_arguments,
    clippy::needless_pass_by_value
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{ConformanceHttpClient, HttpRequest};
use serde_json::{Map, Value, json};

/// Requests that make OpenSearch itself fail with a 5xx / non-deterministic internal error; they
/// say nothing about parity and are skipped.
const OS_QUIRK_SKIP: &[&str] = &[
    "function_score min_score + max_boost",
    "agg with sub-agg on metric -> 400",
    "pipeline avg_bucket nested path",
    "sort date asc with format/numeric_type",
];

const OS_URL_ENV: &str = "QUORIX_LIVE_OS_URL";
const DEFAULT_OS_URL: &str = "http://127.0.0.1:19200";
const REPORT_ENV: &str = "QUORIX_LIVE_PARITY_REPORT";
const REPORT_ONLY_ENV: &str = "QUORIX_LIVE_PARITY_REPORT_ONLY";
/// Every OpenSearch-side resource this suite touches carries this prefix.
const PREFIX: &str = "diff_parity_";
const FLOAT_TOLERANCE: f64 = 1e-5;
const MAX_DIFFS_PER_CHECK: usize = 60;
const VIEW_LIMIT: usize = 3500;

// ---------------------------------------------------------------------------------------------
// Ephemeral QuorixNode
// ---------------------------------------------------------------------------------------------

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp data dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn start_quorix() -> (QuorixNode, TempDataDir, String) {
    let temp = TempDataDir::new("quorix_live_diff_parity");
    let node = QuorixNode::start(NodeConfig {
        node_name: "quorix-live-diff-parity".to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        security_enabled: false,
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start QuorixNode");
    let url = format!("http://{}", node.local_addr());
    (node, temp, url)
}

// ---------------------------------------------------------------------------------------------
// Requests / responses
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Sev {
    Critical,
    High,
    Medium,
    Low,
}

impl Sev {
    const fn label(self) -> &'static str {
        match self {
            Sev::Critical => "CRITICAL",
            Sev::High => "HIGH",
            Sev::Medium => "MEDIUM",
            Sev::Low => "LOW",
        }
    }
}

#[derive(Clone, Debug)]
enum Body {
    None,
    Json(Value),
    /// Raw text sent with `application/json` (used for malformed-JSON probes).
    Raw(String),
    Nd(String),
}

#[derive(Clone, Debug)]
struct Req {
    method: &'static str,
    path: String,
    body: Body,
}

impl Req {
    fn describe(&self) -> String {
        match &self.body {
            Body::None => format!("{} {}", self.method, self.path),
            Body::Json(v) => format!(
                "{} {}\n{}",
                self.method,
                self.path,
                serde_json::to_string_pretty(v).unwrap_or_default()
            ),
            Body::Nd(s) | Body::Raw(s) => {
                format!("{} {}\n{}", self.method, self.path, s.trim_end())
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Resp {
    /// `0` means transport failure (connection refused / timeout / parse failure).
    status: u16,
    body: Value,
    raw: String,
}

impl Resp {
    fn ptr(&self, p: &str) -> Option<&Value> {
        self.body.pointer(p)
    }

    fn u64_at(&self, p: &str) -> Option<u64> {
        self.ptr(p).and_then(Value::as_u64)
    }

    fn str_at(&self, p: &str) -> Option<String> {
        self.ptr(p).and_then(Value::as_str).map(str::to_owned)
    }

    fn view(&self) -> String {
        let text = if self.body.is_string() || self.body.is_null() {
            self.raw.clone()
        } else {
            serde_json::to_string_pretty(&self.body).unwrap_or_else(|_| self.raw.clone())
        };
        let mut out = format!("HTTP {}\n", self.status);
        if text.len() > VIEW_LIMIT {
            let mut cut = VIEW_LIMIT;
            while !text.is_char_boundary(cut) {
                cut -= 1;
            }
            out.push_str(&text[..cut]);
            let _ = write!(out, "\n… [truncated, {} bytes total]", text.len());
        } else {
            out.push_str(&text);
        }
        out
    }
}

async fn send(client: &ConformanceHttpClient, r: &Req) -> Resp {
    let (ct, bytes) = match &r.body {
        Body::None => (None, None),
        Body::Json(v) => (Some("application/json"), Some(v.to_string().into_bytes())),
        Body::Raw(s) => (Some("application/json"), Some(s.clone().into_bytes())),
        Body::Nd(s) => (Some("application/x-ndjson"), Some(s.clone().into_bytes())),
    };
    let mut headers = Vec::new();
    if let Some(ct) = ct {
        headers.push(("content-type".to_owned(), ct.to_owned()));
    }
    match client
        .send(&HttpRequest {
            method: r.method.to_owned(),
            path: r.path.clone(),
            query: Vec::new(),
            headers,
            body: bytes,
        })
        .await
    {
        Ok(resp) => {
            let raw = String::from_utf8_lossy(&resp.body).into_owned();
            let body = if raw.trim().is_empty() {
                Value::Null
            } else {
                serde_json::from_str(&raw).unwrap_or_else(|_| Value::String(raw.clone()))
            };
            Resp {
                status: resp.status,
                body,
                raw,
            }
        }
        Err(e) => Resp {
            status: 0,
            body: Value::Null,
            raw: format!("TRANSPORT ERROR: {e}"),
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Comparison options + deep diff
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Mode {
    /// Status, then (errors) `error.type`, else deep body diff.
    Full,
    /// Status only.
    Status,
    /// Status plus selected JSON pointers.
    Pick(Vec<&'static str>),
}

#[derive(Clone, Debug)]
struct Opt {
    mode: Mode,
    sev: Sev,
    unordered: bool,
    expect_error: bool,
    ignore: Vec<&'static str>,
    /// Global-ignore patterns that this check explicitly wants compared.
    keep: Vec<&'static str>,
}

impl Opt {
    fn full() -> Self {
        Self {
            mode: Mode::Full,
            sev: Sev::Medium,
            unordered: false,
            expect_error: false,
            ignore: Vec::new(),
            keep: Vec::new(),
        }
    }

    fn err() -> Self {
        Self {
            expect_error: true,
            ..Self::full()
        }
    }

    fn status() -> Self {
        Self {
            mode: Mode::Status,
            ..Self::full()
        }
    }

    fn pick(ptrs: &[&'static str]) -> Self {
        Self {
            mode: Mode::Pick(ptrs.to_vec()),
            ..Self::full()
        }
    }

    fn sev(mut self, s: Sev) -> Self {
        self.sev = s;
        self
    }

    fn unordered(mut self) -> Self {
        self.unordered = true;
        self
    }

    fn keep(mut self, pats: &[&'static str]) -> Self {
        self.keep.extend_from_slice(pats);
        self
    }

    fn ignore(mut self, pats: &[&'static str]) -> Self {
        self.ignore.extend_from_slice(pats);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffKind {
    Mismatch,
    MissingInQuorix,
    ExtraInQuorix,
    Status,
    ErrorType,
    Transport,
}

#[derive(Clone, Debug)]
struct Diff {
    path: String,
    kind: DiffKind,
    os: String,
    qx: String,
}

/// Globally volatile / non-deterministic fields that can never be compared.
const GLOBAL_IGNORE: &[&str] = &[
    ".took",
    "._seq_no",
    ".forced_refresh",
    "._scroll_id",
    ".pit_id",
    ".uuid",
    ".index_uuid",
    ".creation_date",
    ".version.created",
    ".reason",
    ".root_cause",
    ".caused_by",
    ".stack_trace",
    ".header",
    ".suppressed",
    "._node",
];

fn normalize_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut in_idx = false;
    for ch in path.chars() {
        match ch {
            '[' => {
                in_idx = true;
                out.push('[');
            }
            ']' => {
                in_idx = false;
                out.push(']');
            }
            c if in_idx && c.is_ascii_digit() => {}
            c => out.push(c),
        }
    }
    out
}

fn is_ignored(path: &str, opt: &Opt) -> bool {
    let norm = normalize_path(path);
    let hit = |pat: &str| {
        pat.strip_prefix('^')
            .map_or_else(|| norm.ends_with(pat), |p| norm.starts_with(p))
    };
    GLOBAL_IGNORE
        .iter()
        .any(|p| hit(p) && !opt.keep.contains(p))
        || opt.ignore.iter().any(|p| hit(p))
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 260 {
        let mut cut = 260;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        format!("{}…", &s[..cut])
    } else {
        s
    }
}

fn numbers_equal(a: &serde_json::Number, b: &serde_json::Number) -> bool {
    if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
        return x == y;
    }
    if let (Some(x), Some(y)) = (a.as_u64(), b.as_u64()) {
        return x == y;
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => {
            if x == y {
                return true;
            }
            let scale = x.abs().max(y.abs()).max(1.0);
            (x - y).abs() <= FLOAT_TOLERANCE * scale
        }
        _ => false,
    }
}

fn sort_by_id(items: &[Value]) -> Vec<Value> {
    let mut v = items.to_vec();
    if v.iter().all(|e| e.get("_id").is_some()) {
        v.sort_by_key(|e| e["_id"].to_string());
    }
    v
}

/// OpenSearch renders the sort value of a doc missing the sort field as a type-specific
/// sentinel (`2147483647`, `"Infinity"`, `9223372036854775807`, ...) while Quorix emits `null`.
/// That single root cause is verified by one dedicated check; elsewhere it is masked.
fn is_missing_sort_sentinel(path: &str, os: &Value, qx: &Value) -> bool {
    if !qx.is_null() || !normalize_path(path).contains(".sort[") {
        return false;
    }
    match os {
        Value::String(s) => s == "Infinity" || s == "-Infinity",
        Value::Number(n) => n.as_f64().is_some_and(|f| f.abs() >= 2_147_483_647.0),
        _ => false,
    }
}

fn diff_val(path: &str, os: &Value, qx: &Value, opt: &Opt, out: &mut Vec<Diff>) {
    if out.len() >= MAX_DIFFS_PER_CHECK || is_ignored(path, opt) {
        return;
    }
    match (os, qx) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, va) in a {
                let p = format!("{path}.{k}");
                match b.get(k) {
                    Some(vb) => diff_val(&p, va, vb, opt, out),
                    None => {
                        if !is_ignored(&p, opt) && out.len() < MAX_DIFFS_PER_CHECK {
                            out.push(Diff {
                                path: p,
                                kind: DiffKind::MissingInQuorix,
                                os: short(va),
                                qx: "<absent>".to_owned(),
                            });
                        }
                    }
                }
            }
            for (k, vb) in b {
                if !a.contains_key(k) {
                    let p = format!("{path}.{k}");
                    if !is_ignored(&p, opt) && out.len() < MAX_DIFFS_PER_CHECK {
                        out.push(Diff {
                            path: p,
                            kind: DiffKind::ExtraInQuorix,
                            os: "<absent>".to_owned(),
                            qx: short(vb),
                        });
                    }
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            let (a, b) = if opt.unordered {
                (sort_by_id(a), sort_by_id(b))
            } else {
                (a.clone(), b.clone())
            };
            if a.len() != b.len() {
                out.push(Diff {
                    path: format!("{path}.length"),
                    kind: DiffKind::Mismatch,
                    os: a.len().to_string(),
                    qx: b.len().to_string(),
                });
            }
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                diff_val(&format!("{path}[{i}]"), x, y, opt, out);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            if !numbers_equal(a, b) {
                out.push(Diff {
                    path: path.to_owned(),
                    kind: DiffKind::Mismatch,
                    os: a.to_string(),
                    qx: b.to_string(),
                });
            }
        }
        _ => {
            if os != qx
                && !(is_missing_sort_sentinel(path, os, qx)
                    && !opt.keep.contains(&".sort_sentinel"))
            {
                out.push(Diff {
                    path: path.to_owned(),
                    kind: DiffKind::Mismatch,
                    os: short(os),
                    qx: short(qx),
                });
            }
        }
    }
}

fn error_type(r: &Resp) -> Option<String> {
    match r.body.get("error") {
        Some(Value::Object(m)) => m.get("type").and_then(Value::as_str).map(str::to_owned),
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn compare(os: &Resp, qx: &Resp, opt: &Opt) -> Vec<Diff> {
    let mut diffs = Vec::new();
    if os.status == 0 || qx.status == 0 {
        if os.status == 0 {
            diffs.push(Diff {
                path: "$transport".to_owned(),
                kind: DiffKind::Transport,
                os: os.raw.clone(),
                qx: format!("HTTP {}", qx.status),
            });
        }
        if qx.status == 0 {
            diffs.push(Diff {
                path: "$transport".to_owned(),
                kind: DiffKind::Transport,
                os: format!("HTTP {}", os.status),
                qx: qx.raw.clone(),
            });
        }
        return diffs;
    }
    if os.status != qx.status {
        diffs.push(Diff {
            path: "$status".to_owned(),
            kind: DiffKind::Status,
            os: os.status.to_string(),
            qx: qx.status.to_string(),
        });
        return diffs;
    }
    if os.status >= 400 {
        let (a, b) = (error_type(os), error_type(qx));
        if a != b {
            diffs.push(Diff {
                path: "$.error.type".to_owned(),
                kind: DiffKind::ErrorType,
                os: format!("{a:?}"),
                qx: format!("{b:?}"),
            });
        }
        return diffs;
    }
    match &opt.mode {
        Mode::Status => {}
        Mode::Full => {
            // HEAD / empty bodies compare equal; text bodies compare as strings.
            diff_val("$", &os.body, &qx.body, opt, &mut diffs);
        }
        Mode::Pick(ptrs) => {
            for p in ptrs {
                match (os.ptr(p), qx.ptr(p)) {
                    (Some(a), Some(b)) => {
                        diff_val(&format!("${}", p.replace('/', ".")), a, b, opt, &mut diffs)
                    }
                    (None, None) => {}
                    (Some(a), None) => diffs.push(Diff {
                        path: format!("${}", p.replace('/', ".")),
                        kind: DiffKind::MissingInQuorix,
                        os: short(a),
                        qx: "<absent>".to_owned(),
                    }),
                    (None, Some(b)) => diffs.push(Diff {
                        path: format!("${}", p.replace('/', ".")),
                        kind: DiffKind::ExtraInQuorix,
                        os: "<absent>".to_owned(),
                        qx: short(b),
                    }),
                }
            }
        }
    }
    diffs
}

fn severity_of(diffs: &[Diff], opt_sev: Sev) -> Option<Sev> {
    diffs
        .iter()
        .map(|d| match d.kind {
            DiffKind::Transport => Sev::Critical,
            DiffKind::Status => opt_sev.min(Sev::High),
            DiffKind::ExtraInQuorix => Sev::Low,
            // Wrong exception *name* with the right status is a compatibility nit, not a data bug.
            DiffKind::ErrorType => opt_sev.max(Sev::Medium),
            _ => opt_sev,
        })
        .min()
}

// ---------------------------------------------------------------------------------------------
// Check context + report model
// ---------------------------------------------------------------------------------------------

struct CheckResult {
    cat: &'static str,
    name: String,
    req_os: String,
    req_qx: Option<String>,
    os_view: String,
    qx_view: String,
    diffs: Vec<Diff>,
    sev: Option<Sev>,
    /// OpenSearch rejected a request that was not expected to fail (test-authoring suspect).
    os_unexpected_error: bool,
}

struct Ctx {
    os: ConformanceHttpClient,
    qx: ConformanceHttpClient,
    cat: &'static str,
    results: Vec<CheckResult>,
    /// Quorix-side create-index fallbacks (unsupported mapping params stripped to avoid cascades).
    degraded: Vec<String>,
}

impl Ctx {
    fn new(os_url: &str, qx_url: &str) -> Self {
        Self {
            os: ConformanceHttpClient::new(os_url).with_timeout(Duration::from_secs(45)),
            qx: ConformanceHttpClient::new(qx_url).with_timeout(Duration::from_secs(45)),
            cat: "00-setup",
            results: Vec::new(),
            degraded: Vec::new(),
        }
    }

    /// When Quorix rejects an index-create body OpenSearch accepted because of an unsupported
    /// mapping/settings parameter, re-create the index on Quorix with that parameter stripped so
    /// the rest of the suite is not drowned in cascading 404s. The original attempt stays
    /// recorded as a mismatch.
    async fn quorix_create_fallback(&mut self, req: &Req, os: &Resp, qx: &Resp) {
        let Body::Json(orig) = &req.body else { return };
        if !(is_index_create(req) && os.status < 300 && (400..500).contains(&qx.status)) {
            return;
        }
        let mut body = orig.clone();
        let mut stripped = Vec::new();
        let mut last = qx.clone();
        for _ in 0..12 {
            let Some(field) = unknown_field(&last.raw).or_else(|| bad_field(&last.raw)) else {
                break;
            };
            if !strip_key(&mut body, &field) {
                break;
            }
            stripped.push(field);
            let retry = Req {
                method: "PUT",
                path: req.path.clone(),
                body: Body::Json(body.clone()),
            };
            last = send(&self.qx, &retry).await;
            if last.status < 300 {
                break;
            }
        }
        if last.status >= 300 {
            // Last resort: drop analysis settings entirely.
            if let Some(m) = body.get_mut("settings").and_then(Value::as_object_mut) {
                m.remove("analysis");
            }
            let retry = Req {
                method: "PUT",
                path: req.path.clone(),
                body: Body::Json(body),
            };
            last = send(&self.qx, &retry).await;
            stripped.push("settings.analysis".to_owned());
        }
        self.degraded.push(format!(
            "`{}`: Quorix rejected the create body; recreated without {:?} (final HTTP {}{})",
            req.path,
            stripped,
            last.status,
            if last.status >= 300 {
                format!(": {}", last.raw.chars().take(400).collect::<String>())
            } else {
                String::new()
            }
        ));
    }

    async fn both(&self, req: &Req) -> (Resp, Resp) {
        let (a, b) = tokio::join!(send(&self.os, req), send(&self.qx, req));
        (a, b)
    }

    fn push(
        &mut self,
        name: &str,
        req_os: &Req,
        req_qx: Option<&Req>,
        os: &Resp,
        qx: &Resp,
        opt: &Opt,
    ) {
        let diffs = compare(os, qx, opt);
        let sev = severity_of(&diffs, opt.sev);
        let os_unexpected_error = !opt.expect_error && os.status >= 400;
        println!(
            "[{}] {} :: {}{}",
            if sev.is_some() { "MISMATCH" } else { "ok" },
            self.cat,
            name,
            sev.map_or_else(String::new, |s| format!(" ({})", s.label()))
        );
        self.results.push(CheckResult {
            cat: self.cat,
            name: name.to_owned(),
            req_os: req_os.describe(),
            req_qx: req_qx.map(Req::describe),
            os_view: os.view(),
            qx_view: qx.view(),
            diffs,
            sev,
            os_unexpected_error,
        });
    }

    /// Same request to both sides, compared per `opt`.
    async fn chk(&mut self, name: &str, req: Req, opt: Opt) -> (Resp, Resp) {
        let (a, b) = self.both(&req).await;
        self.push(name, &req, None, &a, &b, &opt);
        self.quorix_create_fallback(&req, &a, &b).await;
        (a, b)
    }

    /// Distinct per-side requests (e.g. embedding side-specific scroll / PIT ids).
    async fn chk_pair(&mut self, name: &str, os_req: Req, qx_req: Req, opt: Opt) -> (Resp, Resp) {
        let (a, b) = tokio::join!(send(&self.os, &os_req), send(&self.qx, &qx_req));
        self.push(name, &os_req, Some(&qx_req), &a, &b, &opt);
        (a, b)
    }

    async fn j(
        &mut self,
        name: &str,
        method: &'static str,
        path: &str,
        body: Value,
        opt: Opt,
    ) -> (Resp, Resp) {
        self.chk(
            name,
            Req {
                method,
                path: path.to_owned(),
                body: Body::Json(body),
            },
            opt,
        )
        .await
    }

    async fn n(&mut self, name: &str, method: &'static str, path: &str, opt: Opt) -> (Resp, Resp) {
        self.chk(
            name,
            Req {
                method,
                path: path.to_owned(),
                body: Body::None,
            },
            opt,
        )
        .await
    }

    async fn nd(
        &mut self,
        name: &str,
        method: &'static str,
        path: &str,
        body: String,
        opt: Opt,
    ) -> (Resp, Resp) {
        self.chk(
            name,
            Req {
                method,
                path: path.to_owned(),
                body: Body::Nd(body),
            },
            opt,
        )
        .await
    }

    async fn search(&mut self, name: &str, idx: &str, body: Value, opt: Opt) -> (Resp, Resp) {
        self.j(name, "POST", &format!("/{idx}/_search"), body, opt)
            .await
    }

    /// Un-compared helper request (state preparation that is already covered elsewhere).
    async fn quiet(&self, method: &'static str, path: &str, body: Option<Value>) -> (Resp, Resp) {
        let req = Req {
            method,
            path: path.to_owned(),
            body: body.map_or(Body::None, Body::Json),
        };
        self.both(&req).await
    }

    /// Records a hand-evaluated check. Passes when Quorix behaves like OpenSearch (`qx_ok == os_ok`).
    fn custom(
        &mut self,
        name: &str,
        request: &str,
        os_view: String,
        qx_view: String,
        os_ok: bool,
        qx_ok: bool,
        sev: Sev,
        detail: &str,
    ) {
        let mismatch = os_ok != qx_ok;
        let diffs = if mismatch {
            vec![Diff {
                path: "$custom".to_owned(),
                kind: DiffKind::Mismatch,
                os: format!("{os_ok} — {detail}"),
                qx: format!("{qx_ok} — {detail}"),
            }]
        } else {
            Vec::new()
        };
        println!(
            "[{}] {} :: {}",
            if mismatch { "MISMATCH" } else { "ok" },
            self.cat,
            name
        );
        self.results.push(CheckResult {
            cat: self.cat,
            name: name.to_owned(),
            req_os: request.to_owned(),
            req_qx: None,
            os_view,
            qx_view,
            diffs,
            sev: mismatch.then_some(sev),
            os_unexpected_error: !os_ok && !mismatch,
        });
    }
}

fn strip_key(v: &mut Value, key: &str) -> bool {
    let mut removed = false;
    match v {
        Value::Object(m) => {
            if !matches!(key, "type" | "properties" | "mappings" | "settings")
                && m.remove(key).is_some()
            {
                removed = true;
            }
            for child in m.values_mut() {
                removed |= strip_key(child, key);
            }
        }
        Value::Array(a) => {
            for child in a {
                removed |= strip_key(child, key);
            }
        }
        _ => {}
    }
    removed
}

fn unknown_field(raw: &str) -> Option<String> {
    let marker = "unknown field `";
    let start = raw.find(marker)? + marker.len();
    let end = raw[start..].find('`')?;
    Some(raw[start..start + end].to_owned())
}

/// Extracts the offending field name from `... field [name]` style mapper errors.
fn bad_field(raw: &str) -> Option<String> {
    let marker = "field [";
    let start = raw.find(marker)? + marker.len();
    let end = raw[start..].find(']')?;
    Some(raw[start..start + end].rsplit('.').next()?.to_owned())
}

fn is_index_create(req: &Req) -> bool {
    req.method == "PUT"
        && req.path.starts_with("/diff_parity_")
        && !req.path[1..].contains(['/', '?'])
}

async fn poll_count(
    client: &ConformanceHttpClient,
    idx: &str,
    want: u64,
    max: Duration,
) -> (bool, Option<u64>, Duration) {
    let start = Instant::now();
    let mut last = None;
    loop {
        let r = send(
            client,
            &Req {
                method: "GET",
                path: format!("/{idx}/_count"),
                body: Body::None,
            },
        )
        .await;
        last = r.u64_at("/count").or(last);
        if last == Some(want) {
            return (true, last, start.elapsed());
        }
        if start.elapsed() >= max {
            return (false, last, start.elapsed());
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

fn ndjson(lines: &[Value]) -> String {
    let mut s = String::new();
    for l in lines {
        s.push_str(&l.to_string());
        s.push('\n');
    }
    s
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// OpenSearch cleanup (strictly `diff_parity_*`)
// ---------------------------------------------------------------------------------------------

fn ours(name: &str) -> bool {
    name.starts_with(PREFIX) || name.starts_with(".ds-diff_parity_")
}

async fn cleanup_os(client: &ConformanceHttpClient) {
    let get = |path: &str| Req {
        method: "GET",
        path: path.to_owned(),
        body: Body::None,
    };
    let del = |path: String| Req {
        method: "DELETE",
        path,
        body: Body::None,
    };
    // Data streams first (they own backing indices).
    let r = send(client, &get("/_data_stream/diff_parity_*")).await;
    if let Some(arr) = r.body.get("data_streams").and_then(Value::as_array) {
        for ds in arr {
            if let Some(n) = ds
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| n.starts_with(PREFIX))
            {
                send(client, &del(format!("/_data_stream/{n}"))).await;
            }
        }
    }
    for pat in ["diff_parity_*", ".ds-diff_parity_*"] {
        let r = send(
            client,
            &get(&format!(
                "/_cat/indices/{pat}?format=json&h=index&expand_wildcards=all"
            )),
        )
        .await;
        if let Some(arr) = r.body.as_array() {
            for row in arr {
                if let Some(n) = row.get("index").and_then(Value::as_str).filter(|n| ours(n)) {
                    send(client, &del(format!("/{n}"))).await;
                }
            }
        }
    }
    let r = send(client, &get("/_index_template/diff_parity_*")).await;
    if let Some(arr) = r.body.get("index_templates").and_then(Value::as_array) {
        for t in arr {
            if let Some(n) = t
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| n.starts_with(PREFIX))
            {
                send(client, &del(format!("/_index_template/{n}"))).await;
            }
        }
    }
    let r = send(client, &get("/_component_template/diff_parity_*")).await;
    if let Some(arr) = r.body.get("component_templates").and_then(Value::as_array) {
        for t in arr {
            if let Some(n) = t
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| n.starts_with(PREFIX))
            {
                send(client, &del(format!("/_component_template/{n}"))).await;
            }
        }
    }
    for legacy in ["diff_parity_leg"] {
        send(client, &del(format!("/_template/{legacy}"))).await;
    }
    for script in ["diff_parity_s1", "diff_parity_s2"] {
        send(client, &del(format!("/_scripts/{script}"))).await;
    }
}

async fn leftover_os_resources(client: &ConformanceHttpClient) -> usize {
    let r = send(
        client,
        &Req {
            method: "GET",
            path: "/_cat/indices/diff_parity_*,.ds-diff_parity_*?format=json&h=index&expand_wildcards=all"
                .to_owned(),
            body: Body::None,
        },
    )
    .await;
    r.body.as_array().map_or(0, Vec::len)
}

// ---------------------------------------------------------------------------------------------
// 01 — Index lifecycle & maintenance
// ---------------------------------------------------------------------------------------------

fn one_shard() -> Value {
    json!({ "number_of_shards": 1, "number_of_replicas": 0 })
}

async fn cat01_lifecycle(c: &mut Ctx) {
    c.cat = "01-lifecycle";
    let idx = "diff_parity_lc";

    c.j(
        "create index with settings+mappings",
        "PUT",
        &format!("/{idx}"),
        json!({"settings": one_shard(), "mappings": {"properties": {"title": {"type": "text"}, "n": {"type": "integer"}}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "HEAD existing index",
        "HEAD",
        &format!("/{idx}"),
        Opt::status().sev(Sev::High),
    )
    .await;
    c.n(
        "HEAD missing index",
        "HEAD",
        "/diff_parity_lc_missing",
        Opt::status().sev(Sev::High),
    )
    .await;
    c.n(
        "GET index (settings+mappings+aliases)",
        "GET",
        &format!("/{idx}"),
        Opt::full(),
    )
    .await;
    c.j(
        "create index twice",
        "PUT",
        &format!("/{idx}"),
        json!({}),
        Opt::err(),
    )
    .await;
    c.j(
        "create index invalid (uppercase) name",
        "PUT",
        "/Diff_Parity_Upper",
        json!({}),
        Opt::err(),
    )
    .await;
    c.j(
        "create index invalid leading underscore",
        "PUT",
        "/_diff_parity_bad",
        json!({}),
        Opt::err(),
    )
    .await;
    c.j(
        "put mapping add field",
        "PUT",
        &format!("/{idx}/_mapping"),
        json!({"properties": {"tag": {"type": "keyword"}, "obj": {"properties": {"x": {"type": "long"}}}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _mapping after update",
        "GET",
        &format!("/{idx}/_mapping"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "put mapping conflicting type change",
        "PUT",
        &format!("/{idx}/_mapping"),
        json!({"properties": {"n": {"type": "keyword"}}}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _mapping/field/tag",
        "GET",
        &format!("/{idx}/_mapping/field/tag"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _mapping/field/obj.x",
        "GET",
        &format!("/{idx}/_mapping/field/obj.x"),
        Opt::full(),
    )
    .await;
    c.j(
        "put settings (refresh_interval, replicas)",
        "PUT",
        &format!("/{idx}/_settings"),
        json!({"index": {"refresh_interval": "2s", "number_of_replicas": 0}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _settings",
        "GET",
        &format!("/{idx}/_settings"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _settings/index.refresh_interval",
        "GET",
        &format!("/{idx}/_settings/index.refresh_interval"),
        Opt::full(),
    )
    .await;
    c.j(
        "put non-dynamic setting on open index",
        "PUT",
        &format!("/{idx}/_settings"),
        json!({"index": {"number_of_shards": 3}}),
        Opt::err(),
    )
    .await;
    c.j(
        "index a doc",
        "PUT",
        &format!("/{idx}/_doc/1"),
        json!({"title": "hello", "n": 1}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "POST _refresh",
        "POST",
        &format!("/{idx}/_refresh"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _count after refresh",
        "GET",
        &format!("/{idx}/_count"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "POST _flush",
        "POST",
        &format!("/{idx}/_flush"),
        Opt::full(),
    )
    .await;
    c.n(
        "POST _cache/clear",
        "POST",
        &format!("/{idx}/_cache/clear"),
        Opt::full(),
    )
    .await;
    c.n(
        "_cat/indices json",
        "GET",
        &format!("/_cat/indices/{idx}?format=json&h=index,docs.count,pri,rep"),
        Opt::full(),
    )
    .await;
    c.n(
        "_cluster/health/<index>",
        "GET",
        &format!("/_cluster/health/{idx}"),
        Opt::pick(&["/status", "/active_primary_shards", "/timed_out"]),
    )
    .await;
    c.n(
        "refresh missing index",
        "POST",
        "/diff_parity_lc_missing/_refresh",
        Opt::err(),
    )
    .await;
    c.n(
        "GET mapping missing index",
        "GET",
        "/diff_parity_lc_missing/_mapping",
        Opt::err(),
    )
    .await;
    c.n(
        "GET settings missing index",
        "GET",
        "/diff_parity_lc_missing/_settings",
        Opt::err(),
    )
    .await;
    c.n(
        "_close index",
        "POST",
        &format!("/{idx}/_close"),
        Opt::full().ignore(&[".indices"]),
    )
    .await;
    c.search(
        "search closed index",
        idx,
        json!({"query": {"match_all": {}}}),
        Opt::err(),
    )
    .await;
    c.n("_open index", "POST", &format!("/{idx}/_open"), Opt::full())
        .await;
    c.j(
        "write-block then _clone",
        "PUT",
        &format!("/{idx}/_settings"),
        json!({"index.blocks.write": true}),
        Opt::full(),
    )
    .await;
    c.j(
        "_clone index",
        "POST",
        &format!("/{idx}/_clone/diff_parity_lc_clone2"),
        json!({}),
        Opt::full(),
    )
    .await;
    c.n(
        "_count on clone",
        "GET",
        "/diff_parity_lc_clone2/_count",
        Opt::pick(&["/count"]),
    )
    .await;
    c.n(
        "DELETE index",
        "DELETE",
        &format!("/{idx}"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "DELETE index twice",
        "DELETE",
        &format!("/{idx}"),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.n(
        "HEAD deleted index",
        "HEAD",
        &format!("/{idx}"),
        Opt::status(),
    )
    .await;

    // --- refresh_interval auto-refresh (silent no-op detector) ---
    let ri = "diff_parity_lc_ri";
    c.j(
        "create index refresh_interval=1s",
        "PUT",
        &format!("/{ri}"),
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "1s"}}),
        Opt::full(),
    )
    .await;
    c.quiet("PUT", &format!("/{ri}/_doc/1"), Some(json!({"v": 1})))
        .await;
    let (o, q) = tokio::join!(
        poll_count(&c.os, ri, 1, Duration::from_secs(30)),
        poll_count(&c.qx, ri, 1, Duration::from_secs(30))
    );
    c.custom(
        "refresh_interval=1s auto-refreshes without explicit _refresh",
        &format!("PUT /{ri}/_doc/1 (no refresh) then poll GET /{ri}/_count == 1 for 30s"),
        format!("visible={} count={:?} after {:?}", o.0, o.1, o.2),
        format!("visible={} count={:?} after {:?}", q.0, q.1, q.2),
        o.0,
        q.0,
        Sev::High,
        "doc became searchable via periodic refresh",
    );

    let noref = "diff_parity_lc_noref";
    c.j(
        "create index refresh_interval=-1",
        "PUT",
        &format!("/{noref}"),
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"}}),
        Opt::full(),
    )
    .await;
    c.quiet("PUT", &format!("/{noref}/_doc/1"), Some(json!({"v": 1})))
        .await;
    c.n(
        "_refresh makes doc visible",
        "POST",
        &format!("/{noref}/_refresh"),
        Opt::full(),
    )
    .await;
    c.n(
        "_count after explicit refresh",
        "GET",
        &format!("/{noref}/_count"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "enable refresh_interval=1s dynamically",
        "PUT",
        &format!("/{noref}/_settings"),
        json!({"index": {"refresh_interval": "1s"}}),
        Opt::full(),
    )
    .await;
    c.quiet("PUT", &format!("/{noref}/_doc/2"), Some(json!({"v": 2})))
        .await;
    let (o, q) = tokio::join!(
        poll_count(&c.os, noref, 2, Duration::from_secs(30)),
        poll_count(&c.qx, noref, 2, Duration::from_secs(30))
    );
    c.custom(
        "dynamic refresh_interval update takes effect",
        &format!("PUT /{noref}/_settings refresh_interval=1s ; PUT doc 2 ; poll _count == 2"),
        format!("visible={} count={:?} after {:?}", o.0, o.1, o.2),
        format!("visible={} count={:?} after {:?}", q.0, q.1, q.2),
        o.0,
        q.0,
        Sev::High,
        "settings update re-arms the refresh scheduler",
    );
    c.j(
        "?refresh=true makes write immediately visible",
        "PUT",
        &format!("/{noref}/_doc/3?refresh=true"),
        json!({"v": 3}),
        Opt::full(),
    )
    .await;
    c.n(
        "_count after ?refresh=true",
        "GET",
        &format!("/{noref}/_count"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "?refresh=wait_for write",
        "PUT",
        &format!("/{noref}/_doc/4?refresh=wait_for"),
        json!({"v": 4}),
        Opt::full(),
    )
    .await;
    c.n(
        "_count after ?refresh=wait_for",
        "GET",
        &format!("/{noref}/_count"),
        Opt::full().sev(Sev::High),
    )
    .await;

    // --- _forcemerge must actually reduce the segment count ---
    let fm = "diff_parity_lc_fm";
    c.j(
        "create forcemerge index",
        "PUT",
        &format!("/{fm}"),
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"}, "mappings": {"properties": {"k": {"type": "keyword"}, "n": {"type": "integer"}}}}),
        Opt::full(),
    )
    .await;
    for batch in 0..4 {
        let mut lines = Vec::new();
        for i in 0..5 {
            lines.push(json!({"index": {"_id": format!("{}", batch * 5 + i)}}));
            lines.push(json!({"k": format!("k{batch}"), "n": batch * 5 + i}));
        }
        c.quiet_bulk(&format!("/{fm}/_bulk?refresh=true"), &lines)
            .await;
    }
    // delete 3 docs so `docs.deleted` > 0 before the merge
    c.nd(
        "bulk delete 3 docs",
        "POST",
        &format!("/{fm}/_bulk?refresh=true"),
        ndjson(&[
            json!({"delete": {"_id": "0"}}),
            json!({"delete": {"_id": "1"}}),
            json!({"delete": {"_id": "2"}}),
        ]),
        Opt::full().sev(Sev::High),
    )
    .await;
    let seg_stats = |r: &Resp| r.u64_at("/_all/primaries/segments/count");
    let del_stats = |r: &Resp| r.u64_at("/_all/primaries/docs/deleted");
    let (so, sq) = c
        .quiet("GET", &format!("/{fm}/_stats/docs,segments"), None)
        .await;
    let (co, cq) = c
        .quiet("GET", &format!("/_cat/segments/{fm}?format=json"), None)
        .await;
    let cat_rows = |r: &Resp| r.body.as_array().map_or(0, Vec::len);
    c.custom(
        "pre-merge: multiple segments visible in _stats",
        &format!("GET /{fm}/_stats/docs,segments (after 4 refreshed batches)"),
        format!(
            "segments.count={:?} docs.deleted={:?}",
            seg_stats(&so),
            del_stats(&so)
        ),
        format!(
            "segments.count={:?} docs.deleted={:?}",
            seg_stats(&sq),
            del_stats(&sq)
        ),
        seg_stats(&so).unwrap_or(0) > 1,
        seg_stats(&sq).unwrap_or(0) > 1,
        Sev::Medium,
        "more than one segment before merging",
    );
    c.custom(
        "pre-merge: _cat/segments rows",
        &format!("GET /_cat/segments/{fm}?format=json"),
        format!("rows={} status={}", cat_rows(&co), co.status),
        format!("rows={} status={}", cat_rows(&cq), cq.status),
        cat_rows(&co) > 1,
        cat_rows(&cq) > 1,
        Sev::Medium,
        "_cat/segments lists every segment",
    );
    c.custom(
        "pre-merge: docs.deleted tracked in _stats",
        &format!("GET /{fm}/_stats/docs"),
        format!("docs.deleted={:?}", del_stats(&so)),
        format!("docs.deleted={:?}", del_stats(&sq)),
        del_stats(&so).unwrap_or(0) >= 3,
        del_stats(&sq).unwrap_or(0) >= 3,
        Sev::Medium,
        "deleted docs counted until merged away",
    );
    c.n(
        "_forcemerge?max_num_segments=1",
        "POST",
        &format!("/{fm}/_forcemerge?max_num_segments=1"),
        Opt::pick(&["/_shards/failed", "/_shards/total"]).sev(Sev::High),
    )
    .await;
    c.quiet("POST", &format!("/{fm}/_refresh"), None).await;
    let (so, sq) = c
        .quiet("GET", &format!("/{fm}/_stats/docs,segments"), None)
        .await;
    let (co, cq) = c
        .quiet("GET", &format!("/_cat/segments/{fm}?format=json"), None)
        .await;
    c.custom(
        "post-merge: segment count drops to exactly 1 (_stats)",
        &format!("POST /{fm}/_forcemerge?max_num_segments=1 ; GET /{fm}/_stats/docs,segments"),
        format!("segments.count={:?}", seg_stats(&so)),
        format!("segments.count={:?}", seg_stats(&sq)),
        seg_stats(&so) == Some(1),
        seg_stats(&sq) == Some(1),
        Sev::High,
        "forcemerge must merge down to max_num_segments",
    );
    c.custom(
        "post-merge: _cat/segments shows exactly 1 row",
        &format!("GET /_cat/segments/{fm}?format=json"),
        format!("rows={}", cat_rows(&co)),
        format!("rows={}", cat_rows(&cq)),
        cat_rows(&co) == 1,
        cat_rows(&cq) == 1,
        Sev::High,
        "single segment after forcemerge",
    );
    c.custom(
        "post-merge: live doc count preserved (17)",
        &format!("GET /{fm}/_stats/docs"),
        format!(
            "docs.count={:?} docs.deleted={:?}",
            so.u64_at("/_all/primaries/docs/count"),
            del_stats(&so)
        ),
        format!(
            "docs.count={:?} docs.deleted={:?}",
            sq.u64_at("/_all/primaries/docs/count"),
            del_stats(&sq)
        ),
        so.u64_at("/_all/primaries/docs/count") == Some(17),
        sq.u64_at("/_all/primaries/docs/count") == Some(17),
        Sev::High,
        "forcemerge must not lose or resurrect documents",
    );
    c.n(
        "_count after forcemerge",
        "GET",
        &format!("/{fm}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.search(
        "search after forcemerge (terms agg + sort)",
        fm,
        json!({"size": 25, "sort": [{"n": "asc"}], "aggs": {"k": {"terms": {"field": "k", "order": {"_key": "asc"}}}}}),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.n(
        "forcemerge only_expunge_deletes",
        "POST",
        &format!("/{fm}/_forcemerge?only_expunge_deletes=true"),
        Opt::pick(&["/_shards/failed"]),
    )
    .await;
    c.n(
        "forcemerge missing index",
        "POST",
        "/diff_parity_lc_missing/_forcemerge",
        Opt::err(),
    )
    .await;
}

impl Ctx {
    async fn quiet_bulk(&self, path: &str, lines: &[Value]) -> (Resp, Resp) {
        let req = Req {
            method: "POST",
            path: path.to_owned(),
            body: Body::Nd(ndjson(lines)),
        };
        self.both(&req).await
    }
}

async fn cat01b_aliases(c: &mut Ctx) {
    c.cat = "01-aliases";
    let (a, b) = ("diff_parity_al_a", "diff_parity_al_b");
    for (i, name) in [a, b].into_iter().enumerate() {
        c.j(
            &format!("create alias source index {name}"),
            "PUT",
            &format!("/{name}"),
            json!({"settings": one_shard(), "mappings": {"properties": {"grp": {"type": "keyword"}, "n": {"type": "integer"}}}}),
            Opt::full(),
        )
        .await;
        let mut lines = Vec::new();
        for k in 0..4 {
            lines.push(json!({"index": {"_id": format!("{}", i * 10 + k)}}));
            lines.push(json!({"grp": if k % 2 == 0 { "even" } else { "odd" }, "n": i * 10 + k}));
        }
        c.nd(
            "bulk docs for alias index",
            "POST",
            &format!("/{name}/_bulk?refresh=true"),
            ndjson(&lines),
            Opt::full().ignore(&[".items"]),
        )
        .await;
    }
    c.j(
        "_aliases add (filter + write alias + routing)",
        "POST",
        "/_aliases",
        json!({"actions": [
            {"add": {"index": a, "alias": "diff_parity_al_x", "filter": {"term": {"grp": "even"}}}},
            {"add": {"index": a, "alias": "diff_parity_al_w", "is_write_index": true}},
            {"add": {"index": b, "alias": "diff_parity_al_w"}},
            {"add": {"index": a, "alias": "diff_parity_al_multi"}},
            {"add": {"index": b, "alias": "diff_parity_al_multi"}},
            {"add": {"index": a, "alias": "diff_parity_al_r", "routing": "1"}}
        ]}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _alias/<name>",
        "GET",
        "/_alias/diff_parity_al_x",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET <index>/_alias",
        "GET",
        &format!("/{a}/_alias"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _alias/diff_parity_al_* wildcard",
        "GET",
        "/_alias/diff_parity_al_*",
        Opt::full(),
    )
    .await;
    c.n(
        "GET <index>/_alias/<name>",
        "GET",
        &format!("/{a}/_alias/diff_parity_al_w"),
        Opt::full(),
    )
    .await;
    c.n(
        "HEAD existing alias",
        "HEAD",
        "/_alias/diff_parity_al_x",
        Opt::status(),
    )
    .await;
    c.n(
        "HEAD missing alias",
        "HEAD",
        "/_alias/diff_parity_al_nope",
        Opt::status(),
    )
    .await;
    c.n(
        "GET missing alias",
        "GET",
        "/_alias/diff_parity_al_nope",
        Opt::err(),
    )
    .await;
    c.search(
        "search through filtered alias",
        "diff_parity_al_x",
        json!({"sort": [{"n": "asc"}]}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "count through filtered alias",
        "GET",
        "/diff_parity_al_x/_count",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "search through multi-index alias",
        "diff_parity_al_multi",
        json!({"sort": [{"n": "asc"}], "size": 20}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "write through write-index alias",
        "PUT",
        "/diff_parity_al_w/_doc/100?refresh=true",
        json!({"grp": "even", "n": 100}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "doc landed in write index",
        "GET",
        &format!("/{a}/_doc/100"),
        Opt::full(),
    )
    .await;
    c.n(
        "doc NOT in non-write index",
        "GET",
        &format!("/{b}/_doc/100"),
        Opt::full(),
    )
    .await;
    c.j(
        "write through multi-index alias w/o write index",
        "PUT",
        "/diff_parity_al_multi/_doc/200",
        json!({"n": 200}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.j(
        "PUT <index>/_alias/<name>",
        "PUT",
        &format!("/{a}/_alias/diff_parity_al_y"),
        json!({"filter": {"term": {"grp": "odd"}}}),
        Opt::full(),
    )
    .await;
    c.search(
        "search through alias created via PUT _alias",
        "diff_parity_al_y",
        json!({"sort": [{"n": "asc"}]}),
        Opt::full(),
    )
    .await;
    c.j(
        "atomic alias swap (remove+add in one request)",
        "POST",
        "/_aliases",
        json!({"actions": [{"add": {"index": a, "alias": "diff_parity_al_swap"}}]}),
        Opt::full(),
    )
    .await;
    c.search(
        "pre-swap alias target",
        "diff_parity_al_swap",
        json!({"sort": [{"n": "asc"}], "size": 20}),
        Opt::full(),
    )
    .await;
    c.j(
        "atomic alias swap",
        "POST",
        "/_aliases",
        json!({"actions": [
            {"remove": {"index": a, "alias": "diff_parity_al_swap"}},
            {"add": {"index": b, "alias": "diff_parity_al_swap"}}
        ]}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "post-swap alias target",
        "diff_parity_al_swap",
        json!({"sort": [{"n": "asc"}], "size": 20}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "atomic swap with a failing action rolls back everything",
        "POST",
        "/_aliases",
        json!({"actions": [
            {"add": {"index": a, "alias": "diff_parity_al_rollback"}},
            {"add": {"index": "diff_parity_al_missing_index", "alias": "diff_parity_al_rollback"}}
        ]}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.n(
        "alias from failed atomic request must not exist",
        "HEAD",
        "/_alias/diff_parity_al_rollback",
        Opt::status().sev(Sev::High),
    )
    .await;
    c.j("_aliases remove with must_exist on missing alias", "POST", "/_aliases", json!({"actions": [{"remove": {"index": a, "alias": "diff_parity_al_ghost", "must_exist": true}}]}), Opt::err()).await;
    c.j("_aliases add alias to missing index", "POST", "/_aliases", json!({"actions": [{"add": {"index": "diff_parity_al_ghost_idx", "alias": "diff_parity_al_q"}}]}), Opt::err()).await;
    c.n(
        "DELETE <index>/_alias/<name>",
        "DELETE",
        &format!("/{a}/_alias/diff_parity_al_x"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "alias gone after delete",
        "HEAD",
        "/_alias/diff_parity_al_x",
        Opt::status(),
    )
    .await;
    c.n(
        "DELETE missing alias",
        "DELETE",
        &format!("/{a}/_alias/diff_parity_al_ghost"),
        Opt::err(),
    )
    .await;
    c.j(
        "create index with aliases in body",
        "PUT",
        "/diff_parity_al_c",
        json!({"settings": one_shard(), "aliases": {"diff_parity_al_cx": {"filter": {"term": {"grp": "z"}}}}}),
        Opt::full(),
    )
    .await;
    c.n(
        "GET index with alias in body",
        "GET",
        "/diff_parity_al_c/_alias",
        Opt::full(),
    )
    .await;
    c.j(
        "alias delete via remove_index action",
        "POST",
        "/_aliases",
        json!({"actions": [{"remove_index": {"index": "diff_parity_al_c"}}]}),
        Opt::full(),
    )
    .await;
    c.n(
        "remove_index really deleted",
        "HEAD",
        "/diff_parity_al_c",
        Opt::status(),
    )
    .await;
}

async fn cat01c_templates(c: &mut Ctx) {
    c.cat = "01-templates";
    c.j(
        "PUT _component_template (mappings)",
        "PUT",
        "/_component_template/diff_parity_ct1",
        json!({"template": {"mappings": {"properties": {"host": {"type": "keyword"}, "msg": {"type": "text"}}}}, "version": 3, "_meta": {"owner": "parity"}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "PUT _component_template (settings+aliases)",
        "PUT",
        "/_component_template/diff_parity_ct2",
        json!({"template": {"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "7s"}, "aliases": {"diff_parity_tpl_alias": {}}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _component_template/<name>",
        "GET",
        "/_component_template/diff_parity_ct1",
        Opt::full(),
    )
    .await;
    c.n(
        "GET _component_template wildcard",
        "GET",
        "/_component_template/diff_parity_ct*",
        Opt::full().unordered(),
    )
    .await;
    c.n(
        "HEAD _component_template",
        "HEAD",
        "/_component_template/diff_parity_ct1",
        Opt::status(),
    )
    .await;
    c.j(
        "PUT _index_template composed_of",
        "PUT",
        "/_index_template/diff_parity_it",
        json!({
            "index_patterns": ["diff_parity_tpl_*"],
            "priority": 100,
            "composed_of": ["diff_parity_ct1", "diff_parity_ct2"],
            "template": {"mappings": {"properties": {"extra": {"type": "integer"}}, "dynamic_templates": [{"strs": {"match_mapping_type": "string", "mapping": {"type": "keyword"}}}]}},
            "version": 2,
            "_meta": {"d": "x"}
        }),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _index_template/<name>",
        "GET",
        "/_index_template/diff_parity_it",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "HEAD _index_template",
        "HEAD",
        "/_index_template/diff_parity_it",
        Opt::status(),
    )
    .await;
    c.n(
        "GET _index_template missing",
        "GET",
        "/_index_template/diff_parity_none",
        Opt::err(),
    )
    .await;
    c.j(
        "PUT overlapping same-priority template",
        "PUT",
        "/_index_template/diff_parity_it_overlap",
        json!({"index_patterns": ["diff_parity_tpl_*"], "priority": 100, "template": {"settings": {"number_of_shards": 1}}}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.n(
        "_simulate_index",
        "POST",
        "/_index_template/_simulate_index/diff_parity_tpl_1",
        Opt::full().ignore(&[".overlapping"]),
    )
    .await;
    c.j(
        "_simulate with inline template",
        "POST",
        "/_index_template/_simulate",
        json!({"index_patterns": ["diff_parity_sim_*"], "template": {"settings": {"number_of_shards": 1}}}),
        Opt::full(),
    )
    .await;
    c.j(
        "auto-create index matching template via doc",
        "PUT",
        "/diff_parity_tpl_1/_doc/1?refresh=true",
        json!({"host": "h1", "msg": "hello world", "extra": 5, "newstr": "kw"}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "template mappings applied",
        "GET",
        "/diff_parity_tpl_1/_mapping",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "template settings applied",
        "GET",
        "/diff_parity_tpl_1/_settings",
        Opt::pick(&[
            "/diff_parity_tpl_1/settings/index/number_of_shards",
            "/diff_parity_tpl_1/settings/index/number_of_replicas",
            "/diff_parity_tpl_1/settings/index/refresh_interval",
        ])
        .sev(Sev::High),
    )
    .await;
    c.n(
        "template alias applied",
        "GET",
        "/diff_parity_tpl_1/_alias",
        Opt::full(),
    )
    .await;
    c.j(
        "explicit create overrides template settings",
        "PUT",
        "/diff_parity_tpl_2",
        json!({"settings": {"refresh_interval": "11s"}}),
        Opt::full(),
    )
    .await;
    c.n(
        "explicit create merges with template",
        "GET",
        "/diff_parity_tpl_2/_settings/index.refresh_interval",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "delete component template in use",
        "DELETE",
        "/_component_template/diff_parity_ct1",
        Opt::err().sev(Sev::High),
    )
    .await;
    c.j("legacy PUT _template", "PUT", "/_template/diff_parity_leg", json!({"index_patterns": ["diff_parity_legacy_*"], "settings": {"number_of_shards": 1}, "mappings": {"properties": {"z": {"type": "keyword"}}}}), Opt::full()).await;
    c.n(
        "legacy GET _template",
        "GET",
        "/_template/diff_parity_leg",
        Opt::full(),
    )
    .await;
    c.n(
        "DELETE legacy template",
        "DELETE",
        "/_template/diff_parity_leg",
        Opt::full(),
    )
    .await;
    c.n(
        "DELETE _index_template",
        "DELETE",
        "/_index_template/diff_parity_it",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "DELETE _index_template twice",
        "DELETE",
        "/_index_template/diff_parity_it",
        Opt::err(),
    )
    .await;
    c.n(
        "DELETE _component_template 1",
        "DELETE",
        "/_component_template/diff_parity_ct1",
        Opt::full(),
    )
    .await;
    c.n(
        "DELETE _component_template 2",
        "DELETE",
        "/_component_template/diff_parity_ct2",
        Opt::full(),
    )
    .await;
}

async fn cat01d_data_streams(c: &mut Ctx) {
    c.cat = "01-datastream-rollover";
    let ds = "diff_parity_ds";
    c.j(
        "PUT index template with data_stream",
        "PUT",
        "/_index_template/diff_parity_ds_tpl",
        json!({
            "index_patterns": ["diff_parity_ds*"],
            "data_stream": {},
            "priority": 200,
            "template": {
                "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                "mappings": {"properties": {"@timestamp": {"type": "date"}, "msg": {"type": "text"}, "n": {"type": "integer"}}}
            }
        }),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "PUT _data_stream",
        "PUT",
        &format!("/_data_stream/{ds}"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "PUT _data_stream twice",
        "PUT",
        &format!("/_data_stream/{ds}"),
        Opt::err(),
    )
    .await;
    c.n(
        "GET _data_stream/<name>",
        "GET",
        &format!("/_data_stream/{ds}"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _data_stream wildcard",
        "GET",
        "/_data_stream/diff_parity_ds*",
        Opt::full(),
    )
    .await;
    c.j(
        "POST <ds>/_doc (create)",
        "POST",
        &format!("/{ds}/_doc"),
        json!({"@timestamp": "2024-01-01T00:00:00Z", "msg": "first", "n": 1}),
        Opt::full().ignore(&["._id"]).sev(Sev::High),
    )
    .await;
    c.j(
        "PUT <ds>/_doc/1 (index op not allowed)",
        "PUT",
        &format!("/{ds}/_doc/1"),
        json!({"@timestamp": "2024-01-01T00:00:00Z", "msg": "x"}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.j(
        "PUT <ds>/_create/1",
        "PUT",
        &format!("/{ds}/_create/1"),
        json!({"@timestamp": "2024-01-02T00:00:00Z", "msg": "second", "n": 2}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "<ds> doc without @timestamp",
        "POST",
        &format!("/{ds}/_doc"),
        json!({"msg": "no ts"}),
        Opt::err(),
    )
    .await;
    c.nd(
        "<ds> bulk create",
        "POST",
        &format!("/{ds}/_bulk?refresh=true"),
        ndjson(&[
            json!({"create": {"_id": "b1"}}),
            json!({"@timestamp": "2024-01-03T00:00:00Z", "msg": "bulk one", "n": 3}),
            json!({"index": {"_id": "b2"}}),
            json!({"@timestamp": "2024-01-03T00:00:00Z", "msg": "bulk two", "n": 4}),
        ]),
        Opt::full().ignore(&["._id"]).sev(Sev::High),
    )
    .await;
    c.search(
        "search data stream",
        ds,
        json!({"sort": [{"@timestamp": "asc"}, {"n": "asc"}], "size": 20}),
        Opt::full().ignore(&["._id"]).sev(Sev::High),
    )
    .await;
    c.j(
        "<ds>/_rollover dry_run",
        "POST",
        &format!("/{ds}/_rollover?dry_run=true"),
        json!({"conditions": {"max_docs": 1}}),
        Opt::full().ignore(&[".conditions"]).sev(Sev::High),
    )
    .await;
    c.j(
        "<ds>/_rollover unmet condition",
        "POST",
        &format!("/{ds}/_rollover"),
        json!({"conditions": {"max_docs": 1000}}),
        Opt::full().ignore(&[".conditions"]).sev(Sev::High),
    )
    .await;
    c.j(
        "<ds>/_rollover met condition",
        "POST",
        &format!("/{ds}/_rollover"),
        json!({"conditions": {"max_docs": 1}}),
        Opt::full().ignore(&[".conditions"]).sev(Sev::High),
    )
    .await;
    c.n(
        "GET _data_stream after rollover (generation 2)",
        "GET",
        &format!("/{ds}"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "write after rollover lands in new backing index",
        "POST",
        &format!("/{ds}/_doc?refresh=true"),
        json!({"@timestamp": "2024-02-01T00:00:00Z", "msg": "after rollover", "n": 9}),
        Opt::full().ignore(&["._id"]).sev(Sev::High),
    )
    .await;
    c.search("search spans both backing indices", ds, json!({"sort": [{"@timestamp": "asc"}, {"n": "asc"}], "size": 20, "track_total_hits": true}), Opt::full().ignore(&["._id"]).sev(Sev::High)).await;
    c.n(
        "count of backing index 000001",
        "GET",
        &format!("/.ds-{ds}-000001/_count"),
        Opt::full(),
    )
    .await;
    c.n(
        "count of backing index 000002",
        "GET",
        &format!("/.ds-{ds}-000002/_count"),
        Opt::full(),
    )
    .await;
    c.n(
        "_data_stream/_stats",
        "GET",
        &format!("/_data_stream/{ds}/_stats"),
        Opt::pick(&["/data_stream_count", "/backing_indices", "/_shards/total"]),
    )
    .await;
    c.n(
        "DELETE _data_stream",
        "DELETE",
        &format!("/_data_stream/{ds}"),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET deleted data stream",
        "GET",
        &format!("/_data_stream/{ds}"),
        Opt::err(),
    )
    .await;
    c.n(
        "backing index deleted with stream",
        "HEAD",
        &format!("/.ds-{ds}-000001"),
        Opt::status(),
    )
    .await;
    c.n(
        "DELETE data stream template",
        "DELETE",
        "/_index_template/diff_parity_ds_tpl",
        Opt::full(),
    )
    .await;

    // alias-based rollover
    c.j(
        "create rollover index with write alias",
        "PUT",
        "/diff_parity_roll-000001",
        json!({"settings": one_shard(), "aliases": {"diff_parity_roll": {"is_write_index": true}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.nd(
        "rollover docs",
        "POST",
        "/diff_parity_roll/_bulk?refresh=true",
        ndjson(&[
            json!({"index": {"_id": "1"}}),
            json!({"a": 1}),
            json!({"index": {"_id": "2"}}),
            json!({"a": 2}),
        ]),
        Opt::full().ignore(&[".items"]),
    )
    .await;
    c.j(
        "alias rollover dry_run",
        "POST",
        "/diff_parity_roll/_rollover?dry_run=true",
        json!({"conditions": {"max_docs": 2}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "alias rollover unmet",
        "POST",
        "/diff_parity_roll/_rollover",
        json!({"conditions": {"max_docs": 50}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "alias rollover met",
        "POST",
        "/diff_parity_roll/_rollover",
        json!({"conditions": {"max_docs": 2}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "alias after rollover points to new write index",
        "GET",
        "/_alias/diff_parity_roll",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "rollover with explicit new_index name",
        "POST",
        "/diff_parity_roll/_rollover/diff_parity_roll-custom",
        json!({}),
        Opt::full(),
    )
    .await;
    c.j(
        "rollover on missing alias",
        "POST",
        "/diff_parity_roll_ghost/_rollover",
        json!({}),
        Opt::err(),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 02 — CRUD, bulk & optimistic concurrency
// ---------------------------------------------------------------------------------------------

async fn cat02_crud(c: &mut Ctx) {
    c.cat = "02-crud";
    let idx = "diff_parity_crud";
    c.j(
        "create CRUD index",
        "PUT",
        &format!("/{idx}"),
        json!({"settings": one_shard(), "mappings": {"properties": {"title": {"type": "text"}, "qty": {"type": "integer"}, "tags": {"type": "keyword"}, "counter": {"type": "integer"}}}}),
        Opt::full(),
    )
    .await;
    // `_seq_no` / `forced_refresh` are globally masked (they cascade); verify them once, deterministically.
    c.j(
        "create fresh index for seq_no determinism",
        "PUT",
        "/diff_parity_seq",
        json!({"settings": one_shard()}),
        Opt::full(),
    )
    .await;
    for i in 0..3 {
        c.j(
            &format!("fresh index doc #{i}: _seq_no / _primary_term / _version"),
            "PUT",
            &format!("/diff_parity_seq/_doc/{i}"),
            json!({"n": i}),
            Opt::full().keep(&["._seq_no"]).sev(Sev::High),
        )
        .await;
    }
    c.j(
        "overwrite bumps _seq_no and _version",
        "PUT",
        "/diff_parity_seq/_doc/0",
        json!({"n": 100}),
        Opt::full().keep(&["._seq_no"]).sev(Sev::High),
    )
    .await;
    c.n(
        "delete consumes a _seq_no",
        "DELETE",
        "/diff_parity_seq/_doc/1",
        Opt::full().keep(&["._seq_no"]).sev(Sev::High),
    )
    .await;
    c.j(
        "single-doc ?refresh=true reports forced_refresh",
        "PUT",
        "/diff_parity_seq/_doc/9?refresh=true",
        json!({"n": 9}),
        Opt::full()
            .keep(&["._seq_no", ".forced_refresh"])
            .sev(Sev::Low),
    )
    .await;
    c.nd(
        "bulk ?refresh=true reports forced_refresh per item",
        "POST",
        "/diff_parity_seq/_bulk?refresh=true",
        ndjson(&[json!({"index": {"_id": "b1"}}), json!({"n": 1})]),
        Opt::full()
            .keep(&["._seq_no", ".forced_refresh"])
            .sev(Sev::Low),
    )
    .await;
    let h = Sev::High;
    c.j(
        "PUT _doc/1 (created)",
        "PUT",
        &format!("/{idx}/_doc/1"),
        json!({"title": "first", "qty": 1, "tags": ["a"], "counter": 0}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "PUT _doc/1 again (updated, version 2)",
        "PUT",
        &format!("/{idx}/_doc/1"),
        json!({"title": "first v2", "qty": 1, "tags": ["a"], "counter": 0}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "POST _doc auto-id",
        "POST",
        &format!("/{idx}/_doc"),
        json!({"title": "auto"}),
        Opt::full().ignore(&["._id"]).sev(h),
    )
    .await;
    c.n(
        "GET _doc/1",
        "GET",
        &format!("/{idx}/_doc/1"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "GET missing _doc",
        "GET",
        &format!("/{idx}/_doc/nope"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "HEAD existing _doc",
        "HEAD",
        &format!("/{idx}/_doc/1"),
        Opt::status().sev(h),
    )
    .await;
    c.n(
        "HEAD missing _doc",
        "HEAD",
        &format!("/{idx}/_doc/nope"),
        Opt::status().sev(h),
    )
    .await;
    c.n(
        "GET _source/1",
        "GET",
        &format!("/{idx}/_source/1"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _doc/1?_source=title",
        "GET",
        &format!("/{idx}/_doc/1?_source=title"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _doc/1?_source_includes=title,qty",
        "GET",
        &format!("/{idx}/_doc/1?_source_includes=title,qty"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _doc/1?_source_excludes=tags",
        "GET",
        &format!("/{idx}/_doc/1?_source_excludes=tags"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _doc/1?_source=false",
        "GET",
        &format!("/{idx}/_doc/1?_source=false"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _doc on missing index",
        "GET",
        "/diff_parity_crud_ghost/_doc/1",
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "PUT _create/2",
        "PUT",
        &format!("/{idx}/_create/2"),
        json!({"title": "second", "qty": 2}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "PUT _create/2 conflict",
        "PUT",
        &format!("/{idx}/_create/2"),
        json!({"title": "dup"}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "POST _doc/2?op_type=create conflict",
        "POST",
        &format!("/{idx}/_doc/2?op_type=create"),
        json!({"title": "dup"}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "POST _doc auto-id?op_type=create",
        "POST",
        &format!("/{idx}/_doc?op_type=create"),
        json!({"title": "dup"}),
        Opt::full().ignore(&["._id"]),
    )
    .await;

    // optimistic concurrency
    let (o, _q) = c
        .j(
            "OCC seed doc",
            "PUT",
            &format!("/{idx}/_doc/occ"),
            json!({"title": "occ", "qty": 1}),
            Opt::full().sev(h),
        )
        .await;
    let (seq, pt) = (
        o.u64_at("/_seq_no").unwrap_or(0),
        o.u64_at("/_primary_term").unwrap_or(1),
    );
    c.j(
        "OCC update with correct seq_no/primary_term",
        "PUT",
        &format!("/{idx}/_doc/occ?if_seq_no={seq}&if_primary_term={pt}"),
        json!({"title": "occ2", "qty": 2}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "OCC update with stale seq_no -> 409",
        "PUT",
        &format!("/{idx}/_doc/occ?if_seq_no={seq}&if_primary_term={pt}"),
        json!({"title": "occ3", "qty": 3}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "OCC wrong primary_term -> 409",
        "PUT",
        &format!("/{idx}/_doc/occ?if_seq_no={}&if_primary_term=99", seq + 1),
        json!({"title": "occ4"}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "OCC delete with stale seq_no -> 409",
        "DELETE",
        &format!("/{idx}/_doc/occ?if_seq_no={seq}&if_primary_term={pt}"),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "OCC update on missing doc with if_seq_no -> 409",
        "PUT",
        &format!("/{idx}/_doc/occ_missing?if_seq_no=0&if_primary_term=1"),
        json!({"a": 1}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "OCC if_seq_no without if_primary_term -> 400",
        "PUT",
        &format!("/{idx}/_doc/occ?if_seq_no=0"),
        json!({"a": 1}),
        Opt::err(),
    )
    .await;
    c.j(
        "_update with stale if_seq_no -> 409",
        "POST",
        &format!("/{idx}/_update/occ?if_seq_no={seq}&if_primary_term={pt}"),
        json!({"doc": {"qty": 9}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "GET occ doc shows seq_no",
        "GET",
        &format!("/{idx}/_doc/occ"),
        Opt::full().sev(h),
    )
    .await;

    // external versioning
    c.j(
        "external version create",
        "PUT",
        &format!("/{idx}/_doc/ext?version=5&version_type=external"),
        json!({"a": 1}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "external version equal -> 409",
        "PUT",
        &format!("/{idx}/_doc/ext?version=5&version_type=external"),
        json!({"a": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "external version higher",
        "PUT",
        &format!("/{idx}/_doc/ext?version=6&version_type=external"),
        json!({"a": 3}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "external_gte same version",
        "PUT",
        &format!("/{idx}/_doc/ext?version=6&version_type=external_gte"),
        json!({"a": 4}),
        Opt::full(),
    )
    .await;
    c.n(
        "GET ext doc version",
        "GET",
        &format!("/{idx}/_doc/ext"),
        Opt::full(),
    )
    .await;
    c.n(
        "DELETE with external version lower -> 409",
        "DELETE",
        &format!("/{idx}/_doc/ext?version=2&version_type=external"),
        Opt::err(),
    )
    .await;
    c.j(
        "internal version mismatch -> 409",
        "PUT",
        &format!("/{idx}/_doc/1?version=99"),
        json!({"a": 1}),
        Opt::err(),
    )
    .await;

    // _update
    c.j(
        "_update partial doc",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"doc": {"qty": 2}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update same partial doc -> noop",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"doc": {"qty": 2}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update detect_noop=false",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"doc": {"qty": 2}, "detect_noop": false}),
        Opt::full(),
    )
    .await;
    c.j(
        "_update on missing doc -> 404",
        "POST",
        &format!("/{idx}/_update/ghost"),
        json!({"doc": {"x": 1}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_update doc_as_upsert (create)",
        "POST",
        &format!("/{idx}/_update/up1"),
        json!({"doc": {"title": "up"}, "doc_as_upsert": true}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update doc_as_upsert (update)",
        "POST",
        &format!("/{idx}/_update/up1"),
        json!({"doc": {"title": "up2"}, "doc_as_upsert": true}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update with upsert (create)",
        "POST",
        &format!("/{idx}/_update/up2"),
        json!({"doc": {"title": "changed"}, "upsert": {"title": "seed", "counter": 1}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update with upsert (existing -> doc applied)",
        "POST",
        &format!("/{idx}/_update/up2"),
        json!({"doc": {"title": "changed"}, "upsert": {"title": "seed", "counter": 1}}),
        Opt::full(),
    )
    .await;
    c.n(
        "GET up2 after upsert flow",
        "GET",
        &format!("/{idx}/_doc/up2"),
        Opt::full(),
    )
    .await;
    c.j("_update painless script (counter += n)", "POST", &format!("/{idx}/_update/1"), json!({"script": {"source": "ctx._source.counter += params.n", "lang": "painless", "params": {"n": 5}}}), Opt::full().sev(h)).await;
    c.j(
        "_update painless script (list add)",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"script": {"source": "ctx._source.tags.add(params.t)", "params": {"t": "z"}}}),
        Opt::full().sev(h),
    )
    .await;
    c.j("_update painless script (string concat)", "POST", &format!("/{idx}/_update/1"), json!({"script": {"source": "ctx._source.title = ctx._source.title + ' ' + params.s", "params": {"s": "suffix"}}}), Opt::full().sev(h)).await;
    c.j(
        "_update painless script (remove field)",
        "POST",
        &format!("/{idx}/_update/up2"),
        json!({"script": {"source": "ctx._source.remove('counter')"}}),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "GET doc 1 after scripts",
        "GET",
        &format!("/{idx}/_doc/1"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "GET up2 after remove",
        "GET",
        &format!("/{idx}/_doc/up2"),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update script ctx.op=none (noop)",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"script": {"source": "ctx.op = 'none'"}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_update script ctx.op=delete",
        "POST",
        &format!("/{idx}/_update/up1"),
        json!({"script": {"source": "ctx.op = 'delete'"}}),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "doc deleted by script",
        "HEAD",
        &format!("/{idx}/_doc/up1"),
        Opt::status().sev(h),
    )
    .await;
    c.j("_update scripted_upsert", "POST", &format!("/{idx}/_update/su1"), json!({"scripted_upsert": true, "script": {"source": "ctx._source.counter = params.n", "params": {"n": 42}}, "upsert": {}}), Opt::full().sev(h)).await;
    c.j(
        "_update with ?_source=true returns get",
        "POST",
        &format!("/{idx}/_update/1?_source=true"),
        json!({"doc": {"qty": 77}}),
        Opt::full(),
    )
    .await;
    c.j(
        "_update with retry_on_conflict + refresh",
        "POST",
        &format!("/{idx}/_update/1?retry_on_conflict=3&refresh=true"),
        json!({"doc": {"qty": 78}}),
        Opt::full(),
    )
    .await;
    c.j(
        "_update script runtime error",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"script": {"source": "ctx._source.nope.deep.call()"}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_update script compile error",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"script": {"source": "this is not painless ((("}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_update with type-incompatible value -> 400",
        "POST",
        &format!("/{idx}/_update/1"),
        json!({"doc": {"qty": "not-a-number"}}),
        Opt::err().sev(h),
    )
    .await;

    // delete
    c.n(
        "DELETE _doc/2",
        "DELETE",
        &format!("/{idx}/_doc/2"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "DELETE _doc/2 again (not_found)",
        "DELETE",
        &format!("/{idx}/_doc/2"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "DELETE on missing index",
        "DELETE",
        "/diff_parity_crud_ghost/_doc/1",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "DELETE with ?refresh=true",
        "DELETE",
        &format!("/{idx}/_doc/su1?refresh=true"),
        Opt::full(),
    )
    .await;

    // mget
    c.n("refresh", "POST", &format!("/{idx}/_refresh"), Opt::full())
        .await;
    c.j(
        "_mget ids",
        "POST",
        &format!("/{idx}/_mget"),
        json!({"ids": ["1", "occ", "ghost"]}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_mget docs with per-doc _source filter + missing index",
        "POST",
        "/_mget",
        json!({"docs": [{"_index": idx, "_id": "1", "_source": ["title"]}, {"_index": idx, "_id": "occ", "_source": false}, {"_index": "diff_parity_crud_ghost", "_id": "1"}]}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "GET _mget?_source_includes",
        "GET",
        &format!("/{idx}/_mget?_source_includes=qty"),
        json!({"ids": ["1", "occ"]}),
        Opt::full(),
    )
    .await;
    c.j(
        "_mget empty body",
        "POST",
        &format!("/{idx}/_mget"),
        json!({}),
        Opt::err(),
    )
    .await;

    // dynamic mapping result
    c.n(
        "GET _mapping after dynamic docs",
        "GET",
        &format!("/{idx}/_mapping"),
        Opt::full(),
    )
    .await;
    c.n(
        "_count",
        "GET",
        &format!("/{idx}/_count"),
        Opt::full().sev(h),
    )
    .await;

    // bulk
    let bulk = "diff_parity_bulk";
    c.j(
        "create bulk index",
        "PUT",
        &format!("/{bulk}"),
        json!({"settings": one_shard(), "mappings": {"properties": {"qty": {"type": "integer"}, "t": {"type": "text"}}}}),
        Opt::full(),
    )
    .await;
    c.nd(
        "_bulk mixed ops with partial failures",
        "POST",
        &format!("/{bulk}/_bulk?refresh=true"),
        ndjson(&[
            json!({"index": {"_id": "b1"}}),
            json!({"t": "one", "qty": 1}),
            json!({"create": {"_id": "b2"}}),
            json!({"t": "two", "qty": 2}),
            json!({"create": {"_id": "b2"}}),
            json!({"t": "dup", "qty": 22}),
            json!({"update": {"_id": "b1"}}),
            json!({"doc": {"qty": 11}}),
            json!({"update": {"_id": "b99"}}),
            json!({"doc": {"qty": 99}}),
            json!({"update": {"_id": "b1"}}),
            json!({"script": {"source": "ctx._source.qty += 100"}}),
            json!({"update": {"_id": "up_new"}}),
            json!({"doc": {"qty": 5}, "doc_as_upsert": true}),
            json!({"index": {"_id": "bad"}}),
            json!({"qty": "abc"}),
            json!({"delete": {"_id": "b2"}}),
            json!({"delete": {"_id": "b98"}}),
            json!({"index": {"_id": "occ", "if_seq_no": 99, "if_primary_term": 1}}),
            json!({"t": "stale"}),
        ]),
        Opt::full().sev(h),
    )
    .await;
    c.nd(
        "_bulk with auto-generated ids",
        "POST",
        &format!("/{bulk}/_bulk"),
        ndjson(&[
            json!({"index": {}}),
            json!({"t": "auto1"}),
            json!({"create": {}}),
            json!({"t": "auto2"}),
        ]),
        Opt::full().ignore(&["._id"]).sev(h),
    )
    .await;
    c.nd(
        "_bulk default index in action metadata",
        "POST",
        "/_bulk?refresh=true",
        ndjson(&[
            json!({"index": {"_index": bulk, "_id": "m1"}}),
            json!({"t": "meta idx", "qty": 7}),
        ]),
        Opt::full(),
    )
    .await;
    c.nd(
        "_bulk invalid action name -> 400",
        "POST",
        &format!("/{bulk}/_bulk"),
        ndjson(&[json!({"foo": {"_id": "1"}}), json!({"t": "x"})]),
        Opt::err().sev(h),
    )
    .await;
    c.nd(
        "_bulk malformed JSON -> 400",
        "POST",
        &format!("/{bulk}/_bulk"),
        "{\"index\":{}}\n{not json}\n".to_owned(),
        Opt::err().sev(h),
    )
    .await;
    c.nd(
        "_bulk missing document line -> 400",
        "POST",
        &format!("/{bulk}/_bulk"),
        "{\"index\":{\"_id\":\"x\"}}\n".to_owned(),
        Opt::err(),
    )
    .await;
    c.nd(
        "_bulk without trailing newline -> 400",
        "POST",
        &format!("/{bulk}/_bulk"),
        "{\"index\":{\"_id\":\"x\"}}\n{\"t\":\"y\"}".to_owned(),
        Opt::err(),
    )
    .await;
    c.nd(
        "_bulk empty body -> 400",
        "POST",
        &format!("/{bulk}/_bulk"),
        String::new(),
        Opt::err(),
    )
    .await;
    c.nd(
        "_bulk into missing index (auto-create)",
        "POST",
        "/diff_parity_bulk_autocreate/_bulk?refresh=true",
        ndjson(&[json!({"index": {"_id": "1"}}), json!({"a": 1})]),
        Opt::full(),
    )
    .await;
    c.nd(
        "_bulk required_alias missing",
        "POST",
        &format!("/{bulk}/_bulk?require_alias=true"),
        ndjson(&[json!({"index": {"_id": "r1"}}), json!({"a": 1})]),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.search("verify bulk results", bulk, json!({"size": 50, "sort": [{"qty": {"order": "asc", "missing": "_last"}}], "_source": ["qty"]}), Opt::full().unordered().ignore(&["._id", "._score"]).sev(h)).await;
    c.n(
        "verify bulk _count",
        "GET",
        &format!("/{bulk}/_count"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "GET _mapping of bulk index",
        "GET",
        &format!("/{bulk}/_mapping"),
        Opt::full(),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 03 — Mapping, dates & analyzers
// ---------------------------------------------------------------------------------------------

async fn cat03_mapping(c: &mut Ctx) {
    c.cat = "03-mapping";
    let idx = "diff_parity_types";
    c.j(
        "create index with core field types",
        "PUT",
        &format!("/{idx}"),
        json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0, "analysis": {"normalizer": {"lc": {"type": "custom", "filter": ["lowercase"]}}}},
            "mappings": {"properties": {
                "t_text": {"type": "text", "fields": {"kw": {"type": "keyword", "ignore_above": 10}}},
                "t_kw": {"type": "keyword"},
                "t_kwlc": {"type": "keyword", "normalizer": "lc"},
                "t_int": {"type": "integer"}, "t_long": {"type": "long"}, "t_short": {"type": "short"}, "t_byte": {"type": "byte"},
                "t_float": {"type": "float"}, "t_double": {"type": "double"}, "t_half": {"type": "half_float"},
                "t_scaled": {"type": "scaled_float", "scaling_factor": 100},
                "t_bool": {"type": "boolean"}, "t_ip": {"type": "ip"}, "t_geo": {"type": "geo_point"},
                "t_date": {"type": "date"},
                "t_date_custom": {"type": "date", "format": "yyyy/MM/dd HH:mm:ss"},
                "t_date_epoch": {"type": "date", "format": "epoch_millis"},
                "t_date_sec": {"type": "date", "format": "epoch_second"},
                "t_date_multi": {"type": "date", "format": "strict_date_optional_time||epoch_millis||yyyy-MM-dd"},
                "t_nested": {"type": "nested", "properties": {"n1": {"type": "keyword"}, "n2": {"type": "integer"}}},
                "t_obj": {"properties": {"o1": {"type": "keyword"}, "o2": {"properties": {"deep": {"type": "integer"}}}}},
                "t_src": {"type": "text", "copy_to": ["t_cp1", "t_cp2"]}, "t_cp1": {"type": "text"}, "t_cp2": {"type": "keyword"},
                "t_multi": {"type": "text", "fields": {"raw": {"type": "keyword"}, "eng": {"type": "text", "analyzer": "english"}}},
                "t_nullv": {"type": "keyword", "null_value": "NULL_VAL"},
                "t_noindex": {"type": "keyword", "index": false},
                "t_nodv": {"type": "keyword", "doc_values": false},
                "t_malformed": {"type": "integer", "ignore_malformed": true},
                "t_coerce_off": {"type": "integer", "coerce": false}
            }}
        }),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "GET _mapping (types normalised)",
        "GET",
        &format!("/{idx}/_mapping"),
        Opt::full().sev(Sev::High),
    )
    .await;

    let put = |id: &str, body: Value| (format!("/{idx}/_doc/{id}"), body);
    let docs: Vec<(&str, Value, bool)> = vec![
        (
            "v1",
            json!({"t_text": "Hello World", "t_kw": "KeyWord", "t_kwlc": "MiXeD", "t_int": 5, "t_long": 9007199254740993_i64, "t_short": 7, "t_byte": 3, "t_float": 1.5, "t_double": 2.25, "t_half": 0.5, "t_scaled": 3.12159, "t_bool": true, "t_ip": "192.168.0.1", "t_geo": {"lat": 40.7, "lon": -74.0}, "t_date": "2024-01-15T10:30:00Z", "t_obj": {"o1": "a", "o2": {"deep": 4}}, "t_src": "copy me please", "t_multi": "The Running Foxes", "t_nullv": null, "t_noindex": "hidden", "t_nodv": "nodv"}),
            true,
        ),
        (
            "v2_str_numeric",
            json!({"t_int": "42", "t_long": "123456789012", "t_float": "3.5", "t_double": "7.75", "t_bool": "true", "t_short": "8"}),
            true,
        ),
        (
            "v3_arrays",
            json!({"t_int": [1, 2, 3], "t_kw": ["x", "y", "x"], "t_text": ["alpha beta", "gamma"], "t_double": [1.5, 2.5]}),
            true,
        ),
        (
            "v4_nulls",
            json!({"t_int": null, "t_kw": null, "t_text": null, "t_obj": null}),
            true,
        ),
        (
            "v5_dotted",
            json!({"t_obj.o1": "dotted", "t_obj.o2.deep": 9}),
            true,
        ),
        ("v6_empty_array", json!({"t_int": [], "t_kw": []}), true),
        ("v7_int_from_float", json!({"t_int": 1.7}), true),
        ("v8_int_string_float", json!({"t_int": "1.7"}), true),
        ("v9_bool_false_string", json!({"t_bool": "false"}), true),
        ("v10_bool_empty_string", json!({"t_bool": ""}), true),
        ("v11_scaled_round", json!({"t_scaled": 0.005}), true),
        (
            "v12_malformed_ok",
            json!({"t_malformed": "oops", "t_int": 1}),
            true,
        ),
        (
            "v13_long_max",
            json!({"t_long": 9223372036854775807_i64}),
            true,
        ),
        (
            "v14_deep_object_in_keyword",
            json!({"t_kw": {"a": 1}}),
            false,
        ),
        (
            "v15_kw_ignore_above",
            json!({"t_text": "this value is longer than ten chars"}),
            true,
        ),
        ("bad_int_string", json!({"t_int": "abc"}), false),
        (
            "bad_int_overflow",
            json!({"t_int": 3_000_000_000_i64}),
            false,
        ),
        ("bad_byte_overflow", json!({"t_byte": 200}), false),
        ("bad_short_overflow", json!({"t_short": 40000}), false),
        ("bad_bool", json!({"t_bool": "maybe"}), false),
        ("bad_ip", json!({"t_ip": "999.1.1.1"}), false),
        ("bad_geo", json!({"t_geo": "not-a-point"}), false),
        (
            "bad_geo_lat_range",
            json!({"t_geo": {"lat": 100, "lon": 0}}),
            false,
        ),
        ("bad_date", json!({"t_date": "not-a-date"}), false),
        ("bad_coerce_off", json!({"t_coerce_off": "5"}), false),
        ("bad_float_nan", json!({"t_float": "NaN"}), false),
        ("bad_nested_as_scalar", json!({"t_nested": "scalar"}), false),
        ("bad_obj_as_scalar", json!({"t_obj": "scalar"}), false),
    ];
    for (id, body, _) in &docs {
        let (path, b) = put(id, body.clone());
        c.j(
            &format!("index doc {id}"),
            "PUT",
            &path,
            b,
            Opt::full().sev(Sev::High),
        )
        .await;
    }
    // geo formats
    for (id, val) in [
        ("g_obj", json!({"lat": 41.12, "lon": -71.34})),
        ("g_arr", json!([-71.34, 41.12])),
        ("g_str", json!("41.12,-71.34")),
        ("g_hash", json!("drm3btev3e86")),
        ("g_wkt", json!("POINT (-71.34 41.12)")),
        (
            "g_geojson",
            json!({"type": "Point", "coordinates": [-71.34, 41.12]}),
        ),
        ("g_obj_str", json!({"lat": "41.12", "lon": "-71.34"})),
        (
            "g_multi",
            json!([{"lat": 1.0, "lon": 2.0}, {"lat": 3.0, "lon": 4.0}]),
        ),
    ] {
        c.j(
            &format!("geo_point format {id}"),
            "PUT",
            &format!("/{idx}/_doc/{id}"),
            json!({ "t_geo": val }),
            Opt::full().sev(Sev::High),
        )
        .await;
    }
    for (id, val) in [
        ("ip4", "10.1.2.3"),
        ("ip6", "2001:db8::ff00:42:8329"),
        ("ip6_short", "::1"),
        ("ip_cidr", "10.0.0.0/8"),
        ("ip_mapped", "::ffff:1.2.3.4"),
    ] {
        c.j(
            &format!("ip value {id}"),
            "PUT",
            &format!("/{idx}/_doc/{id}"),
            json!({ "t_ip": val }),
            Opt::full(),
        )
        .await;
    }
    for (id, body) in [
        (
            "n1",
            json!({"t_nested": [{"n1": "a", "n2": 1}, {"n1": "b", "n2": 2}]}),
        ),
        ("n2", json!({"t_nested": {"n1": "solo", "n2": 3}})),
        ("n3", json!({"t_nested": []})),
    ] {
        c.j(
            &format!("nested doc {id}"),
            "PUT",
            &format!("/{idx}/_doc/{id}"),
            body,
            Opt::full(),
        )
        .await;
    }
    // dates
    let date_cases: Vec<(&str, Value)> = vec![
        ("d_z", json!("2024-01-15T10:30:00Z")),
        ("d_plus0000", json!("2024-01-15T10:30:00+00:00")),
        ("d_plus00", json!("2024-01-15T10:30:00+00")),
        ("d_plus0000_nocolon", json!("2024-01-15T10:30:00+0000")),
        ("d_millis", json!("2024-01-15T10:30:00.123Z")),
        ("d_micros", json!("2024-01-15T10:30:00.123456Z")),
        ("d_nanos", json!("2024-01-15T10:30:00.123456789Z")),
        ("d_one_digit_frac", json!("2024-01-15T10:30:00.1Z")),
        ("d_plus0530", json!("2024-01-15T10:30:00+05:30")),
        ("d_minus08", json!("2024-01-15T10:30:00-08:00")),
        ("d_no_seconds", json!("2024-01-15T10:30Z")),
        ("d_hour_only", json!("2024-01-15T10")),
        ("d_no_zone", json!("2024-01-15T10:30:00")),
        ("d_date_only", json!("2024-01-15")),
        ("d_year_month", json!("2024-01")),
        ("d_year_only", json!("2024")),
        ("d_space_sep", json!("2024-01-15 10:30:00")),
        ("d_epoch_num", json!(1_705_314_600_000_i64)),
        ("d_epoch_str", json!("1705314600000")),
        ("d_epoch_small", json!(1_705_314_600)),
        ("d_epoch_negative", json!(-1000)),
        ("d_bad_unpadded", json!("2024-1-5")),
        ("d_bad_hour", json!("2024-01-15T25:00:00Z")),
        ("d_bad_day", json!("2024-02-30")),
        ("d_leap", json!("2024-02-29T00:00:00Z")),
        ("d_non_leap", json!("2023-02-29T00:00:00Z")),
        ("d_array", json!(["2024-01-15", "2024-02-15T00:00:00Z"])),
        ("d_null", Value::Null),
        ("d_year_9999", json!("9999-12-31T23:59:59Z")),
        ("d_year_negative", json!("-0001-01-01T00:00:00Z")),
        ("d_leap_second", json!("2016-12-31T23:59:60Z")),
    ];
    for (id, v) in &date_cases {
        c.j(
            &format!("date value {id}"),
            "PUT",
            &format!("/{idx}/_doc/{id}"),
            json!({ "t_date": v }),
            Opt::full().sev(Sev::High),
        )
        .await;
    }
    for (id, body) in [
        ("dc_ok", json!({"t_date_custom": "2024/01/15 10:30:00"})),
        (
            "dc_iso_rejected",
            json!({"t_date_custom": "2024-01-15T10:30:00Z"}),
        ),
        ("de_ok", json!({"t_date_epoch": 1_705_314_600_000_i64})),
        ("de_str", json!({"t_date_epoch": "1705314600000"})),
        ("de_iso_rejected", json!({"t_date_epoch": "2024-01-15"})),
        ("ds_ok", json!({"t_date_sec": 1_705_314_600})),
        ("dm_iso", json!({"t_date_multi": "2024-01-15T10:30:00Z"})),
        ("dm_epoch", json!({"t_date_multi": 1_705_314_600_000_i64})),
        ("dm_ymd", json!({"t_date_multi": "2024-01-15"})),
    ] {
        c.j(
            &format!("custom date format {id}"),
            "PUT",
            &format!("/{idx}/_doc/{id}"),
            body,
            Opt::full().sev(Sev::High),
        )
        .await;
    }
    c.n(
        "refresh types index",
        "POST",
        &format!("/{idx}/_refresh"),
        Opt::full(),
    )
    .await;
    c.n(
        "GET _mapping after all docs",
        "GET",
        &format!("/{idx}/_mapping"),
        Opt::full(),
    )
    .await;
    c.search(
        "sort/docvalues across date representations",
        idx,
        json!({"size": 100, "query": {"exists": {"field": "t_date"}}, "_source": false, "sort": [{"t_date": "asc"}, {"t_int": {"order": "asc", "missing": "_last"}}], "docvalue_fields": [{"field": "t_date", "format": "strict_date_optional_time_nanos"}, {"field": "t_date", "format": "epoch_millis"}]}),
        Opt::full().sev(Sev::High).ignore(&["._score"]).unordered(),
    )
    .await;
    c.search(
        "fields API formats date values",
        idx,
        json!({"size": 100, "query": {"exists": {"field": "t_date"}}, "_source": false, "fields": [{"field": "t_date"}, {"field": "t_date", "format": "yyyy-MM-dd HH:mm:ss.SSS"}], "sort": [{"t_date": "asc"}]}),
        Opt::full().ignore(&["._score"]).unordered(),
    )
    .await;
    c.search("range on date with offset", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_date": {"gte": "2024-01-15T10:30:00+05:30", "lte": "2024-01-15T10:30:00.200Z"}}}, "sort": [{"t_date": "asc"}]}), Opt::full().ignore(&["._score"]).unordered().sev(Sev::High)).await;
    c.search("range on date with format + time_zone", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_date": {"gte": "15/01/2024", "lt": "16/01/2024", "format": "dd/MM/yyyy", "time_zone": "+05:00"}}}}), Opt::full().ignore(&["._score"]).unordered().sev(Sev::High)).await;
    c.search("range on date with date math", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_date": {"gte": "2024-01-01||+14d/d", "lt": "2024-01-16||/d"}}}}), Opt::full().ignore(&["._score"]).unordered()).await;
    c.search("custom-format date range", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_date_custom": {"gte": "2024/01/01 00:00:00"}}}}), Opt::full().ignore(&["._score"])).await;
    c.search("epoch_second date docvalues", idx, json!({"size": 100, "_source": false, "query": {"exists": {"field": "t_date_sec"}}, "docvalue_fields": [{"field": "t_date_sec", "format": "epoch_second"}, {"field": "t_date_sec"}]}), Opt::full().ignore(&["._score"])).await;
    c.search("geo_point fields formats", idx, json!({"size": 100, "_source": false, "query": {"exists": {"field": "t_geo"}}, "fields": ["t_geo"], "sort": [{"_geo_distance": {"t_geo": {"lat": 41.0, "lon": -71.0}, "order": "asc", "unit": "km"}}]}), Opt::full().ignore(&["._score"]).unordered().sev(Sev::High)).await;
    c.search("geo_distance filter", idx, json!({"size": 100, "_source": false, "query": {"geo_distance": {"distance": "10km", "t_geo": {"lat": 41.12, "lon": -71.34}}}}), Opt::full().ignore(&["._score"]).unordered().sev(Sev::High)).await;
    c.search(
        "ip term cidr",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_ip": "192.168.0.0/16"}}}),
        Opt::full().ignore(&["._score"]).unordered(),
    )
    .await;
    c.search("ip range", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_ip": {"gte": "10.0.0.0", "lte": "10.255.255.255"}}}}), Opt::full().ignore(&["._score"]).unordered()).await;
    c.search("ip sort asc (v4/v6 mixed)", idx, json!({"size": 100, "_source": false, "query": {"exists": {"field": "t_ip"}}, "sort": [{"t_ip": "asc"}]}), Opt::full().ignore(&["._score"]).unordered()).await;
    c.search("nested query on t_nested", idx, json!({"size": 100, "_source": false, "query": {"nested": {"path": "t_nested", "query": {"bool": {"must": [{"term": {"t_nested.n1": "a"}}, {"term": {"t_nested.n2": 1}}]}}}}}), Opt::full().sev(Sev::High)).await;
    c.search("nested cross-object must not match", idx, json!({"size": 100, "_source": false, "query": {"nested": {"path": "t_nested", "query": {"bool": {"must": [{"term": {"t_nested.n1": "a"}}, {"term": {"t_nested.n2": 2}}]}}}}}), Opt::full().sev(Sev::High)).await;
    c.search(
        "copy_to target searchable",
        idx,
        json!({"size": 100, "_source": false, "query": {"match": {"t_cp1": "copy"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "copy_to keyword target",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_cp2": "copy me please"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search("multi-field raw keyword", idx, json!({"size": 100, "_source": false, "query": {"term": {"t_multi.raw": "The Running Foxes"}}}), Opt::full().sev(Sev::High)).await;
    c.search(
        "multi-field english analyzer stems",
        idx,
        json!({"size": 100, "_source": false, "query": {"match": {"t_multi.eng": "fox run"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search("keyword ignore_above not indexed", idx, json!({"size": 100, "_source": false, "query": {"exists": {"field": "t_text.kw"}}, "sort": [{"_doc": "asc"}]}), Opt::full().ignore(&["._score"]).unordered()).await;
    c.search(
        "keyword normalizer lowercases",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_kwlc": "mixed"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "keyword without normalizer is case-sensitive",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_kw": "keyword"}}}),
        Opt::full(),
    )
    .await;
    c.search(
        "null_value substitution",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_nullv": "NULL_VAL"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "index:false field is not searchable -> 400",
        idx,
        json!({"query": {"term": {"t_noindex": "hidden"}}}),
        Opt::err(),
    )
    .await;
    c.search(
        "doc_values:false field sort -> 400",
        idx,
        json!({"sort": ["t_nodv"]}),
        Opt::err(),
    )
    .await;
    c.search(
        "ignore_malformed docs excluded from range",
        idx,
        json!({"size": 100, "_source": false, "query": {"range": {"t_malformed": {"gte": 0}}}}),
        Opt::full(),
    )
    .await;
    c.search(
        "_ignored metadata field",
        idx,
        json!({"size": 100, "_source": false, "query": {"exists": {"field": "_ignored"}}}),
        Opt::full().ignore(&["._score"]).unordered(),
    )
    .await;
    c.search(
        "integer from fractional float truncates",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_int": 1}}}),
        Opt::full().ignore(&["._score"]).unordered(),
    )
    .await;
    c.search(
        "scaled_float rounding",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_scaled": 3.12}}}),
        Opt::full().ignore(&["._score"]),
    )
    .await;
    c.search("long precision 2^53+1", idx, json!({"size": 100, "query": {"term": {"t_long": 9_007_199_254_740_993_i64}}, "_source": ["t_long"]}), Opt::full().sev(Sev::High).ignore(&["._score"])).await;
    c.search("long max value range", idx, json!({"size": 100, "_source": false, "query": {"range": {"t_long": {"gte": 9_223_372_036_854_775_000_i64}}}}), Opt::full().ignore(&["._score"])).await;
    c.search(
        "boolean string coercion",
        idx,
        json!({"size": 100, "_source": false, "query": {"term": {"t_bool": true}}}),
        Opt::full().ignore(&["._score"]).unordered().sev(Sev::High),
    )
    .await;
    c.search("sort on keyword with missing", idx, json!({"size": 100, "_source": false, "query": {"exists": {"field": "t_kw"}}, "sort": [{"t_kw": {"order": "desc", "missing": "_first"}}]}), Opt::full().ignore(&["._score"]).unordered()).await;

    // dynamic mapping inference
    c.j(
        "dynamic mapping inference doc",
        "PUT",
        "/diff_parity_dyn/_doc/1?refresh=true",
        json!({"s": "plain string", "s_date": "2024-01-01", "s_date2": "2024-01-01T00:00:00Z", "s_num": "123", "i": 12, "l": 12345678901_i64, "f": 1.5, "b": true, "arr_i": [1, 2], "obj": {"inner": "v", "n": 1}, "arr_obj": [{"a": 1}, {"a": 2}], "nul": null, "empty": [], "geo_like": {"lat": 1, "lon": 2}, "long_str": "x".repeat(300), "s_bool": "true", "dotted.name": 5}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "dynamic mapping result",
        "GET",
        "/diff_parity_dyn/_mapping",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "dynamic: strict index",
        "PUT",
        "/diff_parity_dyn_strict",
        json!({"settings": one_shard(), "mappings": {"dynamic": "strict", "properties": {"a": {"type": "keyword"}}}}),
        Opt::full(),
    )
    .await;
    c.j(
        "dynamic strict rejects new field",
        "PUT",
        "/diff_parity_dyn_strict/_doc/1",
        json!({"a": "x", "b": 1}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.j(
        "dynamic strict accepts mapped field",
        "PUT",
        "/diff_parity_dyn_strict/_doc/2",
        json!({"a": "x"}),
        Opt::full(),
    )
    .await;
    c.j(
        "dynamic: false index",
        "PUT",
        "/diff_parity_dyn_false",
        json!({"settings": one_shard(), "mappings": {"dynamic": false, "properties": {"a": {"type": "keyword"}}}}),
        Opt::full(),
    )
    .await;
    c.j(
        "dynamic false keeps _source, skips indexing",
        "PUT",
        "/diff_parity_dyn_false/_doc/1?refresh=true",
        json!({"a": "x", "b": "unmapped"}),
        Opt::full(),
    )
    .await;
    c.search(
        "dynamic false: unmapped field not searchable",
        "diff_parity_dyn_false",
        json!({"query": {"match": {"b": "unmapped"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "dynamic false: mapping unchanged",
        "GET",
        "/diff_parity_dyn_false/_mapping",
        Opt::full(),
    )
    .await;
    c.j(
        "dynamic_templates + numeric_detection + date_detection off",
        "PUT",
        "/diff_parity_dyn_tpl",
        json!({"settings": one_shard(), "mappings": {"numeric_detection": true, "date_detection": false, "dynamic_templates": [
            {"ips": {"match": "*_ip", "mapping": {"type": "ip"}}},
            {"path_kw": {"path_match": "labels.*", "mapping": {"type": "keyword"}}},
            {"longs_as_float": {"match_mapping_type": "long", "match": "price_*", "mapping": {"type": "double"}}},
            {"strings_text": {"match_mapping_type": "string", "mapping": {"type": "text", "fields": {"raw": {"type": "keyword", "ignore_above": 64}}}}}
        ]}}),
        Opt::full(),
    )
    .await;
    c.j("dynamic_templates doc", "PUT", "/diff_parity_dyn_tpl/_doc/1?refresh=true", json!({"src_ip": "10.0.0.1", "labels": {"env": "prod", "tier": "web"}, "price_x": 5, "num_str": "42", "when": "2024-01-01", "txt": "hello"}), Opt::full().sev(Sev::High)).await;
    c.n(
        "dynamic_templates mapping result",
        "GET",
        "/diff_parity_dyn_tpl/_mapping",
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j("explicit mapping: field limit exceeded", "PUT", "/diff_parity_dyn_limit", json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "index.mapping.total_fields.limit": 3}}), Opt::full()).await;
    c.j(
        "total_fields.limit enforced",
        "PUT",
        "/diff_parity_dyn_limit/_doc/1",
        json!({"a": 1, "b": 2, "c": 3, "d": 4}),
        Opt::err().sev(Sev::High),
    )
    .await;
    c.j(
        "mapping with invalid type -> 400",
        "PUT",
        "/diff_parity_bad_type",
        json!({"mappings": {"properties": {"x": {"type": "nonsense"}}}}),
        Opt::err(),
    )
    .await;
    c.j(
        "mapping with unknown param -> 400",
        "PUT",
        "/diff_parity_bad_param",
        json!({"mappings": {"properties": {"x": {"type": "keyword", "nonsense_param": 1}}}}),
        Opt::err(),
    )
    .await;

    // exotic field types, one index each so unsupported ones do not poison the rest
    let probes: Vec<(&str, Value, Value)> = vec![
        (
            "unsigned_long",
            json!({"type": "unsigned_long"}),
            json!(18446744073709551615_u64),
        ),
        (
            "wildcard",
            json!({"type": "wildcard"}),
            json!("some/path/value"),
        ),
        (
            "constant_keyword",
            json!({"type": "constant_keyword", "value": "const"}),
            json!("const"),
        ),
        (
            "flat_object",
            json!({"type": "flat_object"}),
            json!({"a": {"b": "c"}, "d": 1}),
        ),
        (
            "search_as_you_type",
            json!({"type": "search_as_you_type"}),
            json!("quick brown fox"),
        ),
        (
            "token_count",
            json!({"type": "token_count", "analyzer": "standard"}),
            json!("one two three"),
        ),
        ("rank_feature", json!({"type": "rank_feature"}), json!(3.5)),
        (
            "binary",
            json!({"type": "binary"}),
            json!("U29tZSBiaW5hcnkgYmxvYg=="),
        ),
        (
            "integer_range",
            json!({"type": "integer_range"}),
            json!({"gte": 1, "lte": 10}),
        ),
        (
            "date_range",
            json!({"type": "date_range"}),
            json!({"gte": "2024-01-01", "lt": "2024-02-01"}),
        ),
        ("ip_range", json!({"type": "ip_range"}), json!("10.0.0.0/8")),
        (
            "geo_shape",
            json!({"type": "geo_shape"}),
            json!({"type": "point", "coordinates": [10.0, 20.0]}),
        ),
        (
            "date_nanos",
            json!({"type": "date_nanos"}),
            json!("2024-01-15T10:30:00.123456789Z"),
        ),
        ("half_float", json!({"type": "half_float"}), json!(65504.0)),
        (
            "alias_field",
            json!({"type": "alias", "path": "real"}),
            json!(null),
        ),
        (
            "xy_point",
            json!({"type": "xy_point"}),
            json!({"x": 1.5, "y": 2.5}),
        ),
        (
            "semantic_text_like_object",
            json!({"type": "object", "enabled": false}),
            json!({"anything": [1, 2, 3]}),
        ),
    ];
    for (name, mapping, sample) in probes {
        let pidx = format!("diff_parity_ty_{}", name.replace('_', "-"));
        let mut props = obj(json!({"f": mapping}));
        if name == "alias_field" {
            props.insert("real".into(), json!({"type": "keyword"}));
        }
        c.j(
            &format!("probe type `{name}` create"),
            "PUT",
            &format!("/{pidx}"),
            json!({"settings": one_shard(), "mappings": {"properties": Value::Object(props)}}),
            Opt::full().sev(Sev::Medium),
        )
        .await;
        c.n(
            &format!("probe type `{name}` GET mapping"),
            "GET",
            &format!("/{pidx}/_mapping"),
            Opt::full(),
        )
        .await;
        let body = if name == "alias_field" {
            json!({"real": "v"})
        } else {
            json!({"f": sample})
        };
        c.j(
            &format!("probe type `{name}` index doc"),
            "PUT",
            &format!("/{pidx}/_doc/1?refresh=true"),
            body,
            Opt::full().sev(Sev::Medium),
        )
        .await;
        c.search(
            &format!("probe type `{name}` exists query"),
            &pidx,
            json!({"query": {"exists": {"field": "f"}}, "fields": ["f"]}),
            Opt::full().sev(Sev::Medium),
        )
        .await;
    }
}

async fn cat03b_analyzers(c: &mut Ctx) {
    c.cat = "03-analyzers";
    let texts = [
        "The Quick Brown Fox's jumped over 2 lazy-dogs, café Münster! user@example.com http://x.io/a?b=1",
        "İstanbul ışık IJssel ǅ ß ﬁne naïve résumé 日本語のテキスト 😀 CamelCaseWord snake_case_word v1.2.3 3.14",
        "Running runners ran quickly; the foxes were jumping; better, best",
    ];
    for an in [
        "standard",
        "english",
        "keyword",
        "whitespace",
        "snowball",
        "simple",
        "stop",
        "classic",
        "turkish",
        "german",
        "french",
        "russian",
        "cjk",
        "pattern",
        "fingerprint",
        "arabic",
    ] {
        for (i, t) in texts.iter().enumerate() {
            c.j(
                &format!("_analyze analyzer={an} text#{i}"),
                "POST",
                "/_analyze",
                json!({"analyzer": an, "text": t}),
                Opt::full().sev(Sev::High),
            )
            .await;
        }
    }
    for (name, body) in [
        (
            "standard tokenizer + lowercase+asciifolding",
            json!({"tokenizer": "standard", "filter": ["lowercase", "asciifolding"], "text": "Café RÉSUMÉ Naïve"}),
        ),
        (
            "edge_ngram tokenizer",
            json!({"tokenizer": {"type": "edge_ngram", "min_gram": 2, "max_gram": 4, "token_chars": ["letter"]}, "text": "Quick Fox"}),
        ),
        (
            "ngram tokenizer",
            json!({"tokenizer": {"type": "ngram", "min_gram": 2, "max_gram": 3}, "text": "fox"}),
        ),
        (
            "html_strip char_filter",
            json!({"tokenizer": "standard", "char_filter": ["html_strip"], "text": "<p>Hello &amp; <b>World</b></p>"}),
        ),
        (
            "mapping char_filter",
            json!({"tokenizer": "standard", "char_filter": [{"type": "mapping", "mappings": ["ph => f", "q => k"]}], "text": "phone quick"}),
        ),
        (
            "pattern_replace char_filter",
            json!({"tokenizer": "standard", "char_filter": [{"type": "pattern_replace", "pattern": "(\\d+)", "replacement": "#"}], "text": "abc 123 def 45"}),
        ),
        (
            "stop filter custom",
            json!({"tokenizer": "standard", "filter": [{"type": "stop", "stopwords": ["quick", "the"]}], "text": "the quick brown fox"}),
        ),
        (
            "synonym filter inline",
            json!({"tokenizer": "standard", "filter": [{"type": "synonym", "synonyms": ["quick, fast", "fox => wolf"]}], "text": "quick fox"}),
        ),
        (
            "shingle filter",
            json!({"tokenizer": "standard", "filter": [{"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3}], "text": "a b c"}),
        ),
        (
            "porter_stem + lowercase",
            json!({"tokenizer": "standard", "filter": ["lowercase", "porter_stem"], "text": "Running Quickly Foxes"}),
        ),
        (
            "word_delimiter_graph",
            json!({"tokenizer": "whitespace", "filter": ["word_delimiter_graph"], "text": "Wi-Fi PowerShot500 camelCase"}),
        ),
        (
            "unique + reverse",
            json!({"tokenizer": "standard", "filter": ["unique", "reverse"], "text": "a b a c"}),
        ),
        (
            "length filter",
            json!({"tokenizer": "standard", "filter": [{"type": "length", "min": 3, "max": 5}], "text": "a abc abcdef abcde"}),
        ),
        (
            "trim + truncate",
            json!({"tokenizer": "keyword", "filter": ["trim", {"type": "truncate", "length": 4}], "text": "  abcdefgh  "}),
        ),
        (
            "uax_url_email tokenizer",
            json!({"tokenizer": "uax_url_email", "text": "mail me@x.org or http://a.b/c"}),
        ),
        (
            "letter tokenizer",
            json!({"tokenizer": "letter", "text": "abc123def-ghi"}),
        ),
        (
            "path_hierarchy tokenizer",
            json!({"tokenizer": "path_hierarchy", "text": "/a/b/c"}),
        ),
        (
            "pattern tokenizer",
            json!({"tokenizer": {"type": "pattern", "pattern": ","}, "text": "a,b,,c"}),
        ),
        (
            "classic tokenizer",
            json!({"tokenizer": "classic", "text": "e-mail 3.14 U.S.A. foo_bar"}),
        ),
        (
            "keyword analyzer text array",
            json!({"analyzer": "standard", "text": ["first value", "second value"]}),
        ),
        (
            "explain=true",
            json!({"analyzer": "standard", "text": "Quick Fox", "explain": true}),
        ),
        (
            "attributes filter",
            json!({"analyzer": "standard", "text": "Quick", "explain": true, "attributes": ["keyword"]}),
        ),
        (
            "max_token_length",
            json!({"tokenizer": {"type": "standard", "max_token_length": 4}, "text": "abcdefghij kl"}),
        ),
        (
            "unknown analyzer -> 400",
            json!({"analyzer": "nonexistent", "text": "x"}),
        ),
        ("missing text -> 400", json!({"analyzer": "standard"})),
        ("empty text", json!({"analyzer": "standard", "text": ""})),
    ] {
        c.j(
            &format!("_analyze {name}"),
            "POST",
            "/_analyze",
            body,
            Opt::full().sev(Sev::High),
        )
        .await;
    }
    c.j(
        "GET _analyze with body",
        "GET",
        "/_analyze",
        json!({"analyzer": "standard", "text": "get style"}),
        Opt::full(),
    )
    .await;
    // index-bound analyzers
    c.j(
        "create index with custom analyzers",
        "PUT",
        "/diff_parity_an",
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "analysis": {
            "char_filter": {"amp": {"type": "mapping", "mappings": ["& => and"]}},
            "filter": {"my_syn": {"type": "synonym", "synonyms": ["car, automobile"]}, "my_stop": {"type": "stop", "stopwords": ["foo"]}, "my_edge": {"type": "edge_ngram", "min_gram": 1, "max_gram": 3}},
            "tokenizer": {"my_tok": {"type": "pattern", "pattern": "[,;]"}},
            "analyzer": {
                "my_an": {"type": "custom", "tokenizer": "standard", "char_filter": ["amp"], "filter": ["lowercase", "my_stop", "my_syn"]},
                "my_ac": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase", "my_edge"]},
                "my_pat": {"type": "custom", "tokenizer": "my_tok"},
                "my_std": {"type": "standard", "stopwords": "_english_"},
                "my_eng": {"type": "english", "stem_exclusion": ["running"]}
            }}},
            "mappings": {"properties": {"t": {"type": "text", "analyzer": "my_an", "fields": {"ac": {"type": "text", "analyzer": "my_ac", "search_analyzer": "standard"}, "std": {"type": "text", "analyzer": "my_std"}, "eng": {"type": "text", "analyzer": "my_eng"}}}}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "_analyze with index custom analyzer",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"analyzer": "my_an", "text": "Foo & Automobile CAR"}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "_analyze with field mapping analyzer",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"field": "t", "text": "Foo & Car"}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.j(
        "_analyze field subfield analyzer",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"field": "t.ac", "text": "Quick"}),
        Opt::full(),
    )
    .await;
    c.j(
        "_analyze english stem_exclusion",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"analyzer": "my_eng", "text": "running jumping"}),
        Opt::full(),
    )
    .await;
    c.j(
        "_analyze pattern tokenizer analyzer",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"analyzer": "my_pat", "text": "a,b;c"}),
        Opt::full(),
    )
    .await;
    c.j(
        "_analyze with custom stopwords standard",
        "POST",
        "/diff_parity_an/_analyze",
        json!({"analyzer": "my_std", "text": "The quick and the dead"}),
        Opt::full(),
    )
    .await;
    c.n(
        "GET index settings analysis block",
        "GET",
        "/diff_parity_an/_settings/index.analysis*",
        Opt::full(),
    )
    .await;
    c.nd(
        "index docs for analyzer search",
        "POST",
        "/diff_parity_an/_bulk?refresh=true",
        ndjson(&[
            json!({"index": {"_id": "1"}}),
            json!({"t": "Fast & furious automobile"}),
            json!({"index": {"_id": "2"}}),
            json!({"t": "Slow car foo"}),
            json!({"index": {"_id": "3"}}),
            json!({"t": "Running quickly"}),
        ]),
        Opt::full().ignore(&[".items"]),
    )
    .await;
    c.search(
        "custom analyzer synonym match (car->automobile)",
        "diff_parity_an",
        json!({"query": {"match": {"t": "car"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "custom analyzer char_filter (& -> and)",
        "diff_parity_an",
        json!({"query": {"match": {"t": "and"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "custom stop filter drops 'foo'",
        "diff_parity_an",
        json!({"query": {"match": {"t": "foo"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "edge_ngram subfield autocomplete",
        "diff_parity_an",
        json!({"query": {"match": {"t.ac": "fas"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.search(
        "english analyzer stems",
        "diff_parity_an",
        json!({"query": {"match": {"t.eng": "run quick"}}}),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "_termvectors",
        "GET",
        "/diff_parity_an/_termvectors/1?fields=t&positions=true&offsets=true&term_statistics=true",
        Opt::full().ignore(&["._version"]).sev(Sev::Low),
    )
    .await;
    c.j(
        "_mtermvectors",
        "POST",
        "/diff_parity_an/_mtermvectors",
        json!({"ids": ["1", "2"], "parameters": {"fields": ["t"], "term_statistics": false}}),
        Opt::full().sev(Sev::Low),
    )
    .await;
}
// ---------------------------------------------------------------------------------------------
// Shared search fixture (`diff_parity_q`)
// ---------------------------------------------------------------------------------------------

const Q: &str = "diff_parity_q";

fn fixture_docs() -> Vec<(u32, Value)> {
    vec![
        (
            1,
            json!({"title": "Quick brown fox", "body": "the quick brown fox jumps over the lazy dog", "category": "animals", "brand": "Acme", "tags": ["fast", "brown"], "price": 10.5, "qty": 5, "rating": 4.5, "big": 10_000_000_000_i64, "in_stock": true, "created": "2024-01-15T10:30:00Z", "ip": "192.168.1.10", "loc": {"lat": 40.0, "lon": -74.0}, "comments": [{"author": "alice", "stars": 5, "text": "great product works well"}, {"author": "bob", "stars": 2, "text": "poor quality broke fast"}], "meta": {"a": "x", "b": 1}}),
        ),
        (
            2,
            json!({"title": "Lazy dog sleeping in the sun", "body": "a lazy dog sleeps all day long in the warm sun", "category": "animals", "brand": "Beta", "tags": ["lazy", "dog"], "price": 25.0, "qty": 10, "rating": 3.8, "big": 20_000_000_000_i64, "in_stock": false, "created": "2024-02-20T08:00:00Z", "ip": "192.168.1.20", "loc": {"lat": 40.7, "lon": -74.1}, "comments": [{"author": "carol", "stars": 4, "text": "nice and cozy"}], "meta": {"a": "y", "b": 2}}),
        ),
        (
            3,
            json!({"title": "Fast red car", "body": "the fast red car drives down the highway at high speed", "category": "vehicles", "brand": "acme", "tags": ["fast", "red", "car"], "price": 15000.0, "qty": 1, "rating": 4.9, "big": 30_000_000_000_i64, "in_stock": true, "created": "2024-03-05T12:15:30Z", "ip": "10.0.0.1", "loc": {"lat": 34.05, "lon": -118.25}, "comments": [], "meta": {"a": "x", "b": 3}}),
        ),
        (
            4,
            json!({"title": "Slow blue truck", "body": "a slow blue truck hauls heavy loads across the country", "category": "vehicles", "brand": "Gamma", "tags": ["slow", "blue"], "price": 45000.0, "qty": 2, "rating": 3.2, "big": 40_000_000_000_i64, "in_stock": true, "created": "2024-03-25T18:45:00Z", "ip": "10.0.0.2", "loc": {"lat": 41.88, "lon": -87.63}, "comments": [{"author": "alice", "stars": 3, "text": "solid but slow"}], "meta": {"a": "z", "b": 4}}),
        ),
        (
            5,
            json!({"title": "Brown bear in the forest", "body": "the brown bear walks through the quiet forest searching for food", "category": "animals", "brand": "Beta", "tags": ["brown", "bear", "forest"], "price": 99.99, "qty": 3, "rating": 4.0, "big": 50_000_000_000_i64, "in_stock": false, "created": "2024-04-10T06:00:00Z", "ip": "172.16.0.5", "loc": {"lat": 47.6, "lon": -122.3}, "comments": [{"author": "dave", "stars": 5, "text": "majestic"}, {"author": "erin", "stars": 1, "text": "scary"}], "meta": {"a": "y", "b": 5}}),
        ),
        (
            6,
            json!({"title": "iPhone 15 Pro wi-fi", "body": "smartphone with titanium frame and advanced camera system", "category": "electronics", "brand": "Apple", "tags": ["phone", "pro"], "price": 999.0, "qty": 50, "rating": 4.7, "big": 60_000_000_000_i64, "in_stock": true, "created": "2024-05-01T00:00:00Z", "ip": "2001:db8::1", "loc": {"lat": 37.33, "lon": -122.03}, "comments": [{"author": "frank", "stars": 5, "text": "fast and sleek"}], "meta": {"a": "x", "b": 6}}),
        ),
        (
            7,
            json!({"title": "Café Münster Straße", "body": "visit the café in münster on the straße for coffee", "category": "places", "brand": "Euro", "tags": ["cafe", "coffee"], "price": 5.25, "qty": 100, "rating": 4.1, "big": 70_000_000_000_i64, "in_stock": true, "created": "2024-05-15T09:30:00Z", "ip": "8.8.8.8", "loc": {"lat": 51.96, "lon": 7.63}, "comments": [], "meta": {"a": "y", "b": 7}}),
        ),
        (
            8,
            json!({"title": "İstanbul ışık turkish", "body": "İstanbul şehrinde ışık festivali ve güzel kahve", "category": "places", "brand": "Turk", "tags": ["istanbul", "kahve"], "price": 12.0, "qty": 7, "rating": 3.9, "big": 80_000_000_000_i64, "in_stock": false, "created": "2024-06-01T14:20:00Z", "ip": "1.1.1.1", "loc": {"lat": 41.01, "lon": 28.97}, "comments": [{"author": "gul", "stars": 4, "text": "çok güzel"}], "meta": {"a": "z", "b": 8}}),
        ),
        (
            9,
            json!({"title": "Quick quick quick fox fox", "body": "fox", "category": "animals", "brand": "Acme", "tags": ["fast"], "price": 7.0, "qty": 20, "rating": 2.0, "big": 90_000_000_000_i64, "in_stock": true, "created": "2024-06-20T23:59:59Z", "ip": "192.168.2.1", "loc": {"lat": 40.1, "lon": -74.2}, "comments": [{"author": "alice", "stars": 2, "text": "meh"}], "meta": {"a": "x", "b": 9}}),
        ),
        (
            10,
            json!({"title": "Wireless noise cancelling headphones", "body": "over-ear wireless headphones with active noise cancelling and long battery life", "category": "electronics", "brand": "Sonic", "tags": ["audio", "wireless", "pro"], "price": 299.0, "qty": 30, "rating": 4.6, "big": 100_000_000_000_i64, "in_stock": true, "created": "2024-07-04T11:11:11Z", "ip": "192.168.1.30", "loc": {"lat": 35.68, "lon": 139.69}, "comments": [{"author": "gina", "stars": 5, "text": "best headphones"}, {"author": "hank", "stars": 4, "text": "good battery"}], "meta": {"a": "y", "b": 10}}),
        ),
        (
            11,
            json!({"title": "Running shoes", "body": "lightweight running shoes for marathon training and daily jogging", "category": "sports", "brand": "Zoom", "tags": ["shoes", "running"], "price": 120.0, "qty": 15, "rating": 4.3, "big": 110_000_000_000_i64, "in_stock": true, "created": "2024-08-01T07:07:07Z", "ip": "203.0.113.9", "loc": {"lat": -33.87, "lon": 151.21}, "comments": [{"author": "ivy", "stars": 4, "text": "comfortable"}], "meta": {"a": "z", "b": 11}}),
        ),
        (
            12,
            json!({"title": "Mystery item without price", "body": "an item that has no price no tags and no rating at all", "category": "misc", "brand": "Nobody", "in_stock": false, "created": "2024-09-09T09:09:09Z"}),
        ),
    ]
}

fn fixture_mapping() -> Value {
    json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0, "analysis": {"normalizer": {"lc": {"type": "custom", "filter": ["lowercase"]}}}},
        "mappings": {"properties": {
            "title": {"type": "text", "fields": {"raw": {"type": "keyword"}, "eng": {"type": "text", "analyzer": "english"}}},
            "body": {"type": "text", "copy_to": "all_text"},
            "all_text": {"type": "text"},
            "category": {"type": "keyword"},
            "brand": {"type": "keyword", "normalizer": "lc"},
            "tags": {"type": "keyword"},
            "price": {"type": "double"}, "qty": {"type": "integer"}, "rating": {"type": "float"}, "big": {"type": "long"},
            "in_stock": {"type": "boolean"}, "created": {"type": "date"}, "ip": {"type": "ip"}, "loc": {"type": "geo_point"},
            "comments": {"type": "nested", "properties": {"author": {"type": "keyword"}, "stars": {"type": "integer"}, "text": {"type": "text"}}},
            "meta": {"properties": {"a": {"type": "keyword"}, "b": {"type": "integer"}}}
        }}
    })
}

async fn setup_fixture(c: &mut Ctx) {
    c.cat = "00-fixture";
    c.j(
        "fixture: create diff_parity_q",
        "PUT",
        &format!("/{Q}"),
        fixture_mapping(),
        Opt::full().sev(Sev::High),
    )
    .await;
    let mut lines = Vec::new();
    for (id, doc) in fixture_docs() {
        lines.push(json!({"index": {"_id": id.to_string()}}));
        lines.push(doc);
    }
    c.nd(
        "fixture: bulk 12 docs",
        "POST",
        &format!("/{Q}/_bulk?refresh=true"),
        ndjson(&lines),
        Opt::full().sev(Sev::High),
    )
    .await;
    c.n(
        "fixture: _count == 12",
        "GET",
        &format!("/{Q}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 04 — Query DSL & search features
// ---------------------------------------------------------------------------------------------

async fn cat04_queries(c: &mut Ctx) {
    c.cat = "04-query-dsl";
    let h = Sev::High;
    let s = |q: Value| json!({"query": q, "size": 20});
    let queries: Vec<(&str, Value)> = vec![
        ("match_all", s(json!({"match_all": {}}))),
        ("match_none", s(json!({"match_none": {}}))),
        ("match_all boost", s(json!({"match_all": {"boost": 2.5}}))),
        ("match", s(json!({"match": {"title": "quick fox"}}))),
        (
            "match operator=and",
            s(json!({"match": {"title": {"query": "quick fox", "operator": "and"}}})),
        ),
        (
            "match minimum_should_match 75%",
            s(
                json!({"match": {"body": {"query": "quick brown lazy dog", "minimum_should_match": "75%"}}}),
            ),
        ),
        (
            "match minimum_should_match 2",
            s(
                json!({"match": {"body": {"query": "quick brown lazy dog", "minimum_should_match": 2}}}),
            ),
        ),
        (
            "match fuzziness AUTO",
            s(json!({"match": {"title": {"query": "quik foxx", "fuzziness": "AUTO"}}})),
        ),
        (
            "match fuzziness 1 prefix_length 1",
            s(json!({"match": {"title": {"query": "qvick", "fuzziness": 1, "prefix_length": 1}}})),
        ),
        (
            "match english stemmer subfield",
            s(json!({"match": {"title.eng": "running shoe"}})),
        ),
        (
            "match zero_terms_query all",
            s(json!({"match": {"title": {"query": "", "zero_terms_query": "all"}}})),
        ),
        (
            "match boost",
            s(json!({"match": {"title": {"query": "fox", "boost": 3}}})),
        ),
        (
            "match on keyword",
            s(json!({"match": {"category": "animals"}})),
        ),
        ("match on number", s(json!({"match": {"qty": 5}}))),
        (
            "match on boolean",
            s(json!({"match": {"in_stock": "false"}})),
        ),
        (
            "match unicode folding (café)",
            s(json!({"match": {"title": "café"}})),
        ),
        (
            "match turkish dotted İ",
            s(json!({"match": {"title": "İstanbul"}})),
        ),
        (
            "match turkish lowercase istanbul",
            s(json!({"match": {"title": "istanbul"}})),
        ),
        (
            "match all_text copy_to",
            s(json!({"match": {"all_text": "lazy dog"}})),
        ),
        (
            "multi_match best_fields",
            s(json!({"multi_match": {"query": "brown fox", "fields": ["title^2", "body"]}})),
        ),
        (
            "multi_match best_fields tie_breaker",
            s(
                json!({"multi_match": {"query": "brown fox", "fields": ["title", "body"], "type": "best_fields", "tie_breaker": 0.3}}),
            ),
        ),
        (
            "multi_match most_fields",
            s(
                json!({"multi_match": {"query": "quick brown fox", "fields": ["title", "body", "title.eng"], "type": "most_fields"}}),
            ),
        ),
        (
            "multi_match cross_fields",
            s(
                json!({"multi_match": {"query": "fast red", "fields": ["title", "body", "tags"], "type": "cross_fields", "operator": "and"}}),
            ),
        ),
        (
            "multi_match phrase",
            s(
                json!({"multi_match": {"query": "brown fox", "fields": ["title", "body"], "type": "phrase"}}),
            ),
        ),
        (
            "multi_match phrase_prefix",
            s(
                json!({"multi_match": {"query": "quick bro", "fields": ["title", "body"], "type": "phrase_prefix"}}),
            ),
        ),
        (
            "multi_match bool_prefix",
            s(
                json!({"multi_match": {"query": "quick bro", "fields": ["title", "body"], "type": "bool_prefix"}}),
            ),
        ),
        (
            "multi_match wildcard fields",
            s(json!({"multi_match": {"query": "fox", "fields": ["tit*", "bod*"]}})),
        ),
        (
            "multi_match fuzziness",
            s(
                json!({"multi_match": {"query": "fxo quik", "fields": ["title", "body"], "fuzziness": "AUTO"}}),
            ),
        ),
        (
            "match_phrase",
            s(json!({"match_phrase": {"body": "quick brown fox"}})),
        ),
        (
            "match_phrase slop",
            s(json!({"match_phrase": {"body": {"query": "quick fox", "slop": 2}}})),
        ),
        (
            "match_phrase no match",
            s(json!({"match_phrase": {"body": "fox brown"}})),
        ),
        (
            "match_phrase_prefix",
            s(json!({"match_phrase_prefix": {"title": "quick bro"}})),
        ),
        (
            "match_phrase_prefix max_expansions",
            s(json!({"match_phrase_prefix": {"body": {"query": "the b", "max_expansions": 1}}})),
        ),
        (
            "match_bool_prefix",
            s(json!({"match_bool_prefix": {"title": "quick bro"}})),
        ),
        ("term keyword", s(json!({"term": {"category": "animals"}}))),
        (
            "term keyword case_insensitive",
            s(json!({"term": {"category": {"value": "ANIMALS", "case_insensitive": true}}})),
        ),
        (
            "term on text (token)",
            s(json!({"term": {"title": "quick"}})),
        ),
        (
            "term on text (uppercase -> no hit)",
            s(json!({"term": {"title": "Quick"}})),
        ),
        ("term boolean", s(json!({"term": {"in_stock": true}}))),
        ("term number", s(json!({"term": {"qty": 5}}))),
        ("term double", s(json!({"term": {"price": 10.5}}))),
        (
            "term date exact",
            s(json!({"term": {"created": "2024-01-15T10:30:00Z"}})),
        ),
        ("term ip cidr", s(json!({"term": {"ip": "192.168.1.0/24"}}))),
        ("term ipv6", s(json!({"term": {"ip": "2001:db8::1"}}))),
        (
            "term boost",
            s(json!({"term": {"category": {"value": "animals", "boost": 4}}})),
        ),
        (
            "terms keyword",
            s(json!({"terms": {"category": ["animals", "places"]}})),
        ),
        (
            "terms multivalued tags",
            s(json!({"terms": {"tags": ["fast", "pro"]}})),
        ),
        ("terms numeric", s(json!({"terms": {"qty": [1, 2, 3]}}))),
        (
            "terms_set",
            s(
                json!({"terms_set": {"tags": {"terms": ["fast", "red", "car"], "minimum_should_match_script": {"source": "2"}}}}),
            ),
        ),
        (
            "range numeric",
            s(json!({"range": {"price": {"gte": 10, "lt": 100}}})),
        ),
        (
            "range numeric gt/lte",
            s(json!({"range": {"qty": {"gt": 5, "lte": 30}}})),
        ),
        (
            "range date",
            s(json!({"range": {"created": {"gte": "2024-03-01", "lt": "2024-06-01"}}})),
        ),
        (
            "range date + format",
            s(
                json!({"range": {"created": {"gte": "01/03/2024", "lt": "01/06/2024", "format": "dd/MM/yyyy"}}}),
            ),
        ),
        (
            "range date math",
            s(json!({"range": {"created": {"gte": "2024-01-01||+2M", "lte": "2024-05-01||/M"}}})),
        ),
        (
            "range date time_zone",
            s(
                json!({"range": {"created": {"gte": "2024-01-15T10:00:00", "lte": "2024-01-15T11:00:00", "time_zone": "+00:00"}}}),
            ),
        ),
        (
            "range keyword",
            s(json!({"range": {"category": {"gte": "a", "lte": "e"}}})),
        ),
        (
            "range ip",
            s(json!({"range": {"ip": {"gte": "192.168.1.0", "lte": "192.168.1.255"}}})),
        ),
        (
            "range ip cidr-like bounds ipv6",
            s(json!({"range": {"ip": {"gte": "::", "lte": "ffff::"}}})),
        ),
        (
            "range on text field",
            s(json!({"range": {"title": {"gte": "f", "lt": "r"}}})),
        ),
        (
            "range boost",
            s(json!({"range": {"rating": {"gte": 4.0, "boost": 2}}})),
        ),
        (
            "range long big",
            s(json!({"range": {"big": {"gte": 50_000_000_000_i64, "lt": 100_000_000_000_i64}}})),
        ),
        ("prefix keyword", s(json!({"prefix": {"category": "ani"}}))),
        (
            "prefix normalized keyword",
            s(json!({"prefix": {"brand": "ac"}})),
        ),
        (
            "prefix case_insensitive",
            s(json!({"prefix": {"category": {"value": "ANI", "case_insensitive": true}}})),
        ),
        ("prefix on text", s(json!({"prefix": {"title": "qui"}}))),
        ("wildcard text", s(json!({"wildcard": {"title": "qu*k"}}))),
        (
            "wildcard keyword raw",
            s(json!({"wildcard": {"title.raw": "*Fox*"}})),
        ),
        (
            "wildcard ? single char",
            s(json!({"wildcard": {"category": "vehicle?"}})),
        ),
        (
            "wildcard case_insensitive",
            s(json!({"wildcard": {"category": {"value": "*ANIM*", "case_insensitive": true}}})),
        ),
        (
            "regexp keyword",
            s(json!({"regexp": {"category": "an.*s"}})),
        ),
        ("regexp tags", s(json!({"regexp": {"tags": "f[a-z]+"}}))),
        (
            "regexp alternation",
            s(json!({"regexp": {"category": "(animals|places)"}})),
        ),
        (
            "regexp with flags",
            s(
                json!({"regexp": {"category": {"value": "AN.*", "flags": "ALL", "case_insensitive": true}}}),
            ),
        ),
        (
            "fuzzy",
            s(json!({"fuzzy": {"title": {"value": "quikc", "fuzziness": 2}}})),
        ),
        (
            "fuzzy transpositions off",
            s(
                json!({"fuzzy": {"title": {"value": "quikc", "fuzziness": 1, "transpositions": false}}}),
            ),
        ),
        (
            "fuzzy on keyword",
            s(json!({"fuzzy": {"category": {"value": "animal", "fuzziness": "AUTO"}}})),
        ),
        ("exists price", s(json!({"exists": {"field": "price"}}))),
        ("exists tags", s(json!({"exists": {"field": "tags"}}))),
        (
            "exists nested path",
            s(json!({"exists": {"field": "comments"}})),
        ),
        ("exists object", s(json!({"exists": {"field": "meta"}}))),
        (
            "exists missing field",
            s(json!({"exists": {"field": "no_such_field"}})),
        ),
        ("ids", s(json!({"ids": {"values": ["1", "3", "99"]}}))),
        (
            "query_string simple",
            s(json!({"query_string": {"query": "quick fox", "default_field": "title"}})),
        ),
        (
            "query_string AND",
            s(json!({"query_string": {"query": "quick AND fox", "default_field": "title"}})),
        ),
        (
            "query_string OR/NOT",
            s(
                json!({"query_string": {"query": "(quick OR lazy) AND NOT dog", "default_field": "body"}}),
            ),
        ),
        (
            "query_string field:value",
            s(json!({"query_string": {"query": "category:animals AND price:[5 TO 50]"}})),
        ),
        (
            "query_string phrase",
            s(json!({"query_string": {"query": "\"brown fox\"", "default_field": "body"}})),
        ),
        (
            "query_string phrase slop",
            s(json!({"query_string": {"query": "\"quick fox\"~2", "default_field": "body"}})),
        ),
        (
            "query_string wildcard",
            s(json!({"query_string": {"query": "qu*k", "default_field": "title"}})),
        ),
        (
            "query_string fuzzy ~",
            s(json!({"query_string": {"query": "quikc~", "default_field": "title"}})),
        ),
        (
            "query_string boost ^",
            s(json!({"query_string": {"query": "quick^3 OR lazy", "default_field": "body"}})),
        ),
        (
            "query_string range exclusive",
            s(json!({"query_string": {"query": "price:{10 TO 100}"}})),
        ),
        (
            "query_string _exists_",
            s(json!({"query_string": {"query": "_exists_:tags"}})),
        ),
        (
            "query_string default_operator AND",
            s(
                json!({"query_string": {"query": "quick brown", "default_field": "body", "default_operator": "AND"}}),
            ),
        ),
        (
            "query_string multiple fields + boost",
            s(json!({"query_string": {"query": "fox", "fields": ["title^3", "body"]}})),
        ),
        (
            "query_string regex",
            s(json!({"query_string": {"query": "category:/an.*s/"}})),
        ),
        (
            "query_string invalid syntax -> 400",
            s(json!({"query_string": {"query": "(unclosed", "default_field": "title"}})),
        ),
        (
            "query_string lenient",
            s(json!({"query_string": {"query": "price:abc", "lenient": true}})),
        ),
        (
            "simple_query_string basic",
            s(json!({"simple_query_string": {"query": "quick fox", "fields": ["title"]}})),
        ),
        (
            "simple_query_string + - |",
            s(
                json!({"simple_query_string": {"query": "+quick -lazy", "fields": ["title", "body"]}}),
            ),
        ),
        (
            "simple_query_string phrase + prefix",
            s(
                json!({"simple_query_string": {"query": "\"brown fox\" qui*", "fields": ["title", "body"]}}),
            ),
        ),
        (
            "simple_query_string default_operator and",
            s(
                json!({"simple_query_string": {"query": "quick brown", "fields": ["body"], "default_operator": "and"}}),
            ),
        ),
        (
            "simple_query_string flags",
            s(
                json!({"simple_query_string": {"query": "qui*", "fields": ["title"], "flags": "PREFIX"}}),
            ),
        ),
        (
            "simple_query_string invalid input is lenient",
            s(json!({"simple_query_string": {"query": "(((", "fields": ["title"]}})),
        ),
        (
            "bool must+filter+should+must_not",
            s(
                json!({"bool": {"must": [{"match": {"body": "the"}}], "filter": [{"term": {"in_stock": true}}], "should": [{"match": {"title": "fox"}}, {"match": {"title": "car"}}], "must_not": [{"term": {"category": "places"}}]}}),
            ),
        ),
        (
            "bool should only (default msm 1)",
            s(
                json!({"bool": {"should": [{"match": {"title": "fox"}}, {"match": {"title": "car"}}, {"match": {"title": "shoes"}}]}}),
            ),
        ),
        (
            "bool should minimum_should_match 2",
            s(
                json!({"bool": {"should": [{"term": {"tags": "fast"}}, {"term": {"tags": "brown"}}, {"term": {"tags": "red"}}], "minimum_should_match": 2}}),
            ),
        ),
        (
            "bool should minimum_should_match 50%",
            s(
                json!({"bool": {"should": [{"term": {"tags": "fast"}}, {"term": {"tags": "brown"}}, {"term": {"tags": "red"}}, {"term": {"tags": "car"}}], "minimum_should_match": "50%"}}),
            ),
        ),
        (
            "bool filter only (score 0)",
            s(json!({"bool": {"filter": [{"range": {"price": {"gte": 100}}}]}})),
        ),
        (
            "bool must_not only",
            s(json!({"bool": {"must_not": [{"term": {"category": "animals"}}]}})),
        ),
        (
            "bool must + should boost",
            s(
                json!({"bool": {"must": [{"match": {"body": "fox"}}], "should": [{"match": {"title": {"query": "quick", "boost": 5}}}]}}),
            ),
        ),
        (
            "bool nested bool",
            s(
                json!({"bool": {"must": [{"bool": {"should": [{"term": {"category": "animals"}}, {"term": {"category": "vehicles"}}]}}], "filter": [{"bool": {"must_not": [{"range": {"price": {"gt": 20000}}}]}}]}}),
            ),
        ),
        (
            "bool boost",
            s(json!({"bool": {"must": [{"match": {"title": "fox"}}], "boost": 2.0}})),
        ),
        (
            "bool named queries _name",
            s(
                json!({"bool": {"should": [{"match": {"title": {"query": "fox", "_name": "m_fox"}}}, {"term": {"category": {"value": "animals", "_name": "t_animals"}}}]}}),
            ),
        ),
        (
            "constant_score",
            s(
                json!({"constant_score": {"filter": {"term": {"category": "animals"}}, "boost": 1.7}}),
            ),
        ),
        (
            "boosting",
            s(
                json!({"boosting": {"positive": {"match": {"body": "fox"}}, "negative": {"match": {"body": "lazy"}}, "negative_boost": 0.3}}),
            ),
        ),
        (
            "dis_max",
            s(
                json!({"dis_max": {"queries": [{"match": {"title": "fox"}}, {"match": {"body": "fox"}}], "tie_breaker": 0.4}}),
            ),
        ),
        (
            "function_score field_value_factor",
            s(
                json!({"function_score": {"query": {"match": {"body": "the"}}, "field_value_factor": {"field": "rating", "factor": 1.2, "modifier": "log1p", "missing": 1}, "boost_mode": "multiply"}}),
            ),
        ),
        (
            "function_score weight + filter",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "functions": [{"filter": {"term": {"category": "animals"}}, "weight": 3}, {"filter": {"term": {"in_stock": true}}, "weight": 2}], "score_mode": "sum", "boost_mode": "replace"}}),
            ),
        ),
        (
            "function_score score_mode max boost_mode sum",
            s(
                json!({"function_score": {"query": {"match": {"body": "fox"}}, "functions": [{"weight": 2}, {"field_value_factor": {"field": "qty", "modifier": "sqrt"}}], "score_mode": "max", "boost_mode": "sum"}}),
            ),
        ),
        (
            "function_score gauss decay on price",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "functions": [{"gauss": {"price": {"origin": 100, "scale": 50, "offset": 10, "decay": 0.5}}}], "boost_mode": "replace"}}),
            ),
        ),
        (
            "function_score exp decay on date",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "functions": [{"exp": {"created": {"origin": "2024-06-01T00:00:00Z", "scale": "30d", "decay": 0.5}}}], "boost_mode": "replace"}}),
            ),
        ),
        (
            "function_score linear decay on geo",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "functions": [{"linear": {"loc": {"origin": {"lat": 40.0, "lon": -74.0}, "scale": "500km"}}}], "boost_mode": "replace"}}),
            ),
        ),
        (
            "function_score script_score",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "script_score": {"script": {"source": "Math.log(2 + (doc['qty'].size() == 0 ? 0 : doc['qty'].value))"}}, "boost_mode": "replace"}}),
            ),
        ),
        (
            "function_score min_score + max_boost",
            s(
                json!({"function_score": {"query": {"match_all": {}}, "field_value_factor": {"field": "qty"}, "max_boost": 20, "min_score": 3, "boost_mode": "replace"}}),
            ),
        ),
        (
            "nested query max",
            s(
                json!({"nested": {"path": "comments", "query": {"bool": {"must": [{"term": {"comments.author": "alice"}}, {"range": {"comments.stars": {"gte": 4}}}]}}, "score_mode": "max"}}),
            ),
        ),
        (
            "nested query avg match",
            s(
                json!({"nested": {"path": "comments", "query": {"match": {"comments.text": "fast"}}, "score_mode": "avg"}}),
            ),
        ),
        (
            "nested query sum",
            s(
                json!({"nested": {"path": "comments", "query": {"match": {"comments.text": "slow solid fast"}}, "score_mode": "sum"}}),
            ),
        ),
        (
            "nested query none",
            s(
                json!({"nested": {"path": "comments", "query": {"term": {"comments.stars": 5}}, "score_mode": "none"}}),
            ),
        ),
        (
            "nested inner_hits",
            s(
                json!({"nested": {"path": "comments", "query": {"term": {"comments.author": "alice"}}, "inner_hits": {"size": 5, "_source": ["comments.stars"]}}}),
            ),
        ),
        (
            "nested wrong path -> 400",
            s(json!({"nested": {"path": "meta", "query": {"term": {"meta.a": "x"}}}})),
        ),
        (
            "nested ignore_unmapped",
            s(
                json!({"nested": {"path": "ghost", "query": {"match_all": {}}, "ignore_unmapped": true}}),
            ),
        ),
        (
            "geo_distance",
            s(json!({"geo_distance": {"distance": "200km", "loc": {"lat": 40.5, "lon": -74.0}}})),
        ),
        (
            "geo_distance string point",
            s(json!({"geo_distance": {"distance": "5000mi", "loc": "40.5,-74.0"}})),
        ),
        (
            "geo_bounding_box",
            s(
                json!({"geo_bounding_box": {"loc": {"top_left": {"lat": 45.0, "lon": -125.0}, "bottom_right": {"lat": 30.0, "lon": -70.0}}}}),
            ),
        ),
        (
            "geo_polygon-like via geo_shape missing -> parity",
            s(
                json!({"geo_shape": {"loc": {"shape": {"type": "envelope", "coordinates": [[-125, 45], [-70, 30]]}}}}),
            ),
        ),
        (
            "script query",
            s(
                json!({"bool": {"filter": [{"script": {"script": {"source": "doc['qty'].size() > 0 && doc['qty'].value > params.m", "params": {"m": 10}}}}]}}),
            ),
        ),
        (
            "script_score query",
            s(
                json!({"script_score": {"query": {"match": {"body": "fox"}}, "script": {"source": "_score * 2 + doc['rating'].value"}}}),
            ),
        ),
        (
            "distance_feature on date",
            s(
                json!({"distance_feature": {"field": "created", "pivot": "30d", "origin": "2024-03-01T00:00:00Z"}}),
            ),
        ),
        (
            "rank_feature-less intervals",
            s(
                json!({"intervals": {"body": {"all_of": {"ordered": true, "intervals": [{"match": {"query": "quick brown", "max_gaps": 0}}, {"match": {"query": "dog", "max_gaps": 5}}]}}}}),
            ),
        ),
        (
            "span_near",
            s(
                json!({"span_near": {"clauses": [{"span_term": {"body": "quick"}}, {"span_term": {"body": "fox"}}], "slop": 2, "in_order": true}}),
            ),
        ),
        ("span_term", s(json!({"span_term": {"body": "fox"}}))),
        (
            "more_like_this",
            s(
                json!({"more_like_this": {"fields": ["body"], "like": "quick brown fox", "min_term_freq": 1, "min_doc_freq": 1}}),
            ),
        ),
        (
            "combined_fields",
            s(json!({"combined_fields": {"query": "quick fox", "fields": ["title", "body"]}})),
        ),
        (
            "wrapper query",
            s(json!({"wrapper": {"query": "eyJ0ZXJtIjogeyJjYXRlZ29yeSI6ICJhbmltYWxzIn19"}})),
        ),
        (
            "unknown query type -> 400",
            s(json!({"nonsense_query": {"x": 1}})),
        ),
        ("term on unmapped field", s(json!({"term": {"ghost": "x"}}))),
        (
            "match with two fields -> 400",
            s(json!({"match": {"title": "a", "body": "b"}})),
        ),
        (
            "range with invalid date -> 400",
            s(json!({"range": {"created": {"gte": "not-a-date"}}})),
        ),
        (
            "term on nested field without nested -> no hit",
            s(json!({"term": {"comments.author": "alice"}})),
        ),
    ];
    for (name, body) in queries {
        if OS_QUIRK_SKIP.contains(&name) {
            continue;
        }
        let opt = if name.contains("-> 400") {
            Opt::err().sev(h)
        } else {
            Opt::full().sev(h)
        };
        c.search(name, Q, body, opt).await;
    }

    c.search(
        "sort value of docs missing the sort field (sentinel vs null)",
        Q,
        json!({"query": {"match_all": {}}, "sort": [{"price": "asc"}, {"qty": "asc"}], "size": 20, "_source": false}),
        Opt::full().sev(Sev::Low).keep(&[".sort_sentinel"]),
    )
    .await;
    c.nd(
        "_msearch item with unknown query -> 400",
        "POST",
        &format!("/{Q}/_msearch"),
        ndjson(&[json!({"index": Q}), json!({"query": {"bogus": {}}})]),
        Opt::err().sev(Sev::High),
    )
    .await;
    // sorting / pagination / source filtering / misc search parameters
    let sorts: Vec<(&str, Value)> = vec![
        ("sort price asc", json!([{"price": "asc"}])),
        (
            "sort price desc (missing last default)",
            json!([{"price": "desc"}]),
        ),
        (
            "sort price asc missing _first",
            json!([{"price": {"order": "asc", "missing": "_first"}}]),
        ),
        (
            "sort price missing custom value",
            json!([{"price": {"order": "asc", "missing": 50}}]),
        ),
        ("sort date desc", json!([{"created": "desc"}])),
        (
            "sort date asc with format/numeric_type",
            json!([{"created": {"order": "asc", "format": "strict_date_optional_time_nanos"}}]),
        ),
        (
            "sort keyword asc",
            json!([{"category": "asc"}, {"qty": "asc"}]),
        ),
        (
            "sort keyword desc + tiebreak",
            json!([{"category": "desc"}, {"price": "desc"}]),
        ),
        ("sort text raw subfield", json!([{"title.raw": "asc"}])),
        (
            "sort multi-valued tags mode min",
            json!([{"tags": {"order": "asc", "mode": "min"}}, {"qty": "asc"}]),
        ),
        (
            "sort multi-valued tags mode max",
            json!([{"tags": {"order": "asc", "mode": "max"}}, {"qty": "asc"}]),
        ),
        (
            "sort boolean",
            json!([{"in_stock": "desc"}, {"qty": "asc"}]),
        ),
        ("sort ip", json!([{"ip": "asc"}])),
        (
            "sort _score desc then price",
            json!(["_score", {"price": "asc"}]),
        ),
        (
            "sort _score asc",
            json!([{"_score": "asc"}, {"qty": "asc"}]),
        ),
        ("sort _doc", json!(["_doc"])),
        ("sort _id", json!([{"_id": "asc"}])),
        (
            "sort geo_distance",
            json!([{"_geo_distance": {"loc": {"lat": 40.0, "lon": -74.0}, "order": "asc", "unit": "km"}}]),
        ),
        (
            "sort nested field with nested filter",
            json!([{"comments.stars": {"order": "desc", "mode": "max", "nested": {"path": "comments", "filter": {"term": {"comments.author": "alice"}}}}}, {"qty": "asc"}]),
        ),
        (
            "sort by script (number)",
            json!([{"_script": {"type": "number", "script": {"source": "doc['qty'].size() == 0 ? 0 : doc['qty'].value * -1"}, "order": "asc"}}]),
        ),
        (
            "sort by script (string)",
            json!([{"_script": {"type": "string", "script": {"source": "doc['category'].value"}, "order": "asc"}}, {"qty": "asc"}]),
        ),
        ("sort on text field -> 400", json!([{"title": "asc"}])),
        ("sort on unmapped field -> 400", json!([{"ghost": "asc"}])),
        (
            "sort unmapped_type",
            json!([{"ghost": {"order": "asc", "unmapped_type": "long"}}, {"qty": "asc"}]),
        ),
    ];
    for (name, sort) in sorts {
        if OS_QUIRK_SKIP.contains(&name) {
            continue;
        }
        let opt = if name.contains("-> 400") {
            Opt::err().sev(h)
        } else if name == "sort _doc" {
            Opt::full().sev(h).ignore(&[".sort[]"])
        } else {
            Opt::full().sev(h)
        };
        c.search(
            name,
            Q,
            json!({"query": {"match_all": {}}, "sort": sort, "size": 20}),
            opt,
        )
        .await;
    }
    c.search(
        "from/size pagination",
        Q,
        json!({"query": {"match_all": {}}, "sort": [{"qty": "asc"}], "from": 3, "size": 4}),
        Opt::full().sev(h),
    )
    .await;
    c.search(
        "from beyond total",
        Q,
        json!({"query": {"match_all": {}}, "sort": [{"qty": "asc"}], "from": 50, "size": 4}),
        Opt::full().sev(h),
    )
    .await;
    c.search(
        "size 0",
        Q,
        json!({"query": {"match_all": {}}, "size": 0}),
        Opt::full().sev(h),
    )
    .await;
    c.search(
        "from+size > max_result_window -> 400",
        Q,
        json!({"query": {"match_all": {}}, "from": 9999, "size": 5000}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "negative size -> 400",
        Q,
        json!({"query": {"match_all": {}}, "size": -1}),
        Opt::err(),
    )
    .await;
    c.search("search_after single key", Q, json!({"query": {"match_all": {}}, "sort": [{"qty": "asc"}], "size": 3, "search_after": [5]}), Opt::full().sev(h)).await;
    c.search("search_after two keys", Q, json!({"query": {"match_all": {}}, "sort": [{"category": "asc"}, {"qty": "asc"}], "size": 3, "search_after": ["animals", 5]}), Opt::full().sev(h)).await;
    c.search("search_after on _score + tiebreak", Q, json!({"query": {"match": {"body": "the"}}, "sort": ["_score", {"qty": "asc"}], "size": 3, "search_after": [0.3, 1]}), Opt::full()).await;
    c.search("search_after wrong arity -> 400", Q, json!({"query": {"match_all": {}}, "sort": [{"qty": "asc"}, {"price": "asc"}], "search_after": [5]}), Opt::err()).await;
    for (name, src) in [
        ("_source false", json!(false)),
        ("_source includes list", json!(["title", "price"])),
        ("_source includes wildcard", json!(["meta.*", "tit*"])),
        (
            "_source includes/excludes object",
            json!({"includes": ["title", "meta"], "excludes": ["meta.b"]}),
        ),
        (
            "_source excludes only",
            json!({"excludes": ["body", "comments", "loc"]}),
        ),
        ("_source nested field path", json!(["comments.author"])),
        ("_source true", json!(true)),
    ] {
        c.search(name, Q, json!({"query": {"ids": {"values": ["1", "6", "12"]}}, "_source": src, "sort": [{"qty": {"order": "asc", "missing": "_last"}}]}), Opt::full().sev(h)).await;
    }
    for (name, tth) in [
        ("track_total_hits true", json!(true)),
        ("track_total_hits false", json!(false)),
        ("track_total_hits 5 (gte)", json!(5)),
        ("track_total_hits 12 (eq)", json!(12)),
        ("track_total_hits 11 (gte)", json!(11)),
    ] {
        c.search(name, Q, json!({"query": {"match_all": {}}, "track_total_hits": tth, "size": 1, "sort": [{"qty": "asc"}]}), Opt::full().sev(h)).await;
    }
    c.search("track_scores with field sort", Q, json!({"query": {"match": {"body": "fox"}}, "track_scores": true, "sort": [{"qty": "asc"}]}), Opt::full().sev(h)).await;
    c.search(
        "min_score",
        Q,
        json!({"query": {"match": {"body": "the quick"}}, "min_score": 1.0}),
        Opt::full().sev(h),
    )
    .await;
    c.search("post_filter", Q, json!({"query": {"match_all": {}}, "post_filter": {"term": {"category": "animals"}}, "sort": [{"qty": "asc"}], "aggs": {"all_cats": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}), Opt::full().sev(h)).await;
    c.search("docvalue_fields", Q, json!({"query": {"ids": {"values": ["1", "2"]}}, "_source": false, "docvalue_fields": ["price", "category", "tags", {"field": "created", "format": "epoch_millis"}], "sort": [{"qty": "asc"}]}), Opt::full().sev(h)).await;
    c.search("fields API", Q, json!({"query": {"ids": {"values": ["1", "2", "12"]}}, "_source": false, "fields": ["title", "price", "meta.*", {"field": "created", "format": "yyyy/MM/dd"}], "sort": [{"qty": {"order": "asc", "missing": "_last"}}]}), Opt::full().sev(h)).await;
    c.search(
        "stored_fields none",
        Q,
        json!({"query": {"ids": {"values": ["1"]}}, "stored_fields": "_none_"}),
        Opt::full(),
    )
    .await;
    c.search("version + seq_no_primary_term", Q, json!({"query": {"ids": {"values": ["1", "2"]}}, "version": true, "seq_no_primary_term": true, "sort": [{"qty": "asc"}]}), Opt::full().sev(h)).await;
    c.search("script_fields in search", Q, json!({"query": {"ids": {"values": ["1", "2"]}}, "script_fields": {"dbl": {"script": {"source": "doc['price'].value * 2"}}}, "sort": [{"qty": "asc"}]}), Opt::full().sev(h)).await;
    c.search("rescore", Q, json!({"query": {"match": {"body": "the"}}, "rescore": {"window_size": 5, "query": {"rescore_query": {"match": {"title": "fox"}}, "query_weight": 0.7, "rescore_query_weight": 1.2}}}), Opt::full().sev(h)).await;
    c.search(
        "highlight default fields",
        Q,
        json!({"query": {"match": {"body": "quick fox"}}, "highlight": {"fields": {"body": {}}}}),
        Opt::full().sev(h),
    )
    .await;
    c.search("highlight custom tags + fragment_size", Q, json!({"query": {"match": {"body": "lazy dog"}}, "highlight": {"pre_tags": ["<b>"], "post_tags": ["</b>"], "fields": {"body": {"fragment_size": 25, "number_of_fragments": 2}}}}), Opt::full().sev(h)).await;
    c.search("highlight number_of_fragments 0 (whole field)", Q, json!({"query": {"match": {"title": "fox"}}, "highlight": {"fields": {"title": {"number_of_fragments": 0}}}}), Opt::full().sev(h)).await;
    c.search("highlight plain highlighter", Q, json!({"query": {"match": {"body": "quick fox"}}, "highlight": {"type": "plain", "fields": {"body": {}}}}), Opt::full().sev(h)).await;
    c.search("highlight phrase query", Q, json!({"query": {"match_phrase": {"body": "quick brown"}}, "highlight": {"fields": {"body": {}}}}), Opt::full().sev(h)).await;
    c.search("highlight require_field_match false", Q, json!({"query": {"match": {"body": "fox"}}, "highlight": {"require_field_match": false, "fields": {"title": {}, "body": {}}}}), Opt::full().sev(h)).await;
    c.search("highlight wildcard fields + encoder html", Q, json!({"query": {"query_string": {"query": "fox", "fields": ["title", "body"]}}, "highlight": {"encoder": "html", "fields": {"t*": {}, "b*": {}}}}), Opt::full().sev(h)).await;
    c.search(
        "highlight on keyword/prefix query",
        Q,
        json!({"query": {"prefix": {"title": "qui"}}, "highlight": {"fields": {"title": {}}}}),
        Opt::full().sev(h),
    )
    .await;
    c.search("highlight with fvh on non-term-vector field -> parity", Q, json!({"query": {"match": {"body": "fox"}}, "highlight": {"type": "fvh", "fields": {"body": {}}}}), Opt::full()).await;
    c.search("collapse on keyword", Q, json!({"query": {"match_all": {}}, "collapse": {"field": "category"}, "sort": [{"price": {"order": "desc", "missing": "_last"}}], "size": 10}), Opt::full().sev(h)).await;
    c.search("collapse with inner_hits", Q, json!({"query": {"match_all": {}}, "collapse": {"field": "category", "inner_hits": {"name": "top2", "size": 2, "sort": [{"price": {"order": "desc", "missing": "_last"}}]}}, "sort": [{"category": "asc"}], "size": 10}), Opt::full().sev(h)).await;
    c.search("collapse on numeric field", Q, json!({"query": {"match_all": {}}, "collapse": {"field": "meta.a"}, "sort": [{"qty": "asc"}], "size": 10}), Opt::full().sev(h)).await;
    c.search(
        "collapse on text field -> 400",
        Q,
        json!({"query": {"match_all": {}}, "collapse": {"field": "title"}}),
        Opt::err(),
    )
    .await;
    c.search(
        "explain=true",
        Q,
        json!({"query": {"match": {"title": "fox"}}, "explain": true, "size": 2}),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.search("terminate_after", Q, json!({"query": {"match_all": {}}, "terminate_after": 3, "size": 20, "sort": [{"qty": "asc"}]}), Opt::full().sev(Sev::Low)).await;
    c.search(
        "timeout param",
        Q,
        json!({"query": {"match_all": {}}, "timeout": "5s", "size": 1, "sort": [{"qty": "asc"}]}),
        Opt::full(),
    )
    .await;
    c.search(
        "indices_boost on single index",
        Q,
        json!({"query": {"match": {"title": "fox"}}, "indices_boost": [{"diff_parity_q": 2.0}]}),
        Opt::full(),
    )
    .await;
    c.search("empty body", Q, json!({}), Opt::full().sev(h))
        .await;
    c.n(
        "GET _search with no body",
        "GET",
        &format!("/{Q}/_search?size=2&sort=qty:asc"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "URI search q=",
        "GET",
        &format!("/{Q}/_search?q=title:fox&sort=qty:asc"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "URI search q= with df/default_operator",
        "GET",
        &format!("/{Q}/_search?q=quick%20brown&df=body&default_operator=AND"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "URI search _source filtering",
        "GET",
        &format!("/{Q}/_search?q=category:animals&_source=title,price&sort=qty:asc"),
        Opt::full(),
    )
    .await;
    c.n(
        "URI search size/from",
        "GET",
        &format!("/{Q}/_search?q=*:*&size=2&from=1&sort=qty:asc"),
        Opt::full(),
    )
    .await;
    c.n(
        "URI search track_total_hits",
        "GET",
        &format!("/{Q}/_search?q=*:*&track_total_hits=false&size=1&sort=qty:asc"),
        Opt::full(),
    )
    .await;
    c.n(
        "search on missing index -> 404",
        "GET",
        "/diff_parity_q_ghost/_search",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "search missing index with ignore_unavailable",
        "GET",
        &format!("/{Q},diff_parity_q_ghost/_search?ignore_unavailable=true&size=1&sort=qty:asc"),
        Opt::full(),
    )
    .await;
    c.n(
        "search wildcard no-match allow_no_indices=false -> 404",
        "GET",
        "/diff_parity_zzz*/_search?allow_no_indices=false",
        Opt::err(),
    )
    .await;
    c.n(
        "search wildcard no-match",
        "GET",
        "/diff_parity_zzz*/_search",
        Opt::full(),
    )
    .await;

    // counts / explain / validate / field_caps / msearch
    c.n(
        "_count no body",
        "GET",
        &format!("/{Q}/_count"),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_count with query",
        "POST",
        &format!("/{Q}/_count"),
        json!({"query": {"term": {"category": "animals"}}}),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "_count ?q=",
        "GET",
        &format!("/{Q}/_count?q=category:vehicles"),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_count with terminate_after",
        "POST",
        &format!("/{Q}/_count?terminate_after=2"),
        json!({"query": {"match_all": {}}}),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.j(
        "_count invalid query -> 400",
        "POST",
        &format!("/{Q}/_count"),
        json!({"query": {"bogus": {}}}),
        Opt::err(),
    )
    .await;
    c.j(
        "_explain",
        "POST",
        &format!("/{Q}/_explain/1"),
        json!({"query": {"match": {"title": "fox"}}}),
        Opt::pick(&["/matched", "/_id", "/_index", "/explanation/value"]).sev(Sev::Low),
    )
    .await;
    c.j(
        "_explain non-matching",
        "POST",
        &format!("/{Q}/_explain/2"),
        json!({"query": {"match": {"title": "fox"}}}),
        Opt::pick(&["/matched", "/explanation/value"]).sev(Sev::Low),
    )
    .await;
    c.j(
        "_validate/query valid",
        "POST",
        &format!("/{Q}/_validate/query"),
        json!({"query": {"match": {"title": "fox"}}}),
        Opt::pick(&["/valid", "/_shards/failed"]),
    )
    .await;
    c.j(
        "_validate/query invalid",
        "POST",
        &format!("/{Q}/_validate/query"),
        json!({"query": {"bogus": {}}}),
        Opt::full().ignore(&[".error", ".explanations"]),
    )
    .await;
    c.n(
        "_field_caps",
        "GET",
        &format!("/{Q}/_field_caps?fields=title,price,created,category,loc,comments.author"),
        Opt::full().ignore(&[".indices"]).sev(Sev::Medium),
    )
    .await;
    c.n(
        "_mapping/field/*",
        "GET",
        &format!("/{Q}/_mapping/field/pri*"),
        Opt::full(),
    )
    .await;
    c.nd(
        "_msearch",
        "POST",
        &format!("/{Q}/_msearch"),
        ndjson(&[
            json!({}), json!({"query": {"term": {"category": "animals"}}, "sort": [{"qty": "asc"}], "size": 2}),
            json!({"index": Q}), json!({"query": {"match": {"title": "fox"}}, "size": 1}),
            json!({"index": "diff_parity_q_ghost"}), json!({"query": {"match_all": {}}}),
            json!({"index": Q, "search_type": "query_then_fetch"}), json!({"size": 0, "aggs": {"c": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}),
        ]),
        Opt::full().sev(h),
    )
    .await;
    c.nd(
        "_msearch malformed header -> 400",
        "POST",
        "/_msearch",
        "{not json}\n{}\n".to_owned(),
        Opt::err(),
    )
    .await;
    c.nd(
        "_msearch with max_concurrent_searches",
        "POST",
        &format!("/{Q}/_msearch?max_concurrent_searches=2"),
        ndjson(&[
            json!({}),
            json!({"size": 1, "sort": [{"qty": "asc"}]}),
            json!({}),
            json!({"size": 1, "sort": [{"qty": "desc"}]}),
        ]),
        Opt::full(),
    )
    .await;
    c.j("_search/template inline", "POST", &format!("/{Q}/_search/template"), json!({"source": {"query": {"match": {"title": "{{q}}"}}, "size": 3}, "params": {"q": "fox"}}), Opt::full().sev(Sev::Medium)).await;
    c.j(
        "_render/template",
        "POST",
        "/_render/template",
        json!({"source": {"query": {"match": {"title": "{{q}}"}}}, "params": {"q": "fox"}}),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.nd("_msearch/template", "POST", &format!("/{Q}/_msearch/template"), ndjson(&[json!({}), json!({"source": {"query": {"term": {"category": "{{c}}"}}, "size": 1, "sort": [{"qty": "asc"}]}, "params": {"c": "places"}})]), Opt::full().sev(Sev::Low)).await;
    c.j(
        "_search cancel-free scroll missing -> 404",
        "POST",
        "/_search/scroll",
        json!({"scroll_id": "bogus", "scroll": "1m"}),
        Opt::err(),
    )
    .await;
}

async fn cat04b_scroll_pit(c: &mut Ctx) {
    c.cat = "04-scroll-pit";
    let h = Sev::High;
    // Scroll: iterate all 12 docs in pages of 5, compare the concatenated id lists.
    let req = Req {
        method: "POST",
        path: format!("/{Q}/_search?scroll=1m"),
        body: Body::Json(
            json!({"size": 5, "sort": [{"qty": {"order": "asc", "missing": "_last"}}], "query": {"match_all": {}}}),
        ),
    };
    let (o, q) = c.chk("scroll: first page", req, Opt::full().sev(h)).await;
    let (mut so, mut sq) = (o.str_at("/_scroll_id"), q.str_at("/_scroll_id"));
    for page in 2..=4 {
        let (Some(a), Some(b)) = (so.clone(), sq.clone()) else {
            c.custom(
                &format!("scroll: page {page} id available"),
                "POST /_search/scroll",
                format!("scroll_id={so:?}"),
                format!("scroll_id={sq:?}"),
                so.is_some(),
                sq.is_some(),
                h,
                "first page must return _scroll_id",
            );
            break;
        };
        let mk = |id: String| Req {
            method: "POST",
            path: "/_search/scroll".to_owned(),
            body: Body::Json(json!({"scroll": "1m", "scroll_id": id})),
        };
        let (o, q) = c
            .chk_pair(
                &format!("scroll: page {page}"),
                mk(a),
                mk(b),
                Opt::full().sev(h),
            )
            .await;
        so = o.str_at("/_scroll_id");
        sq = q.str_at("/_scroll_id");
    }
    if let (Some(a), Some(b)) = (so, sq) {
        let mk = |id: String| Req {
            method: "DELETE",
            path: "/_search/scroll".to_owned(),
            body: Body::Json(json!({"scroll_id": id})),
        };
        c.chk_pair("scroll: clear", mk(a), mk(b), Opt::full().sev(h))
            .await;
    }
    c.n(
        "scroll: clear _all",
        "DELETE",
        "/_search/scroll/_all",
        Opt::pick(&["/succeeded"]).sev(Sev::Low),
    )
    .await;

    // Scroll snapshot semantics: writes after scroll creation must not be visible.
    c.j(
        "scroll snapshot: create index",
        "PUT",
        "/diff_parity_scroll_snap",
        json!({"settings": one_shard(), "mappings": {"properties": {"n": {"type": "integer"}}}}),
        Opt::full(),
    )
    .await;
    let mut lines = Vec::new();
    for i in 0..6 {
        lines.push(json!({"index": {"_id": i.to_string()}}));
        lines.push(json!({"n": i}));
    }
    c.nd(
        "scroll snapshot: seed",
        "POST",
        "/diff_parity_scroll_snap/_bulk?refresh=true",
        ndjson(&lines),
        Opt::full().ignore(&[".items"]),
    )
    .await;
    let req = Req {
        method: "POST",
        path: "/diff_parity_scroll_snap/_search?scroll=1m".to_owned(),
        body: Body::Json(json!({"size": 2, "sort": [{"n": "asc"}]})),
    };
    let (o, q) = c.chk("scroll snapshot: first page", req, Opt::full()).await;
    c.quiet(
        "PUT",
        "/diff_parity_scroll_snap/_doc/99?refresh=true",
        Some(json!({"n": 99})),
    )
    .await;
    c.quiet(
        "DELETE",
        "/diff_parity_scroll_snap/_doc/5?refresh=true",
        None,
    )
    .await;
    let qx_scroll_id_returned = q.str_at("/_scroll_id").is_some();
    let (mut so, mut sq) = (o.str_at("/_scroll_id"), q.str_at("/_scroll_id"));
    let mut seen_o: Vec<Value> = o.body["hits"]["hits"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|h| h["_id"].clone())
        .collect();
    let mut seen_q: Vec<Value> = q.body["hits"]["hits"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|h| h["_id"].clone())
        .collect();
    for _ in 0..4 {
        let (Some(a), Some(b)) = (so.clone(), sq.clone()) else {
            break;
        };
        let mk = |id: String| Req {
            method: "POST",
            path: "/_search/scroll".to_owned(),
            body: Body::Json(json!({"scroll": "1m", "scroll_id": id})),
        };
        let (req_o, req_q) = (mk(a), mk(b));
        let (ro, rq) = tokio::join!(send(&c.os, &req_o), send(&c.qx, &req_q));
        seen_o.extend(
            ro.body["hits"]["hits"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|h| h["_id"].clone()),
        );
        seen_q.extend(
            rq.body["hits"]["hits"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|h| h["_id"].clone()),
        );
        so = ro.str_at("/_scroll_id");
        sq = rq.str_at("/_scroll_id");
    }
    c.custom(
        "scroll snapshot: concurrent writes invisible to open scroll",
        "scroll(size=2) ; PUT doc 99 ; DELETE doc 5 ; drain scroll",
        format!("{seen_o:?}"),
        format!("{seen_q:?}"),
        true,
        qx_scroll_id_returned && seen_o == seen_q,
        h,
        "scroll must return the original 6 ids {0..5} in order",
    );

    // PIT
    let req = Req {
        method: "POST",
        path: format!("/{Q}/_search/point_in_time?keep_alive=2m"),
        body: Body::None,
    };
    let (o, q) = c
        .chk(
            "pit: create",
            req,
            Opt::pick(&["/_shards/total", "/_shards/failed"])
                .sev(h)
                .ignore(&[".pit_id"]),
        )
        .await;
    if let (Some(po), Some(pq)) = (o.str_at("/pit_id"), q.str_at("/pit_id")) {
        let mk = |pit: &str, extra: Value| {
            let mut b = obj(
                json!({"size": 4, "pit": {"id": pit, "keep_alive": "2m"}, "sort": [{"qty": {"order": "asc", "missing": "_last"}}, {"_shard_doc": "asc"}], "query": {"match_all": {}}}),
            );
            for (k, v) in obj(extra) {
                b.insert(k, v);
            }
            Req {
                method: "POST",
                path: "/_search".to_owned(),
                body: Body::Json(Value::Object(b)),
            }
        };
        let (a, b) = c
            .chk_pair(
                "pit: first page",
                mk(&po, json!({})),
                mk(&pq, json!({})),
                Opt::full().sev(h).ignore(&["._index"]),
            )
            .await;
        // concurrent write after PIT creation must be invisible through the PIT
        c.quiet(
            "PUT",
            &format!("/{Q}/_doc/9001?refresh=true"),
            Some(json!({"title": "late arrival", "qty": 9001, "category": "late"})),
        )
        .await;
        let last_o = a.body["hits"]["hits"]
            .as_array()
            .and_then(|v| v.last())
            .map(|h| h["sort"].clone())
            .unwrap_or(json!([]));
        let last_q = b.body["hits"]["hits"]
            .as_array()
            .and_then(|v| v.last())
            .map(|h| h["sort"].clone())
            .unwrap_or(json!([]));
        c.chk_pair(
            "pit: second page via search_after (sees PIT snapshot)",
            mk(&po, json!({"search_after": last_o})),
            mk(&pq, json!({"search_after": last_q})),
            Opt::full().sev(h).ignore(&["._index"]),
        )
        .await;
        c.chk_pair(
            "pit: tail page excludes doc written after PIT",
            mk(&po, json!({"size": 50, "track_total_hits": true})),
            mk(&pq, json!({"size": 50, "track_total_hits": true})),
            Opt::full().sev(h).ignore(&["._index"]),
        )
        .await;
        let live = c
            .search(
                "pit: live search sees the new doc",
                Q,
                json!({"query": {"term": {"category": "late"}}}),
                Opt::full().sev(h).ignore(&["._score"]),
            )
            .await;
        let _ = live;
        let del = |p: String| Req {
            method: "DELETE",
            path: "/_search/point_in_time".to_owned(),
            body: Body::Json(json!({"pit_id": [p]})),
        };
        c.chk_pair(
            "pit: delete",
            del(po.clone()),
            del(pq.clone()),
            Opt::full().sev(h).ignore(&[".pits[].pit_id"]),
        )
        .await;
        c.chk_pair(
            "pit: search with deleted PIT -> error",
            mk(&po, json!({})),
            mk(&pq, json!({})),
            Opt::err().sev(h),
        )
        .await;
    }
    c.quiet("DELETE", &format!("/{Q}/_doc/9001?refresh=true"), None)
        .await;
    c.n(
        "pit: create on missing index",
        "POST",
        "/diff_parity_q_ghost/_search/point_in_time?keep_alive=1m",
        Opt::err(),
    )
    .await;
    c.n(
        "pit: create without keep_alive -> 400",
        "POST",
        &format!("/{Q}/_search/point_in_time"),
        Opt::err(),
    )
    .await;
    c.n(
        "pit: GET _all",
        "GET",
        "/_search/point_in_time/_all",
        Opt::pick(&["/pits"]).sev(Sev::Low),
    )
    .await;
}
// ---------------------------------------------------------------------------------------------
// 05 — Aggregations & pipeline aggregations
// ---------------------------------------------------------------------------------------------

async fn cat05_aggs(c: &mut Ctx) {
    c.cat = "05-aggregations";
    let h = Sev::High;
    let a = |aggs: Value| json!({"size": 0, "aggs": aggs});
    let cases: Vec<(&str, Value)> = vec![
        (
            "terms keyword (key order)",
            a(json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}}})),
        ),
        (
            "terms keyword default order (count desc)",
            a(json!({"x": {"terms": {"field": "category"}}})),
        ),
        (
            "terms size 2 + doc_count_error",
            a(
                json!({"x": {"terms": {"field": "category", "size": 2, "order": [{"_count": "desc"}, {"_key": "asc"}]}}}),
            ),
        ),
        (
            "terms on multi-valued tags",
            a(
                json!({"x": {"terms": {"field": "tags", "order": [{"_count": "desc"}, {"_key": "asc"}]}}}),
            ),
        ),
        (
            "terms min_doc_count 2",
            a(
                json!({"x": {"terms": {"field": "tags", "min_doc_count": 2, "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "terms min_doc_count 0 shows empty",
            a(
                json!({"x": {"terms": {"field": "category", "min_doc_count": 0, "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "terms include/exclude regex",
            a(
                json!({"x": {"terms": {"field": "tags", "include": "f.*", "exclude": "fast", "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "terms include/exclude lists",
            a(
                json!({"x": {"terms": {"field": "tags", "include": ["fast", "red", "pro"], "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "terms missing bucket",
            a(
                json!({"x": {"terms": {"field": "tags", "missing": "N/A", "order": [{"_count": "desc"}, {"_key": "asc"}]}}}),
            ),
        ),
        (
            "terms on boolean",
            a(json!({"x": {"terms": {"field": "in_stock"}}})),
        ),
        (
            "terms on numeric",
            a(json!({"x": {"terms": {"field": "meta.b", "size": 3, "order": {"_key": "asc"}}}})),
        ),
        (
            "terms on ip",
            a(json!({"x": {"terms": {"field": "ip", "size": 20, "order": {"_key": "asc"}}}})),
        ),
        (
            "terms on date",
            a(json!({"x": {"terms": {"field": "created", "size": 3, "order": {"_key": "desc"}}}})),
        ),
        (
            "terms on text -> 400",
            a(json!({"x": {"terms": {"field": "title"}}})),
        ),
        (
            "terms with sub-aggs",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"avg_price": {"avg": {"field": "price"}}, "max_qty": {"max": {"field": "qty"}}, "tags": {"terms": {"field": "tags", "size": 2, "order": [{"_count": "desc"}, {"_key": "asc"}]}}}}}),
            ),
        ),
        (
            "terms ordered by sub-agg",
            a(
                json!({"x": {"terms": {"field": "category", "order": [{"avg_price": "desc"}, {"_key": "asc"}]}, "aggs": {"avg_price": {"avg": {"field": "price"}}}}}),
            ),
        ),
        (
            "terms ordered by _count asc",
            a(
                json!({"x": {"terms": {"field": "category", "order": [{"_count": "asc"}, {"_key": "asc"}]}}}),
            ),
        ),
        (
            "terms show_term_doc_count_error",
            a(
                json!({"x": {"terms": {"field": "category", "show_term_doc_count_error": true, "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "terms collect_mode breadth_first",
            a(
                json!({"x": {"terms": {"field": "category", "collect_mode": "breadth_first", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}}),
            ),
        ),
        (
            "terms on script",
            a(
                json!({"x": {"terms": {"script": {"source": "doc['category'].value + '-' + doc['in_stock'].value"}, "order": {"_key": "asc"}}}}),
            ),
        ),
        (
            "multi_terms",
            a(
                json!({"x": {"multi_terms": {"terms": [{"field": "category"}, {"field": "in_stock"}], "order": [{"_count": "desc"}, {"_key": "asc"}]}}}),
            ),
        ),
        (
            "multi_terms with sub-agg",
            a(
                json!({"x": {"multi_terms": {"terms": [{"field": "category"}, {"field": "meta.a"}], "size": 4, "order": [{"_count": "desc"}, {"_key": "asc"}]}, "aggs": {"s": {"sum": {"field": "qty"}}}}}),
            ),
        ),
        (
            "histogram",
            a(json!({"x": {"histogram": {"field": "price", "interval": 100}}})),
        ),
        (
            "histogram min_doc_count 0 + offset",
            a(
                json!({"x": {"histogram": {"field": "qty", "interval": 25, "offset": 5, "min_doc_count": 0}}}),
            ),
        ),
        (
            "histogram extended_bounds",
            a(
                json!({"x": {"histogram": {"field": "qty", "interval": 20, "min_doc_count": 0, "extended_bounds": {"min": -20, "max": 140}}}}),
            ),
        ),
        (
            "histogram keyed",
            a(json!({"x": {"histogram": {"field": "qty", "interval": 50, "keyed": true}}})),
        ),
        (
            "histogram order by key desc",
            a(
                json!({"x": {"histogram": {"field": "qty", "interval": 20, "order": {"_key": "desc"}}}}),
            ),
        ),
        (
            "date_histogram calendar month",
            a(json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month"}}})),
        ),
        (
            "date_histogram calendar quarter",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}}}),
            ),
        ),
        (
            "date_histogram calendar week",
            a(json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "week"}}})),
        ),
        (
            "date_histogram calendar day + format",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "1d", "format": "yyyy-MM-dd", "min_doc_count": 1}}}),
            ),
        ),
        (
            "date_histogram fixed 30d",
            a(json!({"x": {"date_histogram": {"field": "created", "fixed_interval": "30d"}}})),
        ),
        (
            "date_histogram fixed 12h",
            a(
                json!({"x": {"date_histogram": {"field": "created", "fixed_interval": "12h", "min_doc_count": 1}}}),
            ),
        ),
        (
            "date_histogram min_doc_count 0 gap fill",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month", "min_doc_count": 0}}}),
            ),
        ),
        (
            "date_histogram extended_bounds",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month", "min_doc_count": 0, "extended_bounds": {"min": "2023-11-01", "max": "2024-11-01"}}}}),
            ),
        ),
        (
            "date_histogram time_zone",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "day", "time_zone": "+05:30", "format": "yyyy-MM-dd HH:mm", "min_doc_count": 1}}}),
            ),
        ),
        (
            "date_histogram offset",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month", "offset": "+6h"}}}),
            ),
        ),
        (
            "date_histogram keyed",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter", "keyed": true, "format": "yyyy-MM-dd"}}}),
            ),
        ),
        (
            "date_histogram with sub-agg",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"p": {"sum": {"field": "price"}}, "n": {"value_count": {"field": "qty"}}}}}),
            ),
        ),
        (
            "date_histogram interval (deprecated)",
            a(json!({"x": {"date_histogram": {"field": "created", "interval": "month"}}})),
        ),
        (
            "date_histogram missing interval -> 400",
            a(json!({"x": {"date_histogram": {"field": "created"}}})),
        ),
        (
            "auto_date_histogram",
            a(json!({"x": {"auto_date_histogram": {"field": "created", "buckets": 4}}})),
        ),
        (
            "range agg",
            a(
                json!({"x": {"range": {"field": "price", "ranges": [{"to": 20}, {"from": 20, "to": 500}, {"from": 500}]}}}),
            ),
        ),
        (
            "range agg keyed + custom keys",
            a(
                json!({"x": {"range": {"field": "price", "keyed": true, "ranges": [{"key": "cheap", "to": 20}, {"key": "mid", "from": 20, "to": 500}, {"key": "premium", "from": 500}]}}}),
            ),
        ),
        (
            "range agg with sub-agg",
            a(
                json!({"x": {"range": {"field": "qty", "ranges": [{"to": 10}, {"from": 10}]}, "aggs": {"a": {"avg": {"field": "rating"}}}}}),
            ),
        ),
        (
            "date_range agg",
            a(
                json!({"x": {"date_range": {"field": "created", "format": "yyyy-MM-dd", "ranges": [{"to": "2024-03-01"}, {"from": "2024-03-01", "to": "2024-07-01"}, {"from": "2024-07-01"}]}}}),
            ),
        ),
        (
            "ip_range agg",
            a(
                json!({"x": {"ip_range": {"field": "ip", "ranges": [{"mask": "192.168.0.0/16"}, {"from": "10.0.0.0", "to": "10.0.0.255"}]}}}),
            ),
        ),
        (
            "filter agg",
            a(
                json!({"x": {"filter": {"term": {"category": "animals"}}, "aggs": {"p": {"avg": {"field": "price"}}}}}),
            ),
        ),
        (
            "filters agg named",
            a(
                json!({"x": {"filters": {"filters": {"animals": {"term": {"category": "animals"}}, "pricey": {"range": {"price": {"gte": 100}}}}}}}),
            ),
        ),
        (
            "filters agg anonymous + other bucket",
            a(
                json!({"x": {"filters": {"other_bucket": true, "other_bucket_key": "rest", "filters": [{"term": {"category": "animals"}}, {"term": {"category": "vehicles"}}]}}}),
            ),
        ),
        (
            "filters with sub-agg",
            a(
                json!({"x": {"filters": {"filters": {"a": {"term": {"in_stock": true}}, "b": {"term": {"in_stock": false}}}}, "aggs": {"s": {"sum": {"field": "qty"}}}}}),
            ),
        ),
        (
            "global agg",
            json!({"size": 0, "query": {"term": {"category": "animals"}}, "aggs": {"g": {"global": {}, "aggs": {"c": {"value_count": {"field": "qty"}}}}, "local": {"value_count": {"field": "qty"}}}}),
        ),
        (
            "missing agg",
            a(json!({"x": {"missing": {"field": "price"}}})),
        ),
        (
            "nested agg",
            a(
                json!({"x": {"nested": {"path": "comments"}, "aggs": {"authors": {"terms": {"field": "comments.author", "order": [{"_count": "desc"}, {"_key": "asc"}]}}, "avg_stars": {"avg": {"field": "comments.stars"}}}}}),
            ),
        ),
        (
            "nested agg + reverse_nested",
            a(
                json!({"x": {"nested": {"path": "comments"}, "aggs": {"by_author": {"terms": {"field": "comments.author", "order": {"_key": "asc"}}, "aggs": {"back": {"reverse_nested": {}, "aggs": {"cats": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}}}}}}),
            ),
        ),
        (
            "nested agg with filter",
            a(
                json!({"x": {"nested": {"path": "comments"}, "aggs": {"f": {"filter": {"range": {"comments.stars": {"gte": 4}}}, "aggs": {"c": {"value_count": {"field": "comments.stars"}}}}}}}),
            ),
        ),
        ("stats", a(json!({"x": {"stats": {"field": "price"}}}))),
        ("stats on int", a(json!({"x": {"stats": {"field": "qty"}}}))),
        (
            "extended_stats",
            a(json!({"x": {"extended_stats": {"field": "rating"}}})),
        ),
        (
            "extended_stats sigma 3",
            a(json!({"x": {"extended_stats": {"field": "qty", "sigma": 3}}})),
        ),
        ("avg", a(json!({"x": {"avg": {"field": "price"}}}))),
        (
            "avg missing value",
            a(json!({"x": {"avg": {"field": "price", "missing": 0}}})),
        ),
        (
            "avg on empty set",
            json!({"size": 0, "query": {"match_none": {}}, "aggs": {"x": {"avg": {"field": "price"}}, "m": {"max": {"field": "price"}}, "s": {"sum": {"field": "price"}}, "st": {"stats": {"field": "price"}}}}),
        ),
        (
            "min/max/sum",
            a(
                json!({"mn": {"min": {"field": "price"}}, "mx": {"max": {"field": "price"}}, "sm": {"sum": {"field": "price"}}}),
            ),
        ),
        (
            "min/max on date",
            a(json!({"mn": {"min": {"field": "created"}}, "mx": {"max": {"field": "created"}}})),
        ),
        (
            "min/max on long",
            a(
                json!({"mn": {"min": {"field": "big"}}, "mx": {"max": {"field": "big"}}, "sm": {"sum": {"field": "big"}}, "av": {"avg": {"field": "big"}}}),
            ),
        ),
        (
            "value_count",
            a(
                json!({"x": {"value_count": {"field": "tags"}}, "y": {"value_count": {"field": "price"}}}),
            ),
        ),
        (
            "cardinality",
            a(
                json!({"x": {"cardinality": {"field": "category"}}, "y": {"cardinality": {"field": "tags"}}, "z": {"cardinality": {"field": "price"}}}),
            ),
        ),
        (
            "cardinality precision_threshold",
            a(json!({"x": {"cardinality": {"field": "brand", "precision_threshold": 100}}})),
        ),
        (
            "cardinality with script",
            a(
                json!({"x": {"cardinality": {"script": {"source": "doc['category'].value + doc['in_stock'].value"}}}}),
            ),
        ),
        (
            "percentiles default",
            a(json!({"x": {"percentiles": {"field": "price"}}})),
        ),
        (
            "percentiles custom + keyed false",
            a(
                json!({"x": {"percentiles": {"field": "qty", "percents": [10, 50, 90], "keyed": false}}}),
            ),
        ),
        (
            "percentiles hdr",
            a(
                json!({"x": {"percentiles": {"field": "qty", "percents": [50, 99], "hdr": {"number_of_significant_value_digits": 3}}}}),
            ),
        ),
        (
            "percentiles tdigest compression",
            a(
                json!({"x": {"percentiles": {"field": "price", "percents": [25, 75], "tdigest": {"compression": 200}}}}),
            ),
        ),
        (
            "percentile_ranks",
            a(json!({"x": {"percentile_ranks": {"field": "price", "values": [10, 100, 1000]}}})),
        ),
        (
            "median_absolute_deviation",
            a(json!({"x": {"median_absolute_deviation": {"field": "qty"}}})),
        ),
        (
            "weighted_avg",
            a(
                json!({"x": {"weighted_avg": {"value": {"field": "price"}, "weight": {"field": "qty"}}}}),
            ),
        ),
        (
            "string_stats -> 400",
            a(json!({"x": {"string_stats": {"field": "category"}}})),
        ),
        (
            "boxplot -> 400",
            a(json!({"x": {"boxplot": {"field": "qty"}}})),
        ),
        (
            "geo_bounds",
            a(json!({"x": {"geo_bounds": {"field": "loc"}}})),
        ),
        (
            "geo_centroid",
            a(json!({"x": {"geo_centroid": {"field": "loc"}}})),
        ),
        (
            "geo_distance agg",
            a(
                json!({"x": {"geo_distance": {"field": "loc", "origin": {"lat": 40.0, "lon": -74.0}, "unit": "km", "ranges": [{"to": 100}, {"from": 100, "to": 5000}, {"from": 5000}]}}}),
            ),
        ),
        (
            "geohash_grid",
            a(json!({"x": {"geohash_grid": {"field": "loc", "precision": 2}}})),
        ),
        (
            "geotile_grid",
            a(json!({"x": {"geotile_grid": {"field": "loc", "precision": 3}}})),
        ),
        (
            "top_hits",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"top": {"top_hits": {"size": 1, "sort": [{"price": {"order": "desc", "missing": "_last"}}], "_source": ["title", "price"]}}}}}),
            ),
        ),
        (
            "top_hits with from + docvalue",
            a(
                json!({"x": {"terms": {"field": "in_stock", "order": {"_key": "asc"}}, "aggs": {"top": {"top_hits": {"size": 2, "from": 1, "sort": [{"qty": "asc"}], "_source": false, "docvalue_fields": ["qty"]}}}}}),
            ),
        ),
        (
            "composite",
            a(
                json!({"x": {"composite": {"size": 3, "sources": [{"c": {"terms": {"field": "category"}}}, {"s": {"terms": {"field": "in_stock", "order": "desc"}}}]}}}),
            ),
        ),
        (
            "composite after_key",
            a(
                json!({"x": {"composite": {"size": 3, "sources": [{"c": {"terms": {"field": "category"}}}], "after": {"c": "animals"}}}}),
            ),
        ),
        (
            "composite date_histogram source",
            a(
                json!({"x": {"composite": {"size": 10, "sources": [{"d": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}}}, {"c": {"terms": {"field": "category"}}}]}}}),
            ),
        ),
        (
            "composite histogram source",
            a(
                json!({"x": {"composite": {"size": 10, "sources": [{"h": {"histogram": {"field": "qty", "interval": 25}}}]}}}),
            ),
        ),
        (
            "significant_terms",
            json!({"size": 0, "query": {"term": {"category": "animals"}}, "aggs": {"x": {"significant_terms": {"field": "tags", "min_doc_count": 1}}}}),
        ),
        (
            "sampler",
            a(
                json!({"x": {"sampler": {"shard_size": 100}, "aggs": {"c": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}}),
            ),
        ),
        (
            "adjacency_matrix",
            a(
                json!({"x": {"adjacency_matrix": {"filters": {"a": {"term": {"category": "animals"}}, "b": {"term": {"in_stock": true}}}}}}),
            ),
        ),
        (
            "diversified_sampler",
            a(
                json!({"x": {"diversified_sampler": {"shard_size": 100, "field": "category"}, "aggs": {"c": {"value_count": {"field": "qty"}}}}}),
            ),
        ),
        (
            "rare_terms",
            a(json!({"x": {"rare_terms": {"field": "tags", "max_doc_count": 1}}})),
        ),
        (
            "variable_width_histogram",
            a(json!({"x": {"variable_width_histogram": {"field": "qty", "buckets": 3}}})),
        ),
        (
            "avg with script",
            a(
                json!({"x": {"avg": {"script": {"source": "doc['price'].size() == 0 ? 0 : doc['price'].value * 2"}}}}),
            ),
        ),
        (
            "sum with script + params",
            a(
                json!({"x": {"sum": {"script": {"source": "doc['qty'].size() == 0 ? 0 : doc['qty'].value * params.f", "params": {"f": 3}}}}}),
            ),
        ),
        (
            "aggs under query",
            json!({"size": 0, "query": {"range": {"price": {"gte": 10, "lte": 1000}}}, "aggs": {"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"p": {"sum": {"field": "price"}}}}}}),
        ),
        (
            "agg + hits together",
            json!({"size": 2, "sort": [{"qty": "asc"}], "query": {"term": {"in_stock": true}}, "aggs": {"x": {"avg": {"field": "rating"}}}}),
        ),
        (
            "agg named with special chars",
            a(json!({"my-agg.v1": {"terms": {"field": "category", "order": {"_key": "asc"}}}})),
        ),
        (
            "typed_keys",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}}, "y": {"avg": {"field": "price"}}, "z": {"percentiles": {"field": "qty"}}}),
            ),
        ),
        // pipeline aggs
        (
            "pipeline avg_bucket",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}, "avg_s": {"avg_bucket": {"buckets_path": "x>s"}}}),
            ),
        ),
        (
            "pipeline sum_bucket",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}, "sum_s": {"sum_bucket": {"buckets_path": "x>s"}}}),
            ),
        ),
        (
            "pipeline max/min_bucket",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}, "mx": {"max_bucket": {"buckets_path": "x>s"}}, "mn": {"min_bucket": {"buckets_path": "x>s"}}}),
            ),
        ),
        (
            "pipeline stats_bucket / extended_stats_bucket",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}, "st": {"stats_bucket": {"buckets_path": "x>s"}}, "est": {"extended_stats_bucket": {"buckets_path": "x>s"}}}),
            ),
        ),
        (
            "pipeline percentiles_bucket",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}, "p": {"percentiles_bucket": {"buckets_path": "x>s", "percents": [25, 50, 75]}}}),
            ),
        ),
        (
            "pipeline derivative",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"s": {"sum": {"field": "qty"}}, "d": {"derivative": {"buckets_path": "s"}}}}}),
            ),
        ),
        (
            "pipeline derivative gap_policy insert_zeros + unit",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month", "min_doc_count": 0}, "aggs": {"s": {"sum": {"field": "qty"}}, "d": {"derivative": {"buckets_path": "s", "gap_policy": "insert_zeros"}}}}}),
            ),
        ),
        (
            "pipeline second derivative",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"s": {"sum": {"field": "qty"}}, "d1": {"derivative": {"buckets_path": "s"}}, "d2": {"derivative": {"buckets_path": "d1"}}}}}),
            ),
        ),
        (
            "pipeline cumulative_sum",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"s": {"sum": {"field": "qty"}}, "cs": {"cumulative_sum": {"buckets_path": "s"}}}}}),
            ),
        ),
        (
            "pipeline cumulative_cardinality -> 400",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"u": {"cardinality": {"field": "category"}}, "cc": {"cumulative_cardinality": {"buckets_path": "u"}}}}}),
            ),
        ),
        (
            "pipeline moving_avg-like moving_fn",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month"}, "aggs": {"s": {"sum": {"field": "qty"}}, "m": {"moving_fn": {"buckets_path": "s", "window": 2, "script": "MovingFunctions.unweightedAvg(values)"}}}}}),
            ),
        ),
        (
            "pipeline serial_diff",
            a(
                json!({"x": {"date_histogram": {"field": "created", "calendar_interval": "month"}, "aggs": {"s": {"sum": {"field": "qty"}}, "sd": {"serial_diff": {"buckets_path": "s", "lag": 1}}}}}),
            ),
        ),
        (
            "pipeline bucket_script",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"p": {"sum": {"field": "price"}}, "q": {"sum": {"field": "qty"}}, "ratio": {"bucket_script": {"buckets_path": {"p": "p", "q": "q"}, "script": "params.q == 0 ? 0 : params.p / params.q"}}}}}),
            ),
        ),
        (
            "pipeline bucket_selector",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"q": {"sum": {"field": "qty"}}, "keep": {"bucket_selector": {"buckets_path": {"q": "q"}, "script": "params.q > 10"}}}}}),
            ),
        ),
        (
            "pipeline bucket_sort",
            a(
                json!({"x": {"terms": {"field": "category", "size": 10, "order": {"_key": "asc"}}, "aggs": {"q": {"sum": {"field": "qty"}}, "bs": {"bucket_sort": {"sort": [{"q": {"order": "desc"}}], "from": 1, "size": 2}}}}}),
            ),
        ),
        (
            "pipeline bucket_sort size only + _key",
            a(
                json!({"x": {"terms": {"field": "tags", "size": 20, "order": {"_key": "asc"}}, "aggs": {"bs": {"bucket_sort": {"sort": [{"_key": {"order": "desc"}}], "size": 3}}}}}),
            ),
        ),
        (
            "pipeline avg_bucket nested path",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}, "aggs": {"inner": {"terms": {"field": "meta.a", "order": {"_key": "asc"}}, "aggs": {"s": {"sum": {"field": "qty"}}}}}}, "a": {"avg_bucket": {"buckets_path": "x>inner>s"}}}),
            ),
        ),
        (
            "pipeline buckets_path _count",
            a(
                json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}}, "mx": {"max_bucket": {"buckets_path": "x>_count"}}}),
            ),
        ),
        (
            "pipeline with bad buckets_path -> 400",
            a(
                json!({"x": {"terms": {"field": "category"}}, "bad": {"avg_bucket": {"buckets_path": "nope>nope"}}}),
            ),
        ),
        (
            "unknown agg type -> 400",
            a(json!({"x": {"nonsense_agg": {"field": "price"}}})),
        ),
        (
            "agg on unmapped field",
            a(
                json!({"x": {"terms": {"field": "ghost"}}, "y": {"avg": {"field": "ghost"}}, "z": {"max": {"field": "ghost"}}}),
            ),
        ),
        ("agg missing field -> 400", a(json!({"x": {"terms": {}}}))),
        (
            "agg with sub-agg on metric -> 400",
            a(json!({"x": {"avg": {"field": "price"}, "aggs": {"y": {"sum": {"field": "qty"}}}}})),
        ),
    ];
    for (name, body) in cases {
        if OS_QUIRK_SKIP.contains(&name) {
            continue;
        }
        let opt = if name.contains("-> 400") {
            Opt::err().sev(h)
        } else {
            Opt::full().sev(h)
        };
        c.search(name, Q, body, opt).await;
    }
    c.j("aggs with ?typed_keys", "POST", &format!("/{Q}/_search?typed_keys=true"), a(json!({"x": {"terms": {"field": "category", "order": {"_key": "asc"}}}, "y": {"avg": {"field": "price"}}, "z": {"percentiles": {"field": "qty"}}, "w": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}}})), Opt::full().sev(h)).await;
    c.j(
        "aggs via _search?size=0 URI + body aggregations alias",
        "POST",
        &format!("/{Q}/_search?size=0"),
        json!({"aggregations": {"x": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "search.max_buckets exceeded -> 400",
        "PUT",
        "/_cluster/settings",
        json!({"transient": {"search.max_buckets": 3}}),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.search(
        "max_buckets limit enforced",
        Q,
        a(json!({"x": {"terms": {"field": "tags", "size": 50}}})),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "restore search.max_buckets",
        "PUT",
        "/_cluster/settings",
        json!({"transient": {"search.max_buckets": null}}),
        Opt::full().sev(Sev::Low),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 06 — Document-by-query & reindex
// ---------------------------------------------------------------------------------------------

async fn seed_dbq(c: &mut Ctx, idx: &str) {
    c.j(&format!("create {idx}"), "PUT", &format!("/{idx}"), json!({"settings": one_shard(), "mappings": {"properties": {"n": {"type": "integer"}, "grp": {"type": "keyword"}, "flag": {"type": "boolean"}, "title": {"type": "text"}}}}), Opt::full()).await;
    let mut lines = Vec::new();
    for i in 1..=20 {
        lines.push(json!({"index": {"_id": i.to_string()}}));
        let grp = ["a", "b", "c", "d"][i % 4];
        lines.push(
            json!({"n": i, "grp": grp, "flag": i % 2 == 0, "title": format!("doc number {i}")}),
        );
    }
    c.nd(
        &format!("seed {idx}"),
        "POST",
        &format!("/{idx}/_bulk?refresh=true"),
        ndjson(&lines),
        Opt::full().ignore(&[".items"]).sev(Sev::High),
    )
    .await;
}

async fn cat06_by_query(c: &mut Ctx) {
    c.cat = "06-by-query-reindex";
    let h = Sev::High;
    let (src, dst) = ("diff_parity_dbq_src", "diff_parity_dbq_dst");
    seed_dbq(c, src).await;
    c.j("create reindex dest", "PUT", &format!("/{dst}"), json!({"settings": one_shard(), "mappings": {"properties": {"n": {"type": "integer"}, "grp": {"type": "keyword"}, "flag": {"type": "boolean"}, "title": {"type": "text"}}}}), Opt::full()).await;
    let ri = Opt::full().sev(h).ignore(&[".took", ".task", ".slice_id"]);
    c.j(
        "_reindex all",
        "POST",
        "/_reindex?refresh=true",
        json!({"source": {"index": src}, "dest": {"index": dst}}),
        ri.clone(),
    )
    .await;
    c.n(
        "reindex dest count",
        "GET",
        &format!("/{dst}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.j(
        "_reindex op_type=create conflicts (abort)",
        "POST",
        "/_reindex",
        json!({"source": {"index": src}, "dest": {"index": dst, "op_type": "create"}}),
        Opt::err().sev(h),
    )
    .await;
    c.j("_reindex op_type=create conflicts=proceed", "POST", "/_reindex?refresh=true", json!({"conflicts": "proceed", "source": {"index": src}, "dest": {"index": dst, "op_type": "create"}}), ri.clone()).await;
    c.j("_reindex with query + max_docs", "POST", "/_reindex?refresh=true", json!({"max_docs": 3, "source": {"index": src, "query": {"term": {"grp": "a"}}, "sort": [{"n": "asc"}]}, "dest": {"index": "diff_parity_dbq_dst2"}}), ri.clone()).await;
    c.n(
        "dst2 contents",
        "GET",
        "/diff_parity_dbq_dst2/_count",
        Opt::full().sev(h),
    )
    .await;
    c.j("_reindex with painless script (modify + noop)", "POST", "/_reindex?refresh=true", json!({"source": {"index": src, "query": {"range": {"n": {"lte": 8}}}}, "dest": {"index": "diff_parity_dbq_dst3"}, "script": {"source": "if (ctx._source.n % 2 == 0) { ctx.op = 'noop' } else { ctx._source.tag = 'odd'; ctx._source.n += 1000 }"}}), ri.clone()).await;
    c.search(
        "dst3 contents after script",
        "diff_parity_dbq_dst3",
        json!({"size": 30, "sort": [{"n": "asc"}]}),
        Opt::full().sev(h).ignore(&["._score"]),
    )
    .await;
    c.j("_reindex with source _source filter", "POST", "/_reindex?refresh=true", json!({"source": {"index": src, "_source": ["n", "grp"], "query": {"range": {"n": {"lte": 3}}}}, "dest": {"index": "diff_parity_dbq_dst4"}}), ri.clone()).await;
    c.search(
        "dst4 only filtered fields",
        "diff_parity_dbq_dst4",
        json!({"size": 30, "sort": [{"n": "asc"}]}),
        Opt::full().sev(h).ignore(&["._score"]),
    )
    .await;
    c.j("_reindex dest version_type=external", "POST", "/_reindex?refresh=true", json!({"conflicts": "proceed", "source": {"index": src, "query": {"range": {"n": {"lte": 3}}}}, "dest": {"index": dst, "version_type": "external"}}), ri.clone()).await;
    c.j(
        "_reindex missing source -> 404",
        "POST",
        "/_reindex",
        json!({"source": {"index": "diff_parity_ghost"}, "dest": {"index": "diff_parity_dbq_x"}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_reindex without dest -> 400",
        "POST",
        "/_reindex",
        json!({"source": {"index": src}}),
        Opt::err(),
    )
    .await;
    c.j(
        "_reindex source==dest -> 400",
        "POST",
        "/_reindex",
        json!({"source": {"index": src}, "dest": {"index": src}}),
        Opt::err(),
    )
    .await;
    c.j(
        "_reindex with size (batch) 4 -> batches",
        "POST",
        "/_reindex?refresh=true",
        json!({"source": {"index": src, "size": 4}, "dest": {"index": "diff_parity_dbq_dst5"}}),
        ri.clone(),
    )
    .await;
    c.j(
        "_reindex with slices=2",
        "POST",
        "/_reindex?refresh=true&slices=2",
        json!({"source": {"index": src}, "dest": {"index": "diff_parity_dbq_dst6"}}),
        Opt::full()
            .sev(Sev::Medium)
            .ignore(&[".took", ".slices", ".batches"]),
    )
    .await;
    c.n(
        "dst6 count",
        "GET",
        "/diff_parity_dbq_dst6/_count",
        Opt::full().sev(Sev::Critical),
    )
    .await;
    // async reindex via task API
    let req = Req {
        method: "POST",
        path: "/_reindex?wait_for_completion=false&refresh=true".to_owned(),
        body: Body::Json(
            json!({"source": {"index": src}, "dest": {"index": "diff_parity_dbq_dst7"}}),
        ),
    };
    let (o, q) = c
        .chk(
            "_reindex wait_for_completion=false",
            req,
            Opt::pick(&["/task"]).ignore(&[".task"]).sev(h),
        )
        .await;
    if let (Some(to), Some(tq)) = (o.str_at("/task"), q.str_at("/task")) {
        let (mut done_o, mut done_q) = (None, None);
        for _ in 0..150 {
            let task_req = |id: &str| Req {
                method: "GET",
                path: format!("/_tasks/{id}"),
                body: Body::None,
            };
            let (req_o, req_q) = (task_req(&to), task_req(&tq));
            let (ro, rq) = tokio::join!(send(&c.os, &req_o), send(&c.qx, &req_q));
            if ro.ptr("/completed") == Some(&json!(true)) {
                done_o = Some(ro);
            }
            if rq.ptr("/completed") == Some(&json!(true)) {
                done_q = Some(rq);
            }
            if done_o.is_some() && done_q.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let field = |r: &Option<Resp>, p: &str| r.as_ref().and_then(|r| r.ptr(p).cloned());
        c.custom(
            "task API: GET _tasks/<id> reports completed reindex with counters",
            "GET /_tasks/<task id> until completed:true",
            format!(
                "completed={:?} response.created={:?} response.total={:?}",
                field(&done_o, "/completed"),
                field(&done_o, "/response/created"),
                field(&done_o, "/response/total")
            ),
            format!(
                "completed={:?} response.created={:?} response.total={:?}",
                field(&done_q, "/completed"),
                field(&done_q, "/response/created"),
                field(&done_q, "/response/total")
            ),
            done_o.is_some(),
            done_q.is_some()
                && field(&done_q, "/response/created") == field(&done_o, "/response/created")
                && field(&done_q, "/response/total") == field(&done_o, "/response/total"),
            h,
            "async by-query tasks complete and expose the final summary",
        );
    }
    c.n(
        "dst7 count (async reindex result)",
        "GET",
        "/diff_parity_dbq_dst7/_count",
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.n(
        "_tasks list",
        "GET",
        "/_tasks?actions=*reindex*&detailed=false",
        Opt::pick(&["/nodes"]).ignore(&["^$.nodes"]).sev(Sev::Low),
    )
    .await;
    c.n(
        "_tasks/<bogus> -> 404",
        "GET",
        "/_tasks/bogus:1",
        Opt::err().sev(Sev::Low),
    )
    .await;

    // _update_by_query
    let ubq = Opt::full().sev(h).ignore(&[".took"]);
    c.j("_update_by_query with script", "POST", &format!("/{src}/_update_by_query?refresh=true&conflicts=proceed"), json!({"query": {"term": {"grp": "a"}}, "script": {"source": "ctx._source.flag = true; ctx._source.n += params.d; ctx._source.touched = 1", "params": {"d": 100}}}), ubq.clone()).await;
    c.search(
        "verify update_by_query effect",
        src,
        json!({"size": 30, "sort": [{"n": "asc"}], "query": {"term": {"grp": "a"}}}),
        Opt::full().sev(h).ignore(&["._score"]),
    )
    .await;
    c.j("_update_by_query script ctx.op=noop/delete", "POST", &format!("/{src}/_update_by_query?refresh=true"), json!({"query": {"term": {"grp": "b"}}, "script": {"source": "if (ctx._source.n < 10) { ctx.op = 'noop' } else if (ctx._source.n > 16) { ctx.op = 'delete' } else { ctx._source.mark = 'm' }"}}), ubq.clone()).await;
    c.search(
        "verify op noop/delete",
        src,
        json!({"size": 30, "sort": [{"n": "asc"}], "query": {"term": {"grp": "b"}}}),
        Opt::full().sev(h).ignore(&["._score"]),
    )
    .await;
    c.j(
        "_update_by_query no script (version bump)",
        "POST",
        &format!("/{src}/_update_by_query?refresh=true"),
        json!({"query": {"term": {"grp": "c"}}}),
        ubq.clone(),
    )
    .await;
    c.n(
        "doc version bumped after no-script update_by_query",
        "GET",
        &format!("/{src}/_doc/3"),
        Opt::full().sev(h),
    )
    .await;
    c.j("_update_by_query max_docs", "POST", &format!("/{src}/_update_by_query?refresh=true"), json!({"max_docs": 2, "query": {"match_all": {}}, "script": {"source": "ctx._source.lim = true"}}), ubq.clone()).await;
    c.n(
        "update_by_query max_docs verification",
        "GET",
        &format!("/{src}/_count?q=lim:true"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.j(
        "_update_by_query on missing index -> 404",
        "POST",
        "/diff_parity_ghost/_update_by_query",
        json!({}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_update_by_query script error -> failure",
        "POST",
        &format!("/{src}/_update_by_query?conflicts=proceed"),
        json!({"query": {"term": {"grp": "d"}}, "script": {"source": "ctx._source.nope.deep = 1"}}),
        Opt::full().sev(h).ignore(&[".took", ".failures"]),
    )
    .await;
    c.j("_update_by_query pipeline-less with query_string", "POST", &format!("/{src}/_update_by_query?refresh=true"), json!({"query": {"query_string": {"query": "title:\"doc number 4\""}}, "script": {"source": "ctx._source.q = 'qs'"}}), ubq.clone()).await;
    c.j(
        "_update_by_query wait_for_completion=false",
        "POST",
        &format!("/{src}/_update_by_query?wait_for_completion=false"),
        json!({"query": {"term": {"grp": "d"}}, "script": {"source": "ctx._source.async = true"}}),
        Opt::pick(&["/task"]).ignore(&[".task"]).sev(h),
    )
    .await;
    // Wait until the async task has applied its update on both sides.
    for client in [&c.os, &c.qx] {
        for _ in 0..600 {
            send(
                client,
                &Req {
                    method: "POST",
                    path: format!("/{src}/_refresh"),
                    body: Body::None,
                },
            )
            .await;
            let r = send(
                client,
                &Req {
                    method: "GET",
                    path: format!("/{src}/_count?q=async:true"),
                    body: Body::None,
                },
            )
            .await;
            if r.u64_at("/count").unwrap_or(0) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    c.n(
        "refresh after async ubq",
        "POST",
        &format!("/{src}/_refresh"),
        Opt::full(),
    )
    .await;
    c.n(
        "async update_by_query applied",
        "GET",
        &format!("/{src}/_count?q=async:true"),
        Opt::full().sev(Sev::Critical),
    )
    .await;

    // _delete_by_query
    let dbq = Opt::full().sev(h).ignore(&[".took"]);
    c.j(
        "_delete_by_query range",
        "POST",
        &format!("/{dst}/_delete_by_query?refresh=true"),
        json!({"query": {"range": {"n": {"lt": 5}}}}),
        dbq.clone(),
    )
    .await;
    c.n(
        "count after delete_by_query",
        "GET",
        &format!("/{dst}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.j(
        "_delete_by_query max_docs",
        "POST",
        &format!("/{dst}/_delete_by_query?refresh=true"),
        json!({"max_docs": 2, "query": {"match_all": {}}, "sort": []}),
        dbq.clone().ignore(&[".failures"]),
    )
    .await;
    c.n(
        "count after max_docs delete",
        "GET",
        &format!("/{dst}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.j(
        "_delete_by_query term + conflicts=proceed",
        "POST",
        &format!("/{dst}/_delete_by_query?refresh=true&conflicts=proceed"),
        json!({"query": {"term": {"grp": "a"}}}),
        dbq.clone(),
    )
    .await;
    c.j(
        "_delete_by_query ?q=",
        "POST",
        &format!("/{dst}/_delete_by_query?refresh=true&q=grp:b"),
        json!({}),
        dbq.clone(),
    )
    .await;
    c.n(
        "count after ?q= delete",
        "GET",
        &format!("/{dst}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.j(
        "_delete_by_query match_all",
        "POST",
        &format!("/{dst}/_delete_by_query?refresh=true"),
        json!({"query": {"match_all": {}}}),
        dbq.clone(),
    )
    .await;
    c.n(
        "count after match_all delete == 0",
        "GET",
        &format!("/{dst}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
    c.n(
        "index still exists after delete_by_query",
        "HEAD",
        &format!("/{dst}"),
        Opt::status(),
    )
    .await;
    c.j(
        "_delete_by_query without query -> 400",
        "POST",
        &format!("/{dst}/_delete_by_query"),
        json!({}),
        Opt::err(),
    )
    .await;
    c.j(
        "_delete_by_query on missing index -> 404",
        "POST",
        "/diff_parity_ghost/_delete_by_query",
        json!({"query": {"match_all": {}}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "_delete_by_query invalid query -> 400",
        "POST",
        &format!("/{src}/_delete_by_query"),
        json!({"query": {"bogus": {}}}),
        Opt::err(),
    )
    .await;
    c.j(
        "_delete_by_query slices=auto",
        "POST",
        &format!("/{src}/_delete_by_query?refresh=true&slices=auto"),
        json!({"query": {"term": {"grp": "d"}}}),
        Opt::full().ignore(&[".took", ".slices"]).sev(Sev::Medium),
    )
    .await;
    c.n(
        "final src count",
        "GET",
        &format!("/{src}/_count"),
        Opt::full().sev(Sev::Critical),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 07 — Painless scripting
// ---------------------------------------------------------------------------------------------

async fn cat07_painless(c: &mut Ctx) {
    c.cat = "07-painless";
    let h = Sev::High;
    let ids = json!({"ids": {"values": ["1", "2", "6", "12"]}});
    let exprs: Vec<(&str, &str, Value)> = vec![
        (
            "double arithmetic",
            "doc['price'].size() == 0 ? 0.0 : doc['price'].value * 2",
            json!({}),
        ),
        (
            "integer division and modulo",
            "doc['qty'].size() == 0 ? -1 : (doc['qty'].value / 3) * 10 + doc['qty'].value % 3",
            json!({}),
        ),
        (
            "params",
            "params.factor * (doc['qty'].size() == 0 ? 0 : doc['qty'].value) + params.offset",
            json!({"factor": 3, "offset": 0.5}),
        ),
        (
            "string concat + upper",
            "doc['category'].value.toUpperCase() + '-' + doc['qty'].size()",
            json!({}),
        ),
        (
            "string methods",
            "doc['title.raw'].value.substring(0, 3) + '|' + doc['title.raw'].value.length() + '|' + doc['title.raw'].value.indexOf('o')",
            json!({}),
        ),
        (
            "list size / values",
            "doc['tags'].size() == 0 ? 'none' : doc['tags'].size() + ':' + doc['tags'].get(0) + ':' + String.join(',', doc['tags'])",
            json!({}),
        ),
        (
            "Math functions",
            "Math.log(Math.abs(doc['price'].size() == 0 ? 1.0 : doc['price'].value) + 1) + Math.sqrt(16) + Math.pow(2, 10) + Math.max(1, 2) + Math.floor(2.7) + Math.ceil(2.1) + Math.round(2.5)",
            json!({}),
        ),
        (
            "for loop + def",
            "def s = 0; for (int i = 0; i < 10; i++) { s += i * i; } return s;",
            json!({}),
        ),
        (
            "foreach over list",
            "def out = []; for (def t : doc['tags']) { out.add(t.length()); } return out;",
            json!({}),
        ),
        (
            "map and list literals",
            "Map m = new HashMap(); m.put('a', 1); m['b'] = 2; List l = [1, 2, 3]; return m.a + m.b + l.size() + l[2];",
            json!({}),
        ),
        (
            "ternary + boolean",
            "def r = doc['rating'].size() == 0 ? 'none' : (doc['rating'].value > 4 ? 'high' : 'low'); return doc['in_stock'].value ? 'in:' + r : 'out';",
            json!({}),
        ),
        (
            "date getYear/getMonth",
            "doc['created'].value.getYear() * 100 + doc['created'].value.getMonthValue()",
            json!({}),
        ),
        (
            "date toEpochMilli",
            "doc['created'].value.toInstant().toEpochMilli()",
            json!({}),
        ),
        (
            "date dayOfWeek",
            "doc['created'].value.getDayOfWeek().toString()",
            json!({}),
        ),
        (
            "regex match",
            "doc['title.raw'].value =~ /^[A-Z][a-z]+/ ? 'cap' : 'other'",
            json!({}),
        ),
        (
            "regex replaceAll",
            "doc['title.raw'].value.replace('o', '0')",
            json!({}),
        ),
        (
            "Integer.parseInt / Double.parseDouble",
            "Integer.parseInt('42') + Double.parseDouble('1.5')",
            json!({}),
        ),
        (
            "long overflow / large value",
            "doc['big'].size() == 0 ? 0L : doc['big'].value * 2L",
            json!({}),
        ),
        (
            "float precision",
            "doc['rating'].size() == 0 ? 0.0 : doc['rating'].value",
            json!({}),
        ),
        (
            "char / string comparison",
            "'abc'.compareTo('abd') + ('x'.equals('x') ? 10 : 0)",
            json!({}),
        ),
        (
            "List sort + Collections",
            "List l = new ArrayList(); l.add(3); l.add(1); l.add(2); Collections.sort(l); return l;",
            json!({}),
        ),
        (
            "StringBuilder",
            "StringBuilder sb = new StringBuilder(); for (int i = 0; i < 3; i++) { sb.append(i).append(','); } return sb.toString();",
            json!({}),
        ),
        (
            "geo point lat/lon",
            "doc['loc'].size() == 0 ? 0.0 : doc['loc'].lat + doc['loc'].lon",
            json!({}),
        ),
        (
            "geo arcDistance",
            "doc['loc'].size() == 0 ? 0.0 : doc['loc'].arcDistance(40.0, -74.0)",
            json!({}),
        ),
        (
            "ip field value",
            "doc['ip'].size() == 0 ? 'none' : doc['ip'].value",
            json!({}),
        ),
        ("boolean doc value", "doc['in_stock'].value", json!({})),
        (
            "_source access via params._source",
            "params._source.title",
            json!({}),
        ),
        (
            "_score unavailable in script_fields (parity)",
            "_score",
            json!({}),
        ),
        (
            "exception: missing doc value -> error parity",
            "doc['price'].value",
            json!({}),
        ),
        (
            "exception: unknown method -> compile error",
            "doc['qty'].value.noSuchMethod()",
            json!({}),
        ),
        (
            "exception: division by zero",
            "int z = doc['qty'].size() - doc['qty'].size(); return 1 / z;",
            json!({}),
        ),
        (
            "exception: infinite loop guard",
            "while (true) { }",
            json!({}),
        ),
        (
            "Objects/Optional-like null handling",
            "def x = null; return x == null ? 'null' : 'nn';",
            json!({}),
        ),
        (
            "Instant / ZonedDateTime parse",
            "ZonedDateTime.parse('2024-01-15T10:30:00Z').getHour()",
            json!({}),
        ),
        (
            "String.format-less join",
            "String.join('-', ['a','b','c'])",
            json!({}),
        ),
        (
            "emit-less Math.random bounded",
            "Math.random() < 2 ? 1 : 0",
            json!({}),
        ),
    ];
    for (name, src, params) in exprs {
        let expect_err =
            name.starts_with("exception: unknown") || name.starts_with("exception: infinite");
        let opt = if expect_err {
            Opt::err().sev(h)
        } else {
            Opt::full().sev(h)
        };
        c.search(
            &format!("script_fields: {name}"),
            Q,
            json!({"query": ids, "sort": [{"qty": {"order": "asc", "missing": "_last"}}], "_source": false, "script_fields": {"f": {"script": {"lang": "painless", "source": src, "params": params}}}}),
            opt,
        )
        .await;
    }
    for (name, src) in [
        (
            "script_score doc value",
            "doc['rating'].size() == 0 ? 0 : doc['rating'].value * params.f",
        ),
        ("script_score uses _score", "_score * 2 + 1"),
        (
            "script_score Math.log + decay",
            "Math.log(1 + (doc['qty'].size() == 0 ? 0 : doc['qty'].value))",
        ),
        ("script_score negative score -> error parity", "-1.0"),
        ("script_score returns int", "(int) 3"),
        (
            "script_score saturation/sigmoid helpers",
            "saturation(doc['qty'].size() == 0 ? 0 : doc['qty'].value, 10)",
        ),
        (
            "script_score decayNumericLinear",
            "decayNumericLinear(50.0, 10.0, 5.0, 0.5, doc['qty'].size() == 0 ? 0.0 : doc['qty'].value)",
        ),
        (
            "script_score randomScore-free sigmoid",
            "sigmoid(doc['qty'].size() == 0 ? 0 : doc['qty'].value, 10, 2)",
        ),
    ] {
        let opt = if name.contains("error parity") {
            Opt::err().sev(h)
        } else {
            Opt::full().sev(h)
        };
        c.search(name, Q, json!({"size": 12, "query": {"script_score": {"query": {"match": {"body": "the"}}, "script": {"source": src, "params": {"f": 2}}}}}), opt).await;
    }
    c.search("script_score min_score + boost_mode", Q, json!({"size": 12, "query": {"script_score": {"query": {"match_all": {}}, "script": {"source": "doc['qty'].size() == 0 ? 0.1 : doc['qty'].value"}, "min_score": 10, "boost": 2}}}), Opt::full().sev(h)).await;
    c.j("PUT stored script", "PUT", "/_scripts/diff_parity_s1", json!({"script": {"lang": "painless", "source": "doc['qty'].size() == 0 ? 0 : doc['qty'].value * params.m"}}), Opt::full().sev(h)).await;
    c.n(
        "GET stored script",
        "GET",
        "/_scripts/diff_parity_s1",
        Opt::full().sev(h),
    )
    .await;
    c.search("script_score with stored script id", Q, json!({"size": 12, "query": {"script_score": {"query": {"match_all": {}}, "script": {"id": "diff_parity_s1", "params": {"m": 3}}}}}), Opt::full().sev(h)).await;
    c.search("script_fields with stored script id", Q, json!({"query": ids, "sort": [{"qty": {"order": "asc", "missing": "_last"}}], "_source": false, "script_fields": {"f": {"script": {"id": "diff_parity_s1", "params": {"m": 7}}}}}), Opt::full().sev(h)).await;
    c.j(
        "PUT stored script invalid -> 400",
        "PUT",
        "/_scripts/diff_parity_s2",
        json!({"script": {"lang": "painless", "source": "this is not (valid"}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "DELETE stored script",
        "DELETE",
        "/_scripts/diff_parity_s1",
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "GET deleted stored script",
        "GET",
        "/_scripts/diff_parity_s1",
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_scripts/painless/_execute basic",
        "POST",
        "/_scripts/painless/_execute",
        json!({"script": {"source": "params.a + params.b", "params": {"a": 1, "b": 2}}}),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "_scripts/painless/_execute string result",
        "POST",
        "/_scripts/painless/_execute",
        json!({"script": {"source": "'x' + params.n", "params": {"n": 5}}}),
        Opt::full().sev(h),
    )
    .await;
    c.j("_scripts/painless/_execute with index context", "POST", "/_scripts/painless/_execute", json!({"script": {"source": "doc['qty'].value * 2"}, "context": "score", "context_setup": {"index": Q, "document": {"qty": 21}}}), Opt::full().sev(Sev::Medium)).await;
    c.j(
        "_scripts/painless/_execute compile error -> 400",
        "POST",
        "/_scripts/painless/_execute",
        json!({"script": {"source": "this is not painless((("}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "_script_context",
        "GET",
        "/_script_context",
        Opt::pick(&["/contexts[0]/name"]).sev(Sev::Low),
    )
    .await;
    c.n(
        "_script_language",
        "GET",
        "/_script_language",
        Opt::pick(&["/types_allowed"]).sev(Sev::Low),
    )
    .await;

    // runtime_mappings
    let rm = json!({"price_x2": {"type": "double", "script": {"source": "if (doc['price'].size() != 0) emit(doc['price'].value * 2)"}}, "cat_up": {"type": "keyword", "script": {"source": "emit(doc['category'].value.toUpperCase())"}}, "year": {"type": "long", "script": {"source": "emit(doc['created'].value.getYear())"}}, "is_pricey": {"type": "boolean", "script": {"source": "emit(doc['price'].size() != 0 && doc['price'].value > 100)"}}});
    c.search("runtime_mappings: fields API", Q, json!({"size": 12, "runtime_mappings": rm, "fields": ["price_x2", "cat_up", "year", "is_pricey"], "_source": false, "sort": [{"qty": {"order": "asc", "missing": "_last"}}]}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: query on runtime field", Q, json!({"size": 12, "runtime_mappings": rm, "query": {"range": {"price_x2": {"gte": 100}}}, "sort": [{"price_x2": "asc"}], "_source": false}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: terms on runtime keyword", Q, json!({"size": 0, "runtime_mappings": rm, "aggs": {"c": {"terms": {"field": "cat_up", "order": {"_key": "asc"}}}}}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: stats agg on runtime double", Q, json!({"size": 0, "runtime_mappings": rm, "aggs": {"s": {"stats": {"field": "price_x2"}}, "y": {"terms": {"field": "year", "order": {"_key": "asc"}}}}}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: boolean runtime term", Q, json!({"size": 12, "runtime_mappings": rm, "query": {"term": {"is_pricey": true}}, "sort": [{"qty": "asc"}], "_source": false}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: shadows mapped field", Q, json!({"size": 3, "runtime_mappings": {"qty": {"type": "long", "script": {"source": "emit(42)"}}}, "query": {"term": {"qty": 42}}, "_source": false, "sort": [{"price": "asc"}]}), Opt::full().sev(Sev::Medium).ignore(&["._score"])).await;
    c.search("runtime_mappings: invalid script -> 400", Q, json!({"runtime_mappings": {"bad": {"type": "long", "script": {"source": "emit(((("}}}, "fields": ["bad"]}), Opt::err().sev(Sev::Low)).await;
    c.search("runtime_mappings: emit wrong type -> error parity", Q, json!({"runtime_mappings": {"bad": {"type": "long", "script": {"source": "emit('not a number')"}}}, "fields": ["bad"]}), Opt::err().sev(Sev::Low)).await;
    // derived fields (search-time + mapping-time)
    let df = json!({"d_price": {"type": "double", "script": {"source": "emit(doc['price'].size() == 0 ? 0.0 : doc['price'].value * 2)"}}, "d_cat": {"type": "keyword", "script": {"source": "emit(doc['category'].value + '!')"}}, "d_len": {"type": "long", "script": {"source": "emit(params._source.title.length())"}}});
    c.search("derived fields at search time: fields API", Q, json!({"size": 12, "derived": df, "fields": ["d_price", "d_cat", "d_len"], "_source": false, "sort": [{"qty": {"order": "asc", "missing": "_last"}}]}), Opt::full().sev(h)).await;
    c.search("derived fields: query + agg", Q, json!({"size": 12, "derived": df, "query": {"term": {"d_cat": "animals!"}}, "aggs": {"a": {"avg": {"field": "d_price"}}}, "sort": [{"qty": "asc"}], "_source": false}), Opt::full().sev(h).ignore(&["._score"])).await;
    c.j(
        "derived fields in mapping (index.query.derived_field.enabled)",
        "PUT",
        "/diff_parity_derived",
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "index.query.derived_field.enabled": true}, "mappings": {"properties": {"a": {"type": "integer"}, "t": {"type": "keyword"}}, "derived": {"a_sq": {"type": "long", "script": {"source": "emit(doc['a'].value * doc['a'].value)"}}, "t_up": {"type": "keyword", "script": {"source": "emit(doc['t'].value.toUpperCase())"}}}}}),
        Opt::full().sev(h),
    )
    .await;
    c.nd(
        "derived: seed",
        "POST",
        "/diff_parity_derived/_bulk?refresh=true",
        ndjson(&[
            json!({"index": {"_id": "1"}}),
            json!({"a": 3, "t": "x"}),
            json!({"index": {"_id": "2"}}),
            json!({"a": 4, "t": "y"}),
        ]),
        Opt::full().ignore(&[".items"]),
    )
    .await;
    c.n(
        "derived: GET mapping",
        "GET",
        "/diff_parity_derived/_mapping",
        Opt::full().sev(h),
    )
    .await;
    c.search(
        "derived: query mapped derived field",
        "diff_parity_derived",
        json!({"query": {"term": {"a_sq": 16}}, "fields": ["a_sq", "t_up"], "_source": false}),
        Opt::full().sev(h),
    )
    .await;
    c.search("derived: sort + agg mapped derived field", "diff_parity_derived", json!({"size": 5, "fields": ["a_sq"], "_source": false, "sort": [{"a_sq": "desc"}], "aggs": {"m": {"max": {"field": "a_sq"}}}}), Opt::full().sev(h)).await;
    // painless-based ingest / update flows
    c.j("script in _update with params list/map", "POST", "/diff_parity_derived/_update/1?refresh=true", json!({"script": {"source": "ctx._source.list = params.l; ctx._source.map = params.m; ctx._source.cnt = ctx._source.list.size()", "params": {"l": [1, 2, 3], "m": {"k": "v"}}}}), Opt::full().sev(h)).await;
    c.n(
        "GET doc after script update",
        "GET",
        "/diff_parity_derived/_doc/1",
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "script with loop fuel exceeded -> error",
        "POST",
        "/diff_parity_derived/_update/1",
        json!({"script": {"source": "int i = 0; while (true) { i++; }"}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "script max string length / deep recursion guard",
        "POST",
        "/diff_parity_derived/_update/1",
        json!({"script": {"source": "int f(int n) { return f(n + 1); } return f(0);"}}),
        Opt::err().sev(Sev::Medium),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 08 — Vector k-NN
// ---------------------------------------------------------------------------------------------

fn lcg_vectors(n: usize, dim: usize) -> Vec<Vec<f64>> {
    let mut state: u64 = 0x5DEE_CE66_D1CE_4E5B;
    (0..n)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    // 3-decimal values keep float32 round-trips identical on both engines.
                    f64::from(u32::try_from((state >> 33) % 2000).unwrap_or(0)) / 1000.0 - 1.0
                })
                .collect()
        })
        .collect()
}

async fn cat08_vector(c: &mut Ctx) {
    c.cat = "08-vector-knn";
    let h = Sev::High;
    let vecs = lcg_vectors(40, 4);
    for (space, idx) in [
        ("l2", "diff_parity_knn_l2"),
        ("cosinesimil", "diff_parity_knn_cos"),
        ("innerproduct", "diff_parity_knn_ip"),
    ] {
        c.j(
            &format!("create knn index space_type={space}"),
            "PUT",
            &format!("/{idx}"),
            json!({"settings": {"index.knn": true, "number_of_shards": 1, "number_of_replicas": 0}, "mappings": {"properties": {
                "vec": {"type": "knn_vector", "dimension": 4, "method": {"name": "hnsw", "space_type": space, "engine": "lucene", "parameters": {"ef_construction": 128, "m": 16}}},
                "category": {"type": "keyword"}, "n": {"type": "integer"}, "tag": {"type": "text"}}}}),
            Opt::full().sev(h),
        )
        .await;
        c.n(
            &format!("GET mapping knn {space}"),
            "GET",
            &format!("/{idx}/_mapping"),
            Opt::full().sev(h),
        )
        .await;
        let mut lines = Vec::new();
        for (i, v) in vecs.iter().enumerate() {
            lines.push(json!({"index": {"_id": i.to_string()}}));
            let cat = ["red", "green", "blue"][i % 3];
            let parity = if i % 2 == 0 { "even" } else { "odd" };
            lines.push(
                json!({"vec": v, "category": cat, "n": i, "tag": format!("item {i} {parity}")}),
            );
        }
        c.nd(
            &format!("bulk ingest 40 vectors {space}"),
            "POST",
            &format!("/{idx}/_bulk?refresh=true"),
            ndjson(&lines),
            Opt::full().ignore(&[".items"]).sev(h),
        )
        .await;
        c.n(
            &format!("count {space}"),
            "GET",
            &format!("/{idx}/_count"),
            Opt::full().sev(h),
        )
        .await;
        let qv = vec![0.12, -0.34, 0.56, -0.78];
        c.search(&format!("knn k=5 {space}"), idx, json!({"size": 5, "query": {"knn": {"vec": {"vector": qv, "k": 5}}}, "_source": ["n", "category"]}), Opt::full().sev(h)).await;
        c.search(&format!("knn k=10 size=3 {space}"), idx, json!({"size": 3, "query": {"knn": {"vec": {"vector": qv, "k": 10}}}, "_source": false}), Opt::full().sev(h)).await;
        c.search(&format!("knn pre-filter term {space}"), idx, json!({"size": 5, "query": {"knn": {"vec": {"vector": qv, "k": 5, "filter": {"term": {"category": "red"}}}}}, "_source": ["n", "category"]}), Opt::full().sev(h)).await;
        c.search(&format!("knn pre-filter bool range {space}"), idx, json!({"size": 5, "query": {"knn": {"vec": {"vector": qv, "k": 5, "filter": {"bool": {"must": [{"range": {"n": {"gte": 10, "lt": 30}}}], "must_not": [{"term": {"category": "blue"}}]}}}}}, "_source": ["n"]}), Opt::full().sev(h)).await;
        c.search(&format!("knn pre-filter matching nothing {space}"), idx, json!({"size": 5, "query": {"knn": {"vec": {"vector": qv, "k": 5, "filter": {"term": {"category": "purple"}}}}}}), Opt::full().sev(h)).await;
        c.search(&format!("knn min_score {space}"), idx, json!({"size": 40, "query": {"knn": {"vec": {"vector": qv, "min_score": 0.4}}}, "_source": false}), Opt::full().sev(Sev::Medium)).await;
        c.search(&format!("knn max_distance {space}"), idx, json!({"size": 40, "query": {"knn": {"vec": {"vector": qv, "max_distance": 1.5}}}, "_source": false}), Opt::full().sev(Sev::Medium)).await;
        c.search(&format!("knn inside bool with text filter {space}"), idx, json!({"size": 5, "query": {"bool": {"must": [{"knn": {"vec": {"vector": qv, "k": 20}}}], "filter": [{"match": {"tag": "even"}}]}}, "_source": ["n"]}), Opt::full().sev(h)).await;
        c.search(&format!("knn + bm25 bool should {space}"), idx, json!({"size": 8, "query": {"bool": {"should": [{"knn": {"vec": {"vector": qv, "k": 8}}}, {"match": {"tag": "odd"}}]}}, "_source": ["n"]}), Opt::full().sev(Sev::Medium)).await;
        c.search(&format!("knn exact via script_score knn_score {space}"), idx, json!({"size": 5, "query": {"script_score": {"query": {"match_all": {}}, "script": {"source": "knn_score", "lang": "knn", "params": {"field": "vec", "query_value": qv, "space_type": space}}}}, "_source": ["n"]}), Opt::full().sev(Sev::Medium)).await;
        if space == "l2" {
            c.search("knn with aggs over hits", idx, json!({"size": 0, "query": {"knn": {"vec": {"vector": qv, "k": 12}}}, "aggs": {"c": {"terms": {"field": "category", "order": {"_key": "asc"}}}}}), Opt::full().sev(h)).await;
            c.search("knn k > doc count", idx, json!({"size": 100, "query": {"knn": {"vec": {"vector": qv, "k": 100}}}, "_source": false}), Opt::full().sev(h)).await;
            c.search(
                "knn wrong dimension -> 400",
                idx,
                json!({"query": {"knn": {"vec": {"vector": [1.0, 2.0], "k": 3}}}}),
                Opt::err().sev(h),
            )
            .await;
            c.search(
                "knn missing k -> 400",
                idx,
                json!({"query": {"knn": {"vec": {"vector": qv}}}}),
                Opt::err().sev(h),
            )
            .await;
            c.search(
                "knn on non-vector field -> 400",
                idx,
                json!({"query": {"knn": {"n": {"vector": qv, "k": 3}}}}),
                Opt::err().sev(h),
            )
            .await;
            c.j(
                "index doc with wrong dimension -> 400",
                "PUT",
                &format!("/{idx}/_doc/bad"),
                json!({"vec": [1.0, 2.0, 3.0], "n": 999}),
                Opt::err().sev(h),
            )
            .await;
            c.j(
                "index doc with non-numeric vector -> 400",
                "PUT",
                &format!("/{idx}/_doc/bad2"),
                json!({"vec": ["a", "b", "c", "d"], "n": 998}),
                Opt::err().sev(h),
            )
            .await;
            c.j(
                "update vector then re-query",
                "POST",
                &format!("/{idx}/_update/0?refresh=true"),
                json!({"doc": {"vec": [0.12, -0.34, 0.56, -0.78]}}),
                Opt::full().sev(h),
            )
            .await;
            c.search("knn top-1 after vector update", idx, json!({"size": 1, "query": {"knn": {"vec": {"vector": qv, "k": 1}}}, "_source": ["n"]}), Opt::full().sev(h)).await;
            c.n(
                "delete vector doc",
                "DELETE",
                &format!("/{idx}/_doc/0?refresh=true"),
                Opt::full().sev(h),
            )
            .await;
            c.search("knn after delete excludes doc", idx, json!({"size": 3, "query": {"knn": {"vec": {"vector": qv, "k": 3}}}, "_source": ["n"]}), Opt::full().sev(h)).await;
        }
    }
    c.j(
        "create knn index with faiss/hnsw + innerproduct fields (second engine)",
        "PUT",
        "/diff_parity_knn_faiss",
        json!({"settings": {"index.knn": true, "number_of_shards": 1, "number_of_replicas": 0}, "mappings": {"properties": {"vec": {"type": "knn_vector", "dimension": 4, "method": {"name": "hnsw", "space_type": "l2", "engine": "faiss"}}, "n": {"type": "integer"}}}}),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    let mut lines = Vec::new();
    for (i, v) in vecs.iter().take(15).enumerate() {
        lines.push(json!({"index": {"_id": i.to_string()}}));
        lines.push(json!({"vec": v, "n": i}));
    }
    c.nd(
        "faiss bulk ingest",
        "POST",
        "/diff_parity_knn_faiss/_bulk?refresh=true",
        ndjson(&lines),
        Opt::full().ignore(&[".items"]).sev(Sev::Medium),
    )
    .await;
    c.search("faiss knn query", "diff_parity_knn_faiss", json!({"size": 4, "query": {"knn": {"vec": {"vector": [0.1, 0.2, 0.3, 0.4], "k": 4}}}, "_source": ["n"]}), Opt::full().sev(Sev::Medium)).await;
    c.j(
        "knn on index without index.knn -> 400",
        "PUT",
        "/diff_parity_knn_off",
        json!({"mappings": {"properties": {"vec": {"type": "knn_vector", "dimension": 2}}}}),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.n(
        "_plugins/_knn/stats",
        "GET",
        "/_plugins/_knn/stats?stat=indices_in_cache",
        Opt::status().sev(Sev::Low),
    )
    .await;
    c.n(
        "_plugins/_knn/warmup",
        "GET",
        "/_plugins/_knn/warmup/diff_parity_knn_l2",
        Opt::pick(&["/_shards/failed"]).sev(Sev::Low),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 09 — SQL & PPL
// ---------------------------------------------------------------------------------------------

async fn cat09_sql_ppl(c: &mut Ctx) {
    c.cat = "09-sql-ppl";
    let h = Sev::High;
    let sql = |q: &str| json!({"query": q});
    let sqls: Vec<(&str, String)> = vec![
        (
            "SELECT *",
            format!("SELECT title, price, qty FROM {Q} ORDER BY qty LIMIT 20"),
        ),
        (
            "SELECT WHERE comparison",
            format!(
                "SELECT title, price FROM {Q} WHERE price > 10 AND price < 1000 ORDER BY price"
            ),
        ),
        (
            "SELECT WHERE string equality",
            format!("SELECT qty FROM {Q} WHERE category = 'animals' ORDER BY qty"),
        ),
        (
            "SELECT WHERE IN",
            format!("SELECT qty FROM {Q} WHERE category IN ('animals', 'places') ORDER BY qty"),
        ),
        (
            "SELECT WHERE BETWEEN",
            format!("SELECT qty FROM {Q} WHERE price BETWEEN 10 AND 100 ORDER BY qty"),
        ),
        (
            "SELECT WHERE LIKE",
            format!("SELECT qty FROM {Q} WHERE category LIKE 'ani%' ORDER BY qty"),
        ),
        (
            "SELECT WHERE IS NULL",
            format!("SELECT qty FROM {Q} WHERE price IS NULL"),
        ),
        (
            "SELECT WHERE IS NOT NULL count",
            format!("SELECT COUNT(*) FROM {Q} WHERE price IS NOT NULL"),
        ),
        (
            "SELECT WHERE match()",
            format!("SELECT qty FROM {Q} WHERE match(body, 'quick fox') ORDER BY qty"),
        ),
        (
            "SELECT ORDER BY desc LIMIT",
            format!(
                "SELECT qty, price FROM {Q} WHERE price IS NOT NULL ORDER BY price DESC LIMIT 3"
            ),
        ),
        (
            "SELECT LIMIT OFFSET",
            format!("SELECT qty FROM {Q} ORDER BY qty LIMIT 3 OFFSET 2"),
        ),
        (
            "SELECT DISTINCT",
            format!("SELECT DISTINCT category FROM {Q} ORDER BY category"),
        ),
        (
            "SELECT alias AS",
            format!("SELECT price AS p, qty AS q FROM {Q} WHERE qty = 5"),
        ),
        (
            "SELECT expression",
            format!("SELECT price * 2 AS dbl, qty + 1 AS q1 FROM {Q} WHERE qty = 5"),
        ),
        (
            "SELECT CASE WHEN",
            format!(
                "SELECT qty, CASE WHEN price > 100 THEN 'high' ELSE 'low' END AS band FROM {Q} WHERE price IS NOT NULL ORDER BY qty"
            ),
        ),
        (
            "SELECT string functions",
            format!(
                "SELECT UPPER(category) AS u, LENGTH(category) AS l, SUBSTRING(category, 1, 3) AS s FROM {Q} WHERE qty = 5"
            ),
        ),
        (
            "SELECT math functions",
            format!(
                "SELECT ABS(price) AS a, ROUND(price) AS r, CEIL(price) AS c, FLOOR(price) AS f FROM {Q} WHERE qty = 5"
            ),
        ),
        (
            "SELECT date functions",
            format!(
                "SELECT YEAR(created) AS y, MONTH(created) AS m, DAY(created) AS d FROM {Q} WHERE qty = 5"
            ),
        ),
        (
            "SELECT date comparison",
            format!("SELECT qty FROM {Q} WHERE created > '2024-06-01 00:00:00' ORDER BY qty"),
        ),
        (
            "SELECT boolean column",
            format!("SELECT qty, in_stock FROM {Q} WHERE in_stock = true ORDER BY qty LIMIT 3"),
        ),
        (
            "SELECT ip column",
            format!("SELECT qty, ip FROM {Q} WHERE qty = 5"),
        ),
        (
            "SELECT geo_point column",
            format!("SELECT qty, loc FROM {Q} WHERE qty = 5"),
        ),
        (
            "SELECT nested-less object field",
            format!("SELECT meta.a, meta.b FROM {Q} WHERE qty = 5"),
        ),
        (
            "GROUP BY COUNT",
            format!("SELECT category, COUNT(*) AS c FROM {Q} GROUP BY category ORDER BY category"),
        ),
        (
            "GROUP BY multiple aggs",
            format!(
                "SELECT category, COUNT(*) AS c, AVG(price) AS a, MIN(qty) AS mn, MAX(qty) AS mx, SUM(qty) AS s FROM {Q} GROUP BY category ORDER BY category"
            ),
        ),
        (
            "GROUP BY HAVING",
            format!(
                "SELECT category, COUNT(*) AS c FROM {Q} GROUP BY category HAVING COUNT(*) > 1 ORDER BY category"
            ),
        ),
        (
            "GROUP BY two columns",
            format!(
                "SELECT category, in_stock, COUNT(*) AS c FROM {Q} GROUP BY category, in_stock ORDER BY category, in_stock"
            ),
        ),
        (
            "aggregate without GROUP BY",
            format!("SELECT COUNT(*) AS c, AVG(price) AS a, MAX(price) AS m FROM {Q}"),
        ),
        (
            "COUNT(DISTINCT)",
            format!("SELECT COUNT(DISTINCT category) AS c FROM {Q}"),
        ),
        (
            "GROUP BY date_histogram-like",
            format!("SELECT YEAR(created) AS y, COUNT(*) AS c FROM {Q} GROUP BY YEAR(created)"),
        ),
        (
            "subquery-free ORDER BY alias",
            format!("SELECT category, SUM(qty) AS s FROM {Q} GROUP BY category ORDER BY s DESC"),
        ),
        (
            "SELECT with unknown column -> error",
            format!("SELECT nonexistent_col FROM {Q}"),
        ),
        (
            "SELECT unknown index -> error",
            "SELECT * FROM diff_parity_ghost_index".to_owned(),
        ),
        ("syntax error -> 400", "SELEKT * FROM x".to_owned()),
        (
            "SELECT empty result",
            format!("SELECT qty FROM {Q} WHERE qty > 100000"),
        ),
        ("SELECT 1+1 without FROM", "SELECT 1 + 1 AS two".to_owned()),
        (
            "JOIN unsupported/legacy parity",
            format!("SELECT a.qty FROM {Q} a JOIN {Q} b ON a.qty = b.qty LIMIT 2"),
        ),
        (
            "SHOW TABLES LIKE",
            "SHOW TABLES LIKE diff_parity_q".to_owned(),
        ),
        ("DESCRIBE TABLES LIKE", format!("DESCRIBE TABLES LIKE {Q}")),
    ];
    for (name, q) in sqls {
        let opt =
            if name.contains("error") || name.contains("-> 400") || name.contains("unsupported") {
                Opt::err().sev(h)
            } else {
                Opt::full().sev(h)
            };
        c.j(
            &format!("SQL: {name}"),
            "POST",
            "/_plugins/_sql",
            sql(&q),
            opt,
        )
        .await;
    }
    for fmt in ["jdbc", "csv", "raw"] {
        c.j(
            &format!("SQL format={fmt}"),
            "POST",
            &format!("/_plugins/_sql?format={fmt}"),
            sql(&format!(
                "SELECT category, qty FROM {Q} WHERE qty <= 5 ORDER BY qty"
            )),
            Opt::full().sev(Sev::Medium),
        )
        .await;
    }
    c.j(
        "SQL fetch_size cursor first page",
        "POST",
        "/_plugins/_sql",
        json!({"query": format!("SELECT qty FROM {Q} ORDER BY qty"), "fetch_size": 5}),
        Opt::full().ignore(&[".cursor"]).sev(Sev::Medium),
    )
    .await;
    c.j("SQL with filter DSL", "POST", "/_plugins/_sql", json!({"query": format!("SELECT qty FROM {Q} ORDER BY qty"), "filter": {"term": {"category": "animals"}}}), Opt::full().sev(Sev::Medium)).await;
    c.j("SQL parameters (prepared)", "POST", "/_plugins/_sql", json!({"query": format!("SELECT qty FROM {Q} WHERE qty > ? ORDER BY qty LIMIT 3"), "parameters": [{"type": "integer", "value": 20}]}), Opt::full().sev(Sev::Low)).await;
    c.j(
        "SQL _explain",
        "POST",
        "/_plugins/_sql/_explain",
        sql(&format!("SELECT qty FROM {Q} WHERE qty > 5")),
        Opt::status().sev(Sev::Medium),
    )
    .await;
    c.j(
        "legacy /_opendistro/_sql",
        "POST",
        "/_opendistro/_sql",
        sql(&format!("SELECT COUNT(*) FROM {Q}")),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.j(
        "SQL missing query -> 400",
        "POST",
        "/_plugins/_sql",
        json!({}),
        Opt::err().sev(h),
    )
    .await;
    c.chk(
        "SQL non-JSON body -> 400",
        Req {
            method: "POST",
            path: "/_plugins/_sql".to_owned(),
            body: Body::Raw("just a string".to_owned()),
        },
        Opt::err().sev(Sev::Medium),
    )
    .await;

    let ppls: Vec<(&str, String)> = vec![
        (
            "source only + head",
            format!("source={Q} | sort qty | head 3 | fields qty, category"),
        ),
        (
            "where numeric",
            format!(
                "source={Q} | where price > 10 and price < 1000 | sort qty | fields qty, price"
            ),
        ),
        (
            "where string",
            format!("source={Q} | where category = 'animals' | sort qty | fields qty"),
        ),
        (
            "where like",
            format!("source={Q} | where like(category, 'ani%') | sort qty | fields qty"),
        ),
        (
            "where isnull",
            format!("source={Q} | where isnull(price) | fields qty"),
        ),
        (
            "stats count by",
            format!("source={Q} | stats count() as c by category | sort category"),
        ),
        (
            "stats multiple aggs",
            format!(
                "source={Q} | stats count() as c, avg(price) as a, min(qty) as mn, max(qty) as mx, sum(qty) as s by category | sort category"
            ),
        ),
        (
            "stats without by",
            format!("source={Q} | stats count() as c, avg(price) as a"),
        ),
        ("stats dc", format!("source={Q} | stats dc(category) as d")),
        (
            "stats by two fields",
            format!(
                "source={Q} | stats count() as c by category, in_stock | sort category, in_stock"
            ),
        ),
        (
            "eval",
            format!(
                "source={Q} | where qty = 5 | eval dbl = price * 2, label = concat(category, '-x') | fields qty, dbl, label"
            ),
        ),
        (
            "eval with if",
            format!(
                "source={Q} | where isnotnull(price) | eval band = if(price > 100, 'high', 'low') | sort qty | fields qty, band"
            ),
        ),
        (
            "sort desc",
            format!(
                "source={Q} | where isnotnull(price) | sort - price | head 3 | fields qty, price"
            ),
        ),
        (
            "head from",
            format!("source={Q} | sort qty | head 3 from 2 | fields qty"),
        ),
        (
            "dedup",
            format!("source={Q} | sort qty | dedup category | fields category, qty"),
        ),
        (
            "rename",
            format!("source={Q} | where qty = 5 | rename qty as quantity | fields quantity"),
        ),
        ("top", format!("source={Q} | top 2 category")),
        ("rare", format!("source={Q} | rare category")),
        (
            "fields minus",
            format!(
                "source={Q} | where qty = 5 | fields - body, comments, loc, meta, all_text, created, ip, title"
            ),
        ),
        (
            "table alias search",
            format!("search source={Q} | where qty = 5 | fields qty"),
        ),
        (
            "parse regex",
            format!(
                "source={Q} | where qty = 5 | parse title '(?<first>\\\\w+) (?<second>\\\\w+)' | fields first, second"
            ),
        ),
        (
            "stats by span",
            format!("source={Q} | stats count() as c by span(qty, 50) as bucket | sort bucket"),
        ),
        (
            "date functions",
            format!(
                "source={Q} | where qty = 5 | eval y = year(created), m = month(created) | fields y, m"
            ),
        ),
        (
            "trendline-free fillnull",
            format!(
                "source={Q} | fillnull with 0 in price | sort qty | fields qty, price | head 12"
            ),
        ),
        (
            "where unknown field -> error",
            format!("source={Q} | where nonexistent > 1"),
        ),
        (
            "unknown index -> error",
            "source=diff_parity_ghost_index | head 1".to_owned(),
        ),
        ("syntax error -> error", "source= | | |".to_owned()),
        ("describe", format!("describe {Q}")),
    ];
    for (name, q) in ppls {
        let opt = if name.contains("error") {
            Opt::err().sev(h)
        } else {
            Opt::full().sev(h)
        };
        c.j(
            &format!("PPL: {name}"),
            "POST",
            "/_plugins/_ppl",
            json!({"query": q}),
            opt,
        )
        .await;
    }
    c.j(
        "PPL format=csv",
        "POST",
        "/_plugins/_ppl?format=csv",
        json!({"query": format!("source={Q} | sort qty | head 3 | fields qty, category")}),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.j(
        "PPL format=jdbc explicit",
        "POST",
        "/_plugins/_ppl?format=jdbc",
        json!({"query": format!("source={Q} | sort qty | head 3 | fields qty")}),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.j(
        "PPL _explain",
        "POST",
        "/_plugins/_ppl/_explain",
        json!({"query": format!("source={Q} | where qty > 5 | fields qty")}),
        Opt::status().sev(Sev::Medium),
    )
    .await;
    c.j(
        "legacy /_opendistro/_ppl",
        "POST",
        "/_opendistro/_ppl",
        json!({"query": format!("source={Q} | stats count()")}),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.j(
        "PPL missing query -> 400",
        "POST",
        "/_plugins/_ppl",
        json!({}),
        Opt::err().sev(h),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// 10 — Error envelope parity
// ---------------------------------------------------------------------------------------------

async fn cat10_errors(c: &mut Ctx) {
    c.cat = "10-errors";
    let h = Sev::High;
    let e = "diff_parity_err";
    c.j("setup: create error index", "PUT", &format!("/{e}"), json!({"settings": one_shard(), "mappings": {"dynamic": "strict", "properties": {"n": {"type": "integer"}, "k": {"type": "keyword"}, "t": {"type": "text"}, "d": {"type": "date"}, "o": {"type": "object", "properties": {"x": {"type": "integer"}}}}}}), Opt::full()).await;
    c.j(
        "setup: seed doc",
        "PUT",
        &format!("/{e}/_doc/1?refresh=true"),
        json!({"n": 1, "k": "a", "t": "hello", "d": "2024-01-01"}),
        Opt::full(),
    )
    .await;

    // 400 family
    c.search(
        "400 unknown query type",
        e,
        json!({"query": {"nope": {}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 query with two top-level keys",
        e,
        json!({"query": {"match_all": {}, "match_none": {}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 match on non-object",
        e,
        json!({"query": {"match": "scalar"}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 bool unknown clause",
        e,
        json!({"query": {"bool": {"musst": []}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 range on number with text bound",
        e,
        json!({"query": {"range": {"n": {"gte": "abc"}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 term on date with garbage",
        e,
        json!({"query": {"term": {"d": "garbage"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 unknown top-level search key",
        e,
        json!({"qeury": {"match_all": {}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 sort on text field",
        e,
        json!({"sort": ["t"]}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 agg on text field",
        e,
        json!({"size": 0, "aggs": {"a": {"terms": {"field": "t"}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 bad size type",
        e,
        json!({"size": "abc"}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 from > max window",
        e,
        json!({"from": 10001}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 invalid regexp",
        e,
        json!({"query": {"regexp": {"k": "(unclosed"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 invalid wildcard on numeric",
        e,
        json!({"query": {"wildcard": {"n": "1*"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 prefix on numeric",
        e,
        json!({"query": {"prefix": {"n": "1"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 match_phrase on keyword-less numeric ok? parity",
        e,
        json!({"query": {"match_phrase": {"n": "1"}}}),
        Opt::full(),
    )
    .await;
    c.search(
        "400 negative boost",
        e,
        json!({"query": {"match": {"t": {"query": "x", "boost": -1}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 fuzziness invalid",
        e,
        json!({"query": {"match": {"t": {"query": "x", "fuzziness": "banana"}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 script_score without script",
        e,
        json!({"query": {"script_score": {"query": {"match_all": {}}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.search(
        "400 highlight on missing type",
        e,
        json!({"highlight": {"fields": {"t": {"type": "banana"}}}}),
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.j(
        "400 mapper_parsing: bad integer",
        "PUT",
        &format!("/{e}/_doc/2"),
        json!({"n": "abc"}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 mapper_parsing: bad date",
        "PUT",
        &format!("/{e}/_doc/3"),
        json!({"d": "not a date"}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 strict_dynamic_mapping_exception",
        "PUT",
        &format!("/{e}/_doc/4"),
        json!({"unknown": 1}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 object mapped as scalar",
        "PUT",
        &format!("/{e}/_doc/5"),
        json!({"o": 5}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 scalar mapped as object",
        "PUT",
        &format!("/{e}/_doc/6"),
        json!({"n": {"x": 1}}),
        Opt::err().sev(h),
    )
    .await;
    c.chk(
        "400 malformed JSON body (index)",
        Req {
            method: "PUT",
            path: format!("/{e}/_doc/7"),
            body: Body::Raw("{broken".to_owned()),
        },
        Opt::err().sev(h),
    )
    .await;
    c.chk(
        "400 truncated JSON body",
        Req {
            method: "PUT",
            path: format!("/{e}/_doc/8"),
            body: Body::Raw("{\"n\": 1,".to_owned()),
        },
        Opt::err().sev(h),
    )
    .await;
    c.chk(
        "400 empty body on index",
        Req {
            method: "PUT",
            path: format!("/{e}/_doc/9"),
            body: Body::None,
        },
        Opt::err().sev(h),
    )
    .await;
    c.chk(
        "400 body is JSON array",
        Req {
            method: "PUT",
            path: format!("/{e}/_doc/9"),
            body: Body::Json(json!([1, 2])),
        },
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 duplicate JSON keys parity",
        "PUT",
        &format!("/{e}/_doc/10"),
        json!({"n": 1}),
        Opt::full(),
    )
    .await;
    c.chk(
        "400 invalid content-type-less garbage search",
        Req {
            method: "POST",
            path: format!("/{e}/_search"),
            body: Body::Raw("not json at all".to_owned()),
        },
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 create index with invalid settings",
        "PUT",
        "/diff_parity_err_badsettings",
        json!({"settings": {"number_of_shards": -1}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 create index with unknown setting",
        "PUT",
        "/diff_parity_err_badsettings2",
        json!({"settings": {"index.no_such_setting": 1}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 create index with 0 shards",
        "PUT",
        "/diff_parity_err_badsettings3",
        json!({"settings": {"number_of_shards": 0}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 invalid refresh_interval",
        "PUT",
        &format!("/{e}/_settings"),
        json!({"index": {"refresh_interval": "banana"}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 mapping: invalid analyzer reference",
        "PUT",
        "/diff_parity_err_an",
        json!({"mappings": {"properties": {"t": {"type": "text", "analyzer": "does_not_exist"}}}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 mapping: text with doc_values",
        "PUT",
        "/diff_parity_err_dv",
        json!({"mappings": {"properties": {"t": {"type": "text", "doc_values": true}}}}),
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.j(
        "400 mapping: negative ignore_above",
        "PUT",
        "/diff_parity_err_ia",
        json!({"mappings": {"properties": {"k": {"type": "keyword", "ignore_above": -5}}}}),
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.j(
        "400 alias action malformed",
        "POST",
        "/_aliases",
        json!({"actions": [{"add": {"alias": "diff_parity_err_a"}}]}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 _mget without docs/ids",
        "POST",
        &format!("/{e}/_mget"),
        json!({"docs": "x"}),
        Opt::err().sev(h),
    )
    .await;
    c.nd(
        "400 _bulk with bad action",
        "POST",
        "/_bulk",
        "{\"nope\":{}}\n{}\n".to_owned(),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 invalid scroll keep-alive",
        "POST",
        &format!("/{e}/_search?scroll=banana"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 invalid size in URI",
        "GET",
        &format!("/{e}/_search?size=abc"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 unknown URI param",
        "GET",
        &format!("/{e}/_search?nonsense_param=1"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 unknown URI param on index API",
        "PUT",
        &format!("/{e}/_doc/11?nonsense_param=1"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 _doc POST id with invalid length (513 chars)",
        "PUT",
        &format!("/{e}/_doc/{}", "x".repeat(513)),
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.n(
        "400 unsupported endpoint",
        "GET",
        "/_this_endpoint_does_not_exist",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "400 unsupported endpoint under index",
        "GET",
        &format!("/{e}/_no_such_api"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "405 wrong method on _search",
        "DELETE",
        &format!("/{e}/_search"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "405 PUT on _count",
        "PUT",
        &format!("/{e}/_count"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "405 POST on root-less _cat",
        "DELETE",
        "/_cat/indices",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "405 DELETE _doc without id",
        "DELETE",
        &format!("/{e}/_doc"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "405/400 GET _doc without id",
        "GET",
        &format!("/{e}/_doc"),
        Opt::err().sev(h),
    )
    .await;

    // 404 family
    c.search(
        "404 search missing index",
        "diff_parity_err_ghost",
        json!({"query": {"match_all": {}}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 count missing index",
        "GET",
        "/diff_parity_err_ghost/_count",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 get doc missing index",
        "GET",
        "/diff_parity_err_ghost/_doc/1",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 get missing doc (found:false body)",
        "GET",
        &format!("/{e}/_doc/nope"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "404 get _source missing doc",
        "GET",
        &format!("/{e}/_source/nope"),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "404 update missing doc",
        "POST",
        &format!("/{e}/_update/nope"),
        json!({"doc": {"n": 1}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 delete missing doc (result not_found)",
        "DELETE",
        &format!("/{e}/_doc/nope"),
        Opt::full().sev(h),
    )
    .await;
    c.n(
        "404 delete missing index",
        "DELETE",
        "/diff_parity_err_ghost",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 mapping of missing index",
        "GET",
        "/diff_parity_err_ghost/_mapping",
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "404 put mapping on missing index",
        "PUT",
        "/diff_parity_err_ghost/_mapping",
        json!({"properties": {"x": {"type": "keyword"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 settings of missing index",
        "GET",
        "/diff_parity_err_ghost/_settings",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 refresh missing index",
        "POST",
        "/diff_parity_err_ghost/_refresh",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 alias missing",
        "GET",
        "/_alias/diff_parity_err_ghost_alias",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 delete alias missing",
        "DELETE",
        &format!("/{e}/_alias/diff_parity_err_ghost_alias"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 index template missing",
        "GET",
        "/_index_template/diff_parity_err_ghost_tpl",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 delete index template missing",
        "DELETE",
        "/_index_template/diff_parity_err_ghost_tpl",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 component template missing",
        "GET",
        "/_component_template/diff_parity_err_ghost_ct",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 data stream missing",
        "GET",
        "/_data_stream/diff_parity_err_ghost_ds",
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 stored script missing",
        "GET",
        "/_scripts/diff_parity_err_ghost_script",
        Opt::err().sev(h),
    )
    .await;
    c.j("404 scroll id missing", "POST", "/_search/scroll", json!({"scroll_id": "FGluY2x1ZGVfY29udGV4dF91dWlkDXF1ZXJ5QW5kRmV0Y2gBFkdFbzZ6aXRlVEtHZTRBSjhPaV9Wc2cAAAAAAAAAAA=="}), Opt::err().sev(h)).await;
    c.n(
        "404 _explain missing doc",
        "GET",
        &format!("/{e}/_explain/nope?q=k:a"),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "404 _termvectors missing index",
        "GET",
        "/diff_parity_err_ghost/_termvectors/1",
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.n(
        "404 forcemerge missing index",
        "POST",
        "/diff_parity_err_ghost/_forcemerge",
        Opt::err().sev(h),
    )
    .await;
    c.j("404 reindex missing source", "POST", "/_reindex", json!({"source": {"index": "diff_parity_err_ghost"}, "dest": {"index": "diff_parity_err_dst"}}), Opt::err().sev(h)).await;
    c.n(
        "404 task missing",
        "GET",
        "/_tasks/nonexistent:123",
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.n(
        "404 cat indices missing",
        "GET",
        "/_cat/indices/diff_parity_err_ghost?format=json",
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.n(
        "404 snapshot repo missing",
        "GET",
        "/_snapshot/diff_parity_err_repo",
        Opt::err().sev(Sev::Medium),
    )
    .await;
    c.n(
        "404 pipeline missing",
        "GET",
        "/_ingest/pipeline/diff_parity_err_pipe",
        Opt::err().sev(Sev::Medium),
    )
    .await;

    // 409 family
    c.j(
        "409 _create existing",
        "PUT",
        &format!("/{e}/_create/1"),
        json!({"n": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "409 op_type=create existing",
        "PUT",
        &format!("/{e}/_doc/1?op_type=create"),
        json!({"n": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "409 if_seq_no mismatch",
        "PUT",
        &format!("/{e}/_doc/1?if_seq_no=999&if_primary_term=1"),
        json!({"n": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.n(
        "409 delete if_seq_no mismatch",
        "DELETE",
        &format!("/{e}/_doc/1?if_seq_no=999&if_primary_term=1"),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "409 explicit version mismatch",
        "PUT",
        &format!("/{e}/_doc/1?version=42"),
        json!({"n": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "409 external version not greater",
        "PUT",
        &format!("/{e}/_doc/1?version=1&version_type=external"),
        json!({"n": 2}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 create existing index",
        "PUT",
        &format!("/{e}"),
        json!({}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "400 create index same as existing alias",
        "PUT",
        "/diff_parity_err_aliasdup",
        json!({}),
        Opt::full(),
    )
    .await;
    c.j(
        "add alias with same name as index",
        "POST",
        "/_aliases",
        json!({"actions": [{"add": {"index": "diff_parity_err_aliasdup", "alias": e}}]}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "409 data stream exists",
        "PUT",
        "/_data_stream/diff_parity_err_ds_missing_tpl",
        json!({}),
        Opt::err().sev(h),
    )
    .await;
    c.nd(
        "409 bulk create conflict item",
        "POST",
        &format!("/{e}/_bulk"),
        ndjson(&[
            json!({"create": {"_id": "1"}}),
            json!({"n": 5}),
            json!({"index": {"_id": "oc", "if_seq_no": 77, "if_primary_term": 1}}),
            json!({"n": 6}),
        ]),
        Opt::full().sev(h),
    )
    .await;
    c.j(
        "409 close then write -> index_closed_exception",
        "POST",
        &format!("/{e}/_close"),
        json!({}),
        Opt::full().ignore(&[".indices"]),
    )
    .await;
    c.j(
        "400 write to closed index",
        "PUT",
        &format!("/{e}/_doc/zz"),
        json!({"n": 1}),
        Opt::err().sev(h),
    )
    .await;
    c.search("400 search closed index", e, json!({}), Opt::err().sev(h))
        .await;
    c.n("reopen", "POST", &format!("/{e}/_open"), Opt::full())
        .await;
    c.j(
        "403/409 write to read-only index",
        "PUT",
        &format!("/{e}/_settings"),
        json!({"index.blocks.write": true}),
        Opt::full(),
    )
    .await;
    c.j(
        "write blocked by index.blocks.write",
        "PUT",
        &format!("/{e}/_doc/ro"),
        json!({"n": 1}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "unblock writes",
        "PUT",
        &format!("/{e}/_settings"),
        json!({"index.blocks.write": false}),
        Opt::full(),
    )
    .await;
    c.j(
        "read-only blocks metadata",
        "PUT",
        &format!("/{e}/_settings"),
        json!({"index.blocks.read_only": true}),
        Opt::full(),
    )
    .await;
    c.j(
        "blocked mapping update under read_only",
        "PUT",
        &format!("/{e}/_mapping"),
        json!({"properties": {"z": {"type": "keyword"}}}),
        Opt::err().sev(h),
    )
    .await;
    c.j(
        "lift read_only",
        "PUT",
        &format!("/{e}/_settings"),
        json!({"index.blocks.read_only": false}),
        Opt::full(),
    )
    .await;
    c.n(
        "error envelope shape: root_cause + type + status keys",
        "GET",
        "/diff_parity_err_ghost/_search",
        Opt::pick(&[
            "/status",
            "/error/type",
            "/error/index",
            "/error/resource.type",
            "/error/resource.id",
        ])
        .sev(h),
    )
    .await;
    c.n(
        "HEAD on missing index body-less 404",
        "HEAD",
        "/diff_parity_err_ghost",
        Opt::status().sev(h),
    )
    .await;
    c.n(
        "HEAD on _doc missing 404",
        "HEAD",
        &format!("/{e}/_doc/nope"),
        Opt::status().sev(h),
    )
    .await;
    c.n(
        "OPTIONS request parity",
        "OPTIONS",
        "/_search",
        Opt::status().sev(Sev::Low),
    )
    .await;
    c.n(
        "root info endpoint",
        "GET",
        "/",
        Opt::pick(&[
            "/version/number",
            "/version/distribution",
            "/version/lucene_version",
            "/tagline",
        ])
        .sev(Sev::Medium),
    )
    .await;
    c.n("HEAD root", "HEAD", "/", Opt::status().sev(Sev::Low))
        .await;
    c.n(
        "_cluster/health",
        "GET",
        "/_cluster/health",
        Opt::pick(&["/timed_out"]).sev(Sev::Low),
    )
    .await;
    c.n(
        "_cat/indices text header",
        "GET",
        &format!("/_cat/indices/{e}?h=index,docs.count"),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.n(
        "_cat/count",
        "GET",
        &format!("/_cat/count/{e}?format=json&h=count"),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.n(
        "_cat/aliases json",
        "GET",
        "/_cat/aliases/diff_parity_al_*?format=json",
        Opt::full().unordered().sev(Sev::Low),
    )
    .await;
    c.n(
        "_cat/shards json",
        "GET",
        &format!("/_cat/shards/{e}?format=json&h=index,shard,prirep,state,docs"),
        Opt::full().sev(Sev::Low),
    )
    .await;
    c.n(
        "_cat/templates json",
        "GET",
        "/_cat/templates/diff_parity_*?format=json&h=name,index_patterns",
        Opt::full().unordered().sev(Sev::Low),
    )
    .await;
    c.n(
        "_nodes/stats parity",
        "GET",
        "/_nodes/stats/indices?filter_path=nodes.*.indices.docs.count",
        Opt::status().sev(Sev::Low),
    )
    .await;
    c.n(
        "filter_path on search",
        "GET",
        &format!("/{e}/_search?filter_path=hits.total.value,hits.hits._id"),
        Opt::full().sev(Sev::Medium),
    )
    .await;
    c.n(
        "?pretty and ?human params accepted",
        "GET",
        &format!("/{e}/_count?pretty&human"),
        Opt::pick(&["/count"]).sev(Sev::Low),
    )
    .await;
    c.n(
        "?error_trace on error",
        "GET",
        "/diff_parity_err_ghost/_search?error_trace=true",
        Opt::err().sev(Sev::Low),
    )
    .await;
    c.n(
        "?format=yaml response",
        "GET",
        &format!("/{e}/_count?format=yaml"),
        Opt::status().sev(Sev::Low),
    )
    .await;
}

// ---------------------------------------------------------------------------------------------
// Report rendering
// ---------------------------------------------------------------------------------------------

fn fence(out: &mut String, lang: &str, text: &str) {
    // Use a fence longer than any backtick run inside the payload.
    let mut longest = 0usize;
    let mut run = 0usize;
    for ch in text.chars() {
        if ch == '`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let ticks = "`".repeat(longest.max(2) + 1);
    let _ = writeln!(out, "{ticks}{lang}\n{}\n{ticks}", text.trim_end());
}

fn render_report(
    results: &[CheckResult],
    degraded: &[String],
    os_url: &str,
    os_info: &str,
    elapsed: Duration,
) -> String {
    let mut out = String::new();
    let total = results.len();
    let failed: Vec<&CheckResult> = results.iter().filter(|r| r.sev.is_some()).collect();
    let _ = writeln!(
        out,
        "# OpenSearch 3.10.1 vs Quorix — Live Differential Parity Report\n"
    );
    let _ = writeln!(out, "- OpenSearch endpoint: `{os_url}` ({os_info})");
    let _ = writeln!(
        out,
        "- Generated (unix seconds): {}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    let _ = writeln!(out, "- Suite runtime: {:.1}s", elapsed.as_secs_f64());
    let _ = writeln!(
        out,
        "- Total checks: **{total}** — passed **{}**, mismatched **{}**\n",
        total - failed.len(),
        failed.len()
    );
    let _ = writeln!(
        out,
        "Comparison rules: HTTP status must match; for `>=400` responses `error.type` must match (reason text is ignored); successful bodies are deep-diffed key-by-key (floats within 1e-5 relative, int/float representation ignored, volatile fields such as `took`, uuids, scroll/PIT ids and error `reason` text masked). Extra keys that only Quorix emits are rated LOW.\n"
    );

    // severity summary
    let mut sev_counts: BTreeMap<Sev, usize> = BTreeMap::new();
    for r in &failed {
        if let Some(s) = r.sev {
            *sev_counts.entry(s).or_default() += 1;
        }
    }
    let _ = writeln!(
        out,
        "## Severity summary\n\n| Severity | Mismatches |\n|---|---|"
    );
    for s in [Sev::Critical, Sev::High, Sev::Medium, Sev::Low] {
        let _ = writeln!(
            out,
            "| {} | {} |",
            s.label(),
            sev_counts.get(&s).copied().unwrap_or(0)
        );
    }

    // per category
    let mut cats: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for r in results {
        let e = cats.entry(r.cat).or_default();
        e.0 += 1;
        if r.sev.is_some() {
            e.1 += 1;
        }
    }
    let _ = writeln!(
        out,
        "\n## Per-category results\n\n| Category | Checks | Passed | Failed |\n|---|---|---|---|"
    );
    for (cat, (n, f)) in &cats {
        let _ = writeln!(out, "| `{cat}` | {n} | {} | {f} |", n - f);
    }

    // suspect checks
    let suspects: Vec<&CheckResult> = results.iter().filter(|r| r.os_unexpected_error).collect();
    if !suspects.is_empty() {
        let _ = writeln!(
            out,
            "\n## Checks where OpenSearch itself rejected the request (verify intent)\n"
        );
        let _ = writeln!(
            out,
            "These are not parity failures per se (Quorix matched OpenSearch's rejection), but the request may be mis-authored for OpenSearch 3.10.1 and therefore not exercising the intended feature.\n"
        );
        for r in suspects {
            let first = r.os_view.lines().next().unwrap_or("");
            let reason = r
                .os_view
                .lines()
                .find(|l| l.contains("\"reason\""))
                .unwrap_or("")
                .trim()
                .chars()
                .take(220)
                .collect::<String>();
            let _ = writeln!(
                out,
                "- `{}` :: {} — OpenSearch `{first}` {reason}",
                r.cat, r.name
            );
        }
    }

    // mismatches sorted by severity, then category
    if !degraded.is_empty() {
        let _ = writeln!(out, "\n## Quorix-side create-index fallbacks\n");
        let _ = writeln!(
            out,
            "The original create request is recorded as a mismatch above; to keep later checks meaningful the suite re-created the index on Quorix only, with the unsupported parameter(s) stripped:\n"
        );
        for d in degraded {
            let _ = writeln!(out, "- {d}");
        }
    }

    let mut sorted = failed.clone();
    sorted.sort_by_key(|r| (r.sev, r.cat, r.name.clone()));
    let _ = writeln!(
        out,
        "\n## Mismatch index (prioritised)\n\n| # | Severity | Category | Check | First difference |\n|---|---|---|---|---|"
    );
    for (i, r) in sorted.iter().enumerate() {
        let d = r.diffs.first();
        let first = d.map_or_else(String::new, |d| {
            format!(
                "`{}` OS={} QX={}",
                d.path,
                d.os.replace('|', "\\|").replace('\n', " "),
                d.qx.replace('|', "\\|").replace('\n', " ")
            )
        });
        let first = if first.len() > 160 {
            format!(
                "{}…",
                &first[..first
                    .char_indices()
                    .nth(157)
                    .map_or(first.len(), |(i, _)| i)]
            )
        } else {
            first
        };
        let _ = writeln!(
            out,
            "| {} | {} | `{}` | {} | {first} |",
            i + 1,
            r.sev.map_or("", Sev::label),
            r.cat,
            r.name.replace('|', "\\|")
        );
    }

    let _ = writeln!(out, "\n## Mismatch details\n");
    for (i, r) in sorted.iter().enumerate() {
        let _ = writeln!(
            out,
            "### {}. [{}] `{}` — {}\n",
            i + 1,
            r.sev.map_or("", Sev::label),
            r.cat,
            r.name
        );
        let _ = writeln!(out, "**Request (OpenSearch)**\n");
        fence(&mut out, "http", &r.req_os);
        if let Some(q) = &r.req_qx {
            let _ = writeln!(out, "**Request (Quorix, side-specific ids)**\n");
            fence(&mut out, "http", q);
        }
        let _ = writeln!(out, "**Differences**\n");
        for d in r.diffs.iter().take(15) {
            let kind = match d.kind {
                DiffKind::Mismatch => "value mismatch",
                DiffKind::MissingInQuorix => "missing in Quorix",
                DiffKind::ExtraInQuorix => "extra in Quorix",
                DiffKind::Status => "HTTP status",
                DiffKind::ErrorType => "error.type",
                DiffKind::Transport => "transport",
            };
            let _ = writeln!(
                out,
                "- `{}` ({kind}): OpenSearch = `{}` | Quorix = `{}`",
                d.path,
                d.os.replace('`', "'"),
                d.qx.replace('`', "'")
            );
        }
        if r.diffs.len() > 15 {
            let _ = writeln!(out, "- … and {} more", r.diffs.len() - 15);
        }
        let _ = writeln!(out, "\n**OpenSearch 3.10.1 response**\n");
        fence(&mut out, "json", &r.os_view);
        let _ = writeln!(out, "**Quorix response**\n");
        fence(&mut out, "json", &r.qx_view);
    }

    let _ = writeln!(out, "## Passing checks\n");
    for cat in cats.keys() {
        let names: Vec<&str> = results
            .iter()
            .filter(|r| r.cat == *cat && r.sev.is_none())
            .map(|r| r.name.as_str())
            .collect();
        let _ = writeln!(
            out,
            "<details><summary><code>{cat}</code> — {} passed</summary>\n",
            names.len()
        );
        for n in names {
            let _ = writeln!(out, "- {n}");
        }
        let _ = writeln!(out, "\n</details>\n");
    }
    out
}

fn report_path() -> PathBuf {
    std::env::var_os(REPORT_ENV).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/diff-parity-report.md"),
        PathBuf::from,
    )
}

// ---------------------------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires live OpenSearch 3.10.1 at QUORIX_LIVE_OS_URL"]
async fn live_opensearch_3_10_1_vs_quorix_differential_parity() {
    let started = Instant::now();
    let os_url = std::env::var(OS_URL_ENV).unwrap_or_else(|_| DEFAULT_OS_URL.to_owned());
    let (node, _dir, qx_url) = start_quorix().await;
    let mut c = Ctx::new(&os_url, &qx_url);

    let root = send(
        &c.os,
        &Req {
            method: "GET",
            path: "/".to_owned(),
            body: Body::None,
        },
    )
    .await;
    assert_eq!(
        root.str_at("/version/number").as_deref(),
        Some("3.10.1"),
        "{os_url} must be a live OpenSearch 3.10.1 node (got: {})",
        root.raw
    );
    let os_info = format!(
        "{} {}, lucene {}",
        root.str_at("/version/distribution").unwrap_or_default(),
        root.str_at("/version/number").unwrap_or_default(),
        root.str_at("/version/lucene_version").unwrap_or_default()
    );

    cleanup_os(&c.os).await;
    println!("== live parity: OpenSearch {os_url} vs Quorix {qx_url} ==");

    setup_fixture(&mut c).await;
    cat01_lifecycle(&mut c).await;
    cat01b_aliases(&mut c).await;
    cat01c_templates(&mut c).await;
    cat01d_data_streams(&mut c).await;
    cat02_crud(&mut c).await;
    cat03_mapping(&mut c).await;
    cat03b_analyzers(&mut c).await;
    cat04_queries(&mut c).await;
    cat04b_scroll_pit(&mut c).await;
    cat05_aggs(&mut c).await;
    cat06_by_query(&mut c).await;
    cat07_painless(&mut c).await;
    cat08_vector(&mut c).await;
    cat09_sql_ppl(&mut c).await;
    cat10_errors(&mut c).await;

    // Always clean up the OpenSearch side (only `diff_parity_*` resources) before reporting.
    cleanup_os(&c.os).await;
    let leftovers = leftover_os_resources(&c.os).await;
    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;

    let report = render_report(
        &c.results,
        &c.degraded,
        &os_url,
        &os_info,
        started.elapsed(),
    );
    let path = report_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&path, &report).expect("write parity report");

    let failed = c.results.iter().filter(|r| r.sev.is_some()).count();
    let total = c.results.len();
    println!(
        "== parity summary: {total} checks, {} passed, {failed} mismatched; report: {} ==",
        total - failed,
        path.display()
    );
    assert_eq!(
        leftovers, 0,
        "diff_parity_* indices left behind on OpenSearch"
    );
    if std::env::var(REPORT_ONLY_ENV).is_ok_and(|v| v == "1") {
        return;
    }
    assert!(
        failed == 0,
        "{failed}/{total} live parity checks differ from OpenSearch 3.10.1 — see {}",
        path.display()
    );
}
