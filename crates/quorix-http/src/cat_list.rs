//! Unified `_cat/*` (24 operation groups) and paginated `_list/*` (3 operation groups)
//! tabular engine, column registry, unit formatters, multi-column sorting, opaque base64
//! `next_token` cursor pagination, and fail-closed [`SecurityContext`] filtering.
//!
//! Zero `unsafe`, zero JSON DOM allocations (`sonic_rs::Value` / `serde_json::Value`).
//! Structured formats (`json`, `yaml`, `cbor`, `smile`) stream directly via [`crate::json_out`]
//! and encode through [`crate::xcontent`].

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use hyper::HeaderMap;
use hyper::header::{ACCEPT, HeaderValue};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};

use crate::json_out::{write_json_str, write_key};
use crate::xcontent::base64::encode_base64;
use crate::xcontent::{XContentType, encode_from_json, parse_accept_header};

/// Default `max_results` page size for paginated `_list/*` endpoints.
pub const DEFAULT_LIST_MAX_RESULTS: usize = 1_000;

/// Maximum allowed `max_results` page size for paginated `_list/*` endpoints.
pub const MAX_LIST_MAX_RESULTS: usize = 10_000;

/// Maximum length of a base64-encoded `next_token` cursor.
pub const MAX_NEXT_TOKEN_LEN: usize = 4_096;

/// Canonical `text/plain; charset=UTF-8` header value for `_cat/*` / `_list/*`.
pub const TEXT_PLAIN_CONTENT_TYPE: &str = "text/plain; charset=UTF-8";

/// Output format for `_cat/*` and `_list/*` endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TabularFormat {
    /// Aligned ASCII whitespace-delimited table (`text/plain; charset=UTF-8`).
    #[default]
    Text,
    /// Structured `XContent` format (`json`, `yaml`, `cbor`, `smile`).
    XContent(XContentType),
}

impl TabularFormat {
    /// Returns the HTTP `Content-Type` header value for this format.
    #[must_use]
    pub const fn content_type_header(self) -> &'static str {
        match self {
            Self::Text => TEXT_PLAIN_CONTENT_TYPE,
            Self::XContent(ct) => ct.content_type_header(),
        }
    }

    /// Returns the static [`HeaderValue`] for this format.
    #[must_use]
    pub const fn header_value(self) -> HeaderValue {
        HeaderValue::from_static(self.content_type_header())
    }
}

/// Negotiates the response [`TabularFormat`] for `_cat/*` and `_list/*` endpoints:
/// 1. `?format=` query parameter (`text`/`txt`, `json`, `yaml`/`yml`, `cbor`, `smile`).
/// 2. `Accept` header (including `text/plain`, `application/json`, `application/yaml`,
///    `application/cbor`, `application/smile`).
/// 3. Default [`TabularFormat::Text`].
pub fn negotiate_tabular_format(
    format_param: Option<&str>,
    headers: &HeaderMap,
) -> QuorixResult<TabularFormat> {
    if let Some(raw) = format_param
        && !raw.trim_ascii().is_empty()
    {
        let fmt = raw.trim_ascii();
        if fmt.eq_ignore_ascii_case("text") || fmt.eq_ignore_ascii_case("txt") {
            return Ok(TabularFormat::Text);
        }
        if fmt.eq_ignore_ascii_case("json") {
            return Ok(TabularFormat::XContent(XContentType::Json));
        }
        if fmt.eq_ignore_ascii_case("yaml") || fmt.eq_ignore_ascii_case("yml") {
            return Ok(TabularFormat::XContent(XContentType::Yaml));
        }
        if fmt.eq_ignore_ascii_case("cbor") {
            return Ok(TabularFormat::XContent(XContentType::Cbor));
        }
        if fmt.eq_ignore_ascii_case("smile") {
            return Ok(TabularFormat::XContent(XContentType::Smile));
        }
        return Err(QuorixError::NotAcceptable {
            reason: format!("Unsupported format parameter [{raw}]"),
        });
    }

    let (has_accept, accept_xcontent) = parse_accept_header(headers);
    if has_accept {
        if let Some(ct) = accept_xcontent {
            return Ok(TabularFormat::XContent(ct));
        }
        for raw_val in headers.get_all(ACCEPT) {
            if let Ok(s) = raw_val.to_str()
                && s.split(',').any(|part| {
                    let media = part.split(';').next().unwrap_or("").trim_ascii();
                    media.eq_ignore_ascii_case("text/plain")
                })
            {
                return Ok(TabularFormat::Text);
            }
        }
    }

    Ok(TabularFormat::Text)
}

/// Column definition inside a `_cat/*` or `_list/*` endpoint schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnDef {
    /// Primary canonical column header (e.g. `docs.count`).
    pub name: &'static str,
    /// Short OpenSearch aliases accepted in `?h=` and `?s=` (e.g. `dc`, `docsCount`).
    pub aliases: &'static [&'static str],
    /// Human-readable description emitted by `?help`.
    pub description: &'static str,
    /// Whether this column is emitted by default when `?h=` is omitted.
    pub default_visible: bool,
    /// Right-aligned column (numbers and sizes); sorted by value rather than by text.
    pub numeric: bool,
    /// Name of the request flag that adds a sibling column named `<flag>.<name>`; empty for none.
    pub sibling: &'static str,
}

impl ColumnDef {
    /// Returns `true` if `token` matches the column name or any alias (case-insensitive).
    #[must_use]
    pub fn matches_token(&self, token: &str) -> bool {
        self.name == token || self.aliases.contains(&token)
    }
}

/// Direction for a single `?s=` sort specification entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDir {
    Asc,
    Desc,
}

/// Parsed `?s=` sort specification entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortSpec {
    pub column: String,
    pub dir: SortDir,
}

/// Parsed query options shared across `_cat/*` and `_list/*`.
#[derive(Debug, Clone)]
pub struct TabularOptions {
    pub verbose: bool,
    pub help: bool,
    pub headers: Option<Vec<String>>,
    pub sort: Vec<SortSpec>,
    pub bytes: Option<ByteUnit>,
    pub time: Option<TimeUnit>,
    pub format: TabularFormat,
    pub max_results: usize,
    pub next_token: Option<String>,
    /// `ts`: whether the `epoch` and `timestamp` columns are shown.
    pub ts: bool,
    /// `pri`: whether the `pri.` sibling of a size column is shown next to it.
    pub pri: bool,
    /// `limit`: the number of rows kept after sorting.
    pub limit: Option<usize>,
    /// `full_id`: whether node identifiers are written in full.
    pub full_id: bool,
}

impl Default for TabularOptions {
    fn default() -> Self {
        Self {
            verbose: false,
            help: false,
            headers: None,
            sort: Vec::new(),
            bytes: None,
            time: None,
            format: TabularFormat::Text,
            max_results: DEFAULT_LIST_MAX_RESULTS,
            next_token: None,
            ts: true,
            pri: false,
            limit: None,
            full_id: false,
        }
    }
}

impl TabularOptions {
    /// Parses query parameters and `Accept` header into [`TabularOptions`].
    pub fn parse(
        format_param: Option<&str>,
        extra: &BTreeMap<String, String>,
        headers: &HeaderMap,
    ) -> QuorixResult<Self> {
        let format = negotiate_tabular_format(format_param, headers)?;
        let verbose = parse_flag(extra, "v")?;
        let help = parse_flag(extra, "help")?;
        let ts = match extra.get("ts") {
            Some(_) => parse_flag(extra, "ts")?,
            None => true,
        };
        let pri = parse_flag(extra, "pri")?;
        let full_id = parse_flag(extra, "full_id")?;
        let headers_sel = extra.get("h").map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        });
        let sort = match extra.get("s") {
            Some(raw) if !raw.trim().is_empty() => parse_sort_specs(raw),
            _ => Vec::new(),
        };
        let bytes = extra.get("bytes").and_then(|raw| ByteUnit::parse(raw));
        let time = extra.get("time").and_then(|raw| TimeUnit::parse(raw));
        let limit = match extra.get("limit") {
            None => None,
            Some(raw) => {
                let n = raw
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("Failed to parse int parameter [limit] with value [{raw}]"),
                    })?;
                if n <= 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Invalid value for 'limit' [{n}]. Must be a positive integer"
                        ),
                    });
                }
                Some(usize::try_from(n).unwrap_or(usize::MAX))
            }
        };
        let max_results = match extra.get("max_results").or_else(|| extra.get("size")) {
            Some(raw) if !raw.trim().is_empty() => {
                let n = raw
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid max_results value [{raw}]"),
                    })?;
                if n == 0 || n > MAX_LIST_MAX_RESULTS {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "max_results must be between 1 and {MAX_LIST_MAX_RESULTS}, got [{n}]"
                        ),
                    });
                }
                n
            }
            _ => DEFAULT_LIST_MAX_RESULTS,
        };
        let next_token = extra
            .get("next_token")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        Ok(Self {
            verbose,
            help,
            headers: headers_sel,
            sort,
            bytes,
            time,
            format,
            max_results,
            next_token,
            ts,
            pri,
            limit,
            full_id,
        })
    }
}

fn parse_flag(extra: &BTreeMap<String, String>, key: &str) -> QuorixResult<bool> {
    match extra.get(key).map(String::as_str) {
        None => Ok(false),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{key}]"
            ),
        }),
    }
}

fn parse_sort_specs(raw: &str) -> Vec<SortSpec> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| {
            if let Some((col, dir)) = item.split_once(':') {
                let d = if dir.trim().eq_ignore_ascii_case("desc") {
                    SortDir::Desc
                } else {
                    SortDir::Asc
                };
                SortSpec {
                    column: col.trim().to_owned(),
                    dir: d,
                }
            } else {
                SortSpec {
                    column: item.to_owned(),
                    dir: SortDir::Asc,
                }
            }
        })
        .collect()
}

/// Supported `?bytes=` unit conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteUnit {
    Bytes,
    Kb,
    Mb,
    Gb,
    Tb,
    Pb,
}

impl ByteUnit {
    /// Parses a `?bytes=` parameter value (`b`, `k`/`kb`, `m`/`mb`, `g`/`gb`, `t`/`tb`, `p`/`pb`).
    /// Any other value selects no unit: sizes are written with their own suffix.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "b" => Some(Self::Bytes),
            "k" | "kb" => Some(Self::Kb),
            "m" | "mb" => Some(Self::Mb),
            "g" | "gb" => Some(Self::Gb),
            "t" | "tb" => Some(Self::Tb),
            "p" | "pb" => Some(Self::Pb),
            _ => None,
        }
    }

    /// Whole number of this unit in `bytes`, written without a suffix.
    #[must_use]
    pub fn format(self, bytes: u64) -> String {
        match self {
            Self::Bytes => bytes.to_string(),
            Self::Kb => (bytes >> 10).to_string(),
            Self::Mb => (bytes >> 20).to_string(),
            Self::Gb => (bytes >> 30).to_string(),
            Self::Tb => (bytes >> 40).to_string(),
            Self::Pb => (bytes >> 50).to_string(),
        }
    }
}

/// One digit after the point, cut off and not rounded, left out when it is zero.
fn one_decimal(value: f64, suffix: &str) -> String {
    let text = format!("{value:?}");
    if text.contains(['e', 'E']) {
        return format!("{value:.0}{suffix}");
    }
    let (whole, fraction) = text.split_once('.').unwrap_or((text.as_str(), "0"));
    match fraction.chars().next() {
        Some(digit) if digit != '0' => format!("{whole}.{digit}{suffix}"),
        _ => format!("{whole}{suffix}"),
    }
}

/// Formats `bytes` using an explicit unit or the largest unit that fits (`1.5kb`, `40kb`, `7b`).
#[must_use]
pub fn format_bytes(bytes: u64, unit: Option<ByteUnit>) -> String {
    if let Some(u) = unit {
        return u.format(bytes);
    }
    const UNITS: [(u32, &str); 5] = [(50, "pb"), (40, "tb"), (30, "gb"), (20, "mb"), (10, "kb")];
    for (shift, suffix) in UNITS {
        if bytes >= 1u64 << shift {
            return one_decimal(bytes as f64 / (1u64 << shift) as f64, suffix);
        }
    }
    format!("{bytes}b")
}

/// Supported `?time=` unit conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeUnit {
    Nanos,
    Micros,
    Millis,
    Seconds,
    Minutes,
    Hours,
    Days,
}

impl TimeUnit {
    /// Parses a `?time=` parameter value (`nanos`, `micros`, `ms`, `s`, `m`, `h`, `d`).
    /// Any other value selects no unit.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "nanos" => Some(Self::Nanos),
            "micros" => Some(Self::Micros),
            "ms" => Some(Self::Millis),
            "s" => Some(Self::Seconds),
            "m" => Some(Self::Minutes),
            "h" => Some(Self::Hours),
            "d" => Some(Self::Days),
            _ => None,
        }
    }

    /// Whole number of this unit in a duration of `nanos`, written without a suffix.
    #[must_use]
    pub fn format_nanos(self, nanos: u64) -> String {
        let divisor: u64 = match self {
            Self::Nanos => 1,
            Self::Micros => 1_000,
            Self::Millis => 1_000_000,
            Self::Seconds => 1_000_000_000,
            Self::Minutes => 60_000_000_000,
            Self::Hours => 3_600_000_000_000,
            Self::Days => 86_400_000_000_000,
        };
        (nanos / divisor).to_string()
    }

    /// Whole number of this unit in a duration of `ms` milliseconds, written without a suffix.
    #[must_use]
    pub fn format_ms(self, ms: u64) -> String {
        self.format_nanos(ms.saturating_mul(1_000_000))
    }
}

/// Formats a duration in nanoseconds the way OpenSearch prints a time value: the largest unit
/// that fits with one decimal (`1.5s`, `40ms`, `0s`), or the whole unit when one is given.
#[must_use]
pub fn format_time_nanos(nanos: u64, unit: Option<TimeUnit>) -> String {
    if let Some(u) = unit {
        return u.format_nanos(nanos);
    }
    if nanos == 0 {
        return "0s".to_owned();
    }
    const STEPS: [(u64, &str); 6] = [
        (86_400_000_000_000, "d"),
        (3_600_000_000_000, "h"),
        (60_000_000_000, "m"),
        (1_000_000_000, "s"),
        (1_000_000, "ms"),
        (1_000, "micros"),
    ];
    for (size, suffix) in STEPS {
        if nanos >= size {
            return one_decimal(nanos as f64 / size as f64, suffix);
        }
    }
    format!("{nanos}nanos")
}

/// Formats a duration in milliseconds, see [`format_time_nanos`].
#[must_use]
pub fn format_time_ms(ms: u64, unit: Option<TimeUnit>) -> String {
    format_time_nanos(ms.saturating_mul(1_000_000), unit)
}

/// Glob pattern matching supporting `*` wildcards (no backtracking blowup).
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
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

/// Returns `true` if `name` matches any comma-separated pattern in `filter` (or all when `None`).
#[must_use]
pub fn matches_any_pattern(name: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let raw = raw.trim();
    if raw.is_empty() || raw == "*" || raw == "_all" {
        return true;
    }
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .any(|p| glob_match(p, name))
}

// ---------------------------------------------------------------------------------------------
// Fail-closed SecurityContext filtering
// ---------------------------------------------------------------------------------------------

fn has_index_restriction(sec: &SecurityContext) -> bool {
    !sec.is_unrestricted()
        || sec.principal.attributes.contains_key("allowed_indices")
        || sec.principal.attributes.contains_key("denied_indices")
}

/// Fail-closed check determining whether `sec` may observe metadata rows for `index_name`.
///
/// Rules:
/// - If `principal.attributes["denied_indices"]` matches `index_name`, deny.
/// - If `principal.attributes["allowed_indices"]` is present, allow ONLY when `index_name`
///   matches one of its comma-separated glob patterns (empty list denies all).
/// - If `sec` has no DLS/FLS/masking/index attributes ([`SecurityContext::is_unrestricted`]), allow.
/// - Anonymous restricted principals with no explicit allowlist are denied (fail-closed).
#[must_use]
pub fn is_index_allowed(sec: &SecurityContext, index_name: &str) -> bool {
    if let Some(denied) = sec.principal.attributes.get("denied_indices")
        && denied
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .any(|p| glob_match(p, index_name))
    {
        return false;
    }
    if let Some(allowed) = sec.principal.attributes.get("allowed_indices") {
        return allowed
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .any(|p| glob_match(p, index_name));
    }
    if sec.is_unrestricted() {
        return true;
    }
    !sec.principal.username.is_empty()
}

/// Filters a row list in place, retaining only rows whose index column value is permitted
/// by `sec`. When `index_col` is `None`, the table is not index-scoped and all rows pass.
pub fn filter_rows_by_security(
    sec: &SecurityContext,
    columns: &[ColumnDef],
    rows: &mut Vec<Vec<String>>,
    index_col: Option<&str>,
) {
    if !has_index_restriction(sec) {
        return;
    }
    let Some(col_name) = index_col else {
        return;
    };
    let Some(col_idx) = columns.iter().position(|c| c.name == col_name) else {
        // Fail-closed if caller named a missing index column on a restricted context.
        rows.clear();
        return;
    };
    rows.retain(|row| {
        row.get(col_idx)
            .is_some_and(|name| is_index_allowed(sec, name))
    });
}

// ---------------------------------------------------------------------------------------------
// Base64 opaque cursor pagination for _list/*
// ---------------------------------------------------------------------------------------------

/// Encodes a deterministic UTF-8 cursor key into a standard RFC 4648 base64 `next_token`.
#[must_use]
pub fn encode_next_token(cursor_key: &str) -> String {
    encode_base64(cursor_key.as_bytes())
}

/// Decodes a base64 `next_token` cursor back into its UTF-8 cursor key.
pub fn decode_next_token(token: &str) -> QuorixResult<String> {
    if token.len() > MAX_NEXT_TOKEN_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: "next_token exceeds maximum allowed length".to_owned(),
        });
    }
    let bytes = decode_base64(token).map_err(|reason| QuorixError::IllegalArgument {
        reason: format!("invalid next_token: {reason}"),
    })?;
    String::from_utf8(bytes).map_err(|_| QuorixError::IllegalArgument {
        reason: "invalid next_token: payload is not valid UTF-8".to_owned(),
    })
}

fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
    let raw = input.as_bytes();
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    if !raw.len().is_multiple_of(4) {
        return Err("base64 length must be a multiple of 4");
    }
    let mut out = Vec::with_capacity((raw.len() / 4) * 3);
    for chunk in raw.as_chunks::<4>().0 {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = if chunk[2] == b'=' {
            None
        } else {
            Some(b64_val(chunk[2])?)
        };
        let d = if chunk[3] == b'=' {
            None
        } else {
            Some(b64_val(chunk[3])?)
        };
        out.push((a << 2) | (b >> 4));
        match (c, d) {
            (Some(cv), Some(dv)) => {
                out.push(((b & 0x0F) << 4) | (cv >> 2));
                out.push(((cv & 0x03) << 6) | dv);
            }
            (Some(cv), None) => {
                out.push(((b & 0x0F) << 4) | (cv >> 2));
            }
            (None, None) => {}
            (None, Some(_)) => return Err("invalid base64 padding"),
        }
    }
    Ok(out)
}

fn b64_val(byte: u8) -> Result<u8, &'static str> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err("invalid base64 character"),
    }
}

/// Applies deterministic cursor pagination over pre-sorted `(cursor_key, row)` items.
/// Returns `(page_rows, next_token)`.
pub fn paginate_cursor_rows<T>(
    mut items: Vec<(String, T)>,
    max_results: usize,
    next_token: Option<&str>,
) -> QuorixResult<(Vec<T>, Option<String>)> {
    items.sort_by(|a, b| a.0.cmp(&b.0));

    let start_idx = if let Some(tok) = next_token {
        let cursor = decode_next_token(tok)?;
        match items.binary_search_by(|(k, _)| k.as_str().cmp(cursor.as_str())) {
            Ok(pos) => pos + 1,
            Err(pos) => pos,
        }
    } else {
        0
    };

    let end_idx = start_idx.saturating_add(max_results).min(items.len());
    let has_more = end_idx < items.len();
    let mut page = Vec::with_capacity(end_idx.saturating_sub(start_idx));
    let mut last_key = String::new();
    for (k, v) in items
        .into_iter()
        .skip(start_idx)
        .take(end_idx.saturating_sub(start_idx))
    {
        last_key = k;
        page.push(v);
    }
    let next = if has_more {
        Some(encode_next_token(&last_key))
    } else {
        None
    };
    Ok((page, next))
}

// ---------------------------------------------------------------------------------------------
// Column selection, sorting, and rendering
// ---------------------------------------------------------------------------------------------

/// A column of the answer: its place in the registry and the name it is shown under (the alias
/// when the request asked for an alias).
struct Shown {
    idx: usize,
    display: String,
}

fn resolve_columns(
    columns: &[ColumnDef],
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> Vec<Shown> {
    let timed = |name: &str| opts.ts || !matches!(name, "epoch" | "timestamp");
    let mut shown: Vec<Shown> = Vec::new();
    match &opts.headers {
        Some(requested) => {
            // Wildcards expand to the configured names, plain tokens are kept as they are.
            let mut order: Vec<&str> = Vec::new();
            for token in requested {
                if token.contains('*') {
                    for column in columns {
                        let hit = glob_match(token, column.name)
                            || column.aliases.iter().any(|a| glob_match(token, a));
                        if hit && !order.contains(&column.name) {
                            order.push(column.name);
                        }
                    }
                } else if !order.contains(&token.as_str()) {
                    order.push(token.as_str());
                }
            }
            for possibility in order {
                let hit = columns
                    .iter()
                    .position(|c| c.name == possibility)
                    .map(|idx| (idx, possibility.to_owned()))
                    .or_else(|| {
                        columns
                            .iter()
                            .position(|c| c.aliases.contains(&possibility))
                            .map(|idx| (idx, possibility.to_owned()))
                    });
                let Some((idx, display)) = hit else {
                    continue;
                };
                if !timed(columns[idx].name) {
                    continue;
                }
                let sibling = columns[idx].sibling;
                let sibling_name = format!("{sibling}.{}", columns[idx].name);
                let sibling_display = format!("{sibling}.{display}");
                shown.push(Shown { idx, display });
                if !sibling.is_empty()
                    && opts.pri
                    && let Some(at) = columns.iter().position(|c| c.name == sibling_name)
                {
                    shown.push(Shown {
                        idx: at,
                        display: sibling_display,
                    });
                }
            }
        }
        None => {
            for (idx, column) in columns.iter().enumerate() {
                if column.default_visible && timed(column.name) {
                    shown.push(Shown {
                        idx,
                        display: column.name.to_owned(),
                    });
                }
            }
        }
    }
    if !sec.is_unrestricted() {
        shown.retain(|s| sec.is_field_allowed(columns[s.idx].name));
    }
    shown
}

/// Value of a size or duration cell as written by the tables (`1.5kb`, `40ms`, `12`), for
/// ordering rows by what the cell means.
fn parse_sort_number(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return None;
    }
    let number_end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(trimmed.len());
    let (number, unit) = trimmed.split_at(number_end);
    let value = number.parse::<f64>().ok().filter(|v| v.is_finite())?;
    let scale = match unit {
        "" | "b" | "nanos" | "%" => 1.0,
        "kb" => 1024.0,
        "mb" => 1024.0 * 1024.0,
        "gb" => 1024.0 * 1024.0 * 1024.0,
        "tb" => 1024.0f64.powi(4),
        "pb" => 1024.0f64.powi(5),
        "micros" => 1_000.0,
        "ms" => 1_000_000.0,
        "s" => 1_000_000_000.0,
        "m" => 60_000_000_000.0,
        "h" => 3_600_000_000_000.0,
        "d" => 86_400_000_000_000.0,
        _ => return None,
    };
    Some(value * scale)
}

/// Orders `rows` by the sort keys; a key that no column answers to is an error.
fn sort_rows(
    columns: &[ColumnDef],
    rows: &mut [Vec<String>],
    specs: &[SortSpec],
) -> QuorixResult<()> {
    let mut resolved: Vec<(usize, bool, SortDir)> = Vec::with_capacity(specs.len());
    for spec in specs {
        let idx = columns
            .iter()
            .position(|c| c.matches_token(&spec.column))
            .ok_or_else(|| QuorixError::UnsupportedOperation {
                reason: format!("Unable to sort by unknown sort key `{}`", spec.column),
            })?;
        resolved.push((idx, columns[idx].numeric, spec.dir));
    }
    if resolved.is_empty() {
        return Ok(());
    }
    rows.sort_by(|a, b| {
        for &(idx, numeric, dir) in &resolved {
            let av = a.get(idx).map_or("", String::as_str);
            let bv = b.get(idx).map_or("", String::as_str);
            let ord = if numeric {
                match (parse_sort_number(av), parse_sort_number(bv)) {
                    (Some(na), Some(nb)) => na.partial_cmp(&nb).unwrap_or(Ordering::Equal),
                    (Some(_), None) => Ordering::Greater,
                    (None, Some(_)) => Ordering::Less,
                    (None, None) => av.cmp(bv),
                }
            } else {
                av.cmp(bv)
            };
            let ord = match dir {
                SortDir::Asc => ord,
                SortDir::Desc => ord.reverse(),
            };
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    });
    Ok(())
}

/// One row of `columns` with the named cells set; every other cell stays empty. Names that
/// the table does not have are ignored.
#[must_use]
pub fn row_of(columns: &[ColumnDef], cells: Vec<(&str, String)>) -> Vec<String> {
    let mut row = vec![String::new(); columns.len()];
    for (name, value) in cells {
        if let Some(at) = columns.iter().position(|c| c.name == name) {
            row[at] = value;
        }
    }
    row
}

/// Rendered tabular payload ready to wrap in a Hyper HTTP response.
#[derive(Debug, Clone)]
pub struct RenderedTable {
    pub content_type: HeaderValue,
    pub body: Vec<u8>,
}

/// Renders a `?help` table: name, aliases and description of every column, padded.
pub fn render_help(columns: &[ColumnDef], _opts: &TabularOptions) -> QuorixResult<RenderedTable> {
    let width = |f: &dyn Fn(&ColumnDef) -> usize| columns.iter().map(f).max().unwrap_or(0);
    let w0 = width(&|c| c.name.chars().count());
    let w1 = width(&|c| c.aliases.join(",").chars().count());
    let w2 = width(&|c| c.description.chars().count());
    let mut out = String::new();
    for c in columns {
        let _ = writeln!(
            out,
            "{:<w0$} | {:<w1$} | {:<w2$}",
            c.name,
            c.aliases.join(","),
            c.description,
        );
    }
    Ok(RenderedTable {
        content_type: HeaderValue::from_static(TEXT_PLAIN_CONTENT_TYPE),
        body: out.into_bytes(),
    })
}

/// Renders a `_cat/*` or `_list/*` table applying `?help`, `&SecurityContext` filtering,
/// `?s=` multi-column sorting, `?limit=`, `?h=` column projection, and `text`/`json`/`yaml`/
/// `cbor`/`smile` encoding (zero DOM allocation).
pub fn render_table(
    columns: &[ColumnDef],
    mut rows: Vec<Vec<String>>,
    opts: &TabularOptions,
    sec: &SecurityContext,
    index_col: Option<&str>,
) -> QuorixResult<RenderedTable> {
    if opts.help {
        return render_help(columns, opts);
    }

    filter_rows_by_security(sec, columns, &mut rows, index_col);
    sort_rows(columns, &mut rows, &opts.sort)?;
    if let Some(limit) = opts.limit {
        rows.truncate(limit);
    }
    let selected = resolve_columns(columns, opts, sec);

    match opts.format {
        TabularFormat::Text => Ok(RenderedTable {
            content_type: opts.format.header_value(),
            body: render_text_bytes(columns, &selected, &rows, opts.verbose, None),
        }),
        TabularFormat::XContent(ct) => {
            let mut json = Vec::with_capacity(rows.len() * 128 + 16);
            write_rows_json_array(&mut json, columns, &selected, &rows);
            let encoded = encode_from_json(ct, &json)?;
            Ok(RenderedTable {
                content_type: ct.header_value(),
                body: encoded,
            })
        }
    }
}

/// Renders a paginated `_list/*` response with optional `next_token` cursor.
///
/// For structured formats (`json`, `yaml`, `cbor`, `smile`), emits:
/// `{"<envelope_key>":[...],"next_token":"..."}` (omitting `next_token` on the final page).
pub fn render_list_page(
    envelope_key: &str,
    columns: &[ColumnDef],
    mut rows: Vec<Vec<String>>,
    next_token: Option<&str>,
    opts: &TabularOptions,
    sec: &SecurityContext,
    index_col: Option<&str>,
) -> QuorixResult<RenderedTable> {
    if opts.help {
        return render_help(columns, opts);
    }

    filter_rows_by_security(sec, columns, &mut rows, index_col);
    sort_rows(columns, &mut rows, &opts.sort)?;
    let selected = resolve_columns(columns, opts, sec);

    match opts.format {
        TabularFormat::Text => Ok(RenderedTable {
            content_type: opts.format.header_value(),
            body: render_text_bytes(columns, &selected, &rows, opts.verbose, next_token),
        }),
        TabularFormat::XContent(ct) => {
            let mut json = Vec::with_capacity(rows.len() * 128 + 64);
            json.push(b'{');
            write_key(&mut json, envelope_key);
            write_rows_json_array(&mut json, columns, &selected, &rows);
            if let Some(tok) = next_token {
                json.push(b',');
                write_key(&mut json, "next_token");
                write_json_str(&mut json, tok);
            }
            json.push(b'}');
            let encoded = encode_from_json(ct, &json)?;
            Ok(RenderedTable {
                content_type: ct.header_value(),
                body: encoded,
            })
        }
    }
}

fn write_rows_json_array(
    out: &mut Vec<u8>,
    columns: &[ColumnDef],
    selected: &[Shown],
    rows: &[Vec<String>],
) {
    out.push(b'[');
    for (row_idx, row) in rows.iter().enumerate() {
        if row_idx > 0 {
            out.push(b',');
        }
        out.push(b'{');
        for (pos, shown) in selected.iter().enumerate() {
            if pos > 0 {
                out.push(b',');
            }
            write_key(out, &shown.display);
            let val = row.get(shown.idx).map_or("", String::as_str);
            write_json_str(out, val);
        }
        out.push(b'}');
    }
    out.push(b']');
    let _ = columns;
}

fn pad_cell(out: &mut String, value: &str, width: usize, right: bool, last: bool) {
    let length = value.chars().count();
    let left_over = width.saturating_sub(length);
    if right && left_over > 0 {
        out.extend(std::iter::repeat_n(' ', left_over));
        out.push_str(value);
    } else {
        out.push_str(value);
        if !last {
            out.extend(std::iter::repeat_n(' ', left_over));
        }
    }
}

fn render_text_bytes(
    columns: &[ColumnDef],
    selected: &[Shown],
    rows: &[Vec<String>],
    verbose: bool,
    next_token: Option<&str>,
) -> Vec<u8> {
    let mut widths: Vec<usize> = selected
        .iter()
        .map(|s| {
            if verbose {
                s.display.chars().count()
            } else {
                0
            }
        })
        .collect();
    for row in rows {
        for (pos, shown) in selected.iter().enumerate() {
            if let Some(val) = row.get(shown.idx) {
                widths[pos] = widths[pos].max(val.chars().count());
            }
        }
    }

    let last = selected.len().saturating_sub(1);
    let mut out = String::new();
    if verbose {
        for (pos, shown) in selected.iter().enumerate() {
            pad_cell(
                &mut out,
                &shown.display,
                widths[pos],
                columns[shown.idx].numeric,
                pos == last,
            );
            if pos != last {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    for row in rows {
        for (pos, shown) in selected.iter().enumerate() {
            let val = row.get(shown.idx).map_or("", String::as_str);
            pad_cell(
                &mut out,
                val,
                widths[pos],
                columns[shown.idx].numeric,
                pos == last,
            );
            if pos != last {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    if let Some(tok) = next_token {
        let _ = writeln!(out, "next_token {tok}");
    }
    out.into_bytes()
}

// ---------------------------------------------------------------------------------------------
// Column Registries for all 24 _cat/* and 3 _list/* operation groups
// ---------------------------------------------------------------------------------------------

pub(crate) const fn col(
    name: &'static str,
    aliases: &'static [&'static str],
    description: &'static str,
    default_visible: bool,
    numeric: bool,
) -> ColumnDef {
    ColumnDef {
        name,
        aliases,
        description,
        default_visible,
        numeric,
        sibling: "",
    }
}

pub(crate) const fn col_sib(
    name: &'static str,
    aliases: &'static [&'static str],
    description: &'static str,
    default_visible: bool,
    numeric: bool,
    sibling: &'static str,
) -> ColumnDef {
    ColumnDef {
        name,
        aliases,
        description,
        default_visible,
        numeric,
        sibling,
    }
}

/// First line of `GET /_cat`.
pub const CAT_HELP_TITLE: &str = "=^.^=";

/// Paths listed by `GET /_cat`, in the order of OpenSearch.
pub const CAT_HELP_PATHS: &[&str] = &[
    "/_cat/allocation",
    "/_cat/segment_replication",
    "/_cat/segment_replication/{index}",
    "/_cat/shards",
    "/_cat/shards/{index}",
    "/_cat/cluster_manager",
    "/_cat/nodes",
    "/_cat/tasks",
    "/_cat/indices",
    "/_cat/indices/{index}",
    "/_cat/segments",
    "/_cat/segments/{index}",
    "/_cat/count",
    "/_cat/count/{index}",
    "/_cat/recovery",
    "/_cat/recovery/{index}",
    "/_cat/health",
    "/_cat/pending_tasks",
    "/_cat/aliases",
    "/_cat/aliases/{alias}",
    "/_cat/thread_pool",
    "/_cat/thread_pool/{thread_pools}",
    "/_cat/plugins",
    "/_cat/fielddata",
    "/_cat/fielddata/{fields}",
    "/_cat/nodeattrs",
    "/_cat/repositories",
    "/_cat/snapshots/{repository}",
    "/_cat/templates",
    "/_cat/pit_segments",
    "/_cat/pit_segments/{pit_id}",
];

/// First line of `GET /_list`.
pub const LIST_HELP_TITLE: &str = ":\u{2011}|";

pub const LIST_HELP_PATHS: &[&str] = &[
    "/_list/indices",
    "/_list/indices/{index}",
    "/_list/shards",
    "/_list/shards/{index}",
];

pub use crate::cat_columns::*;

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{Principal, Tenant};

    #[test]
    fn bytes_and_time_unit_formatting() {
        // Without a unit the value carries its suffix, with one it is a plain whole number.
        assert_eq!(format_bytes(0, None), "0b");
        assert_eq!(format_bytes(2048, None), "2kb");
        assert_eq!(format_time_ms(5_000, None), "5s");
        assert_eq!(format_bytes(2048, Some(ByteUnit::Kb)), "2");
        assert_eq!(format_bytes(3 * 1024 * 1024, Some(ByteUnit::Mb)), "3");
        assert_eq!(
            format_bytes(2 * 1024 * 1024 * 1024, Some(ByteUnit::Gb)),
            "2"
        );
        assert_eq!(
            format_bytes(2u64 * 1024 * 1024 * 1024 * 1024, Some(ByteUnit::Tb)),
            "2"
        );
        assert_eq!(format_time_ms(5, Some(TimeUnit::Nanos)), "5000000");
        assert_eq!(format_time_ms(5, Some(TimeUnit::Micros)), "5000");
        assert_eq!(format_time_ms(500, Some(TimeUnit::Millis)), "500");
        assert_eq!(format_time_ms(5_000, Some(TimeUnit::Seconds)), "5");
        assert_eq!(format_time_ms(120_000, Some(TimeUnit::Minutes)), "2");
        assert_eq!(format_time_ms(7_200_000, Some(TimeUnit::Hours)), "2");
        assert_eq!(format_time_ms(172_800_000, Some(TimeUnit::Days)), "2");
    }

    #[test]
    fn security_context_filters_index_rows_fail_closed() {
        let mut rows = vec![
            vec!["logs-1".to_owned(), "10".to_owned()],
            vec!["secret-1".to_owned(), "99".to_owned()],
            vec!["metrics-1".to_owned(), "5".to_owned()],
        ];
        let cols = [
            col("index", &["i"], "index", true, false),
            col("docs.count", &["dc"], "docs", true, true),
        ];

        // Allowlist filters to logs-* only.
        let allow_sec = SecurityContext::new(
            Principal::new("alice").with_attribute("allowed_indices", "logs-*"),
            Tenant::Global,
            1,
        );
        let mut filtered = rows.clone();
        filter_rows_by_security(&allow_sec, &cols, &mut filtered, Some("index"));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0][0], "logs-1");

        // Anonymous non-unrestricted fails closed.
        let anon_restricted = SecurityContext::new(Principal::anonymous(), Tenant::Global, 1)
            .with_fls(quorix_common::FlsPolicy::Include(vec!["index".to_owned()]));
        filter_rows_by_security(&anon_restricted, &cols, &mut rows, Some("index"));
        assert!(rows.is_empty());
    }

    #[test]
    fn cursor_pagination_is_deterministic_with_no_duplicates() {
        let items: Vec<(String, usize)> = (0..100).map(|i| (format!("idx-{i:04}"), i)).collect();
        let mut seen = Vec::new();
        let mut token = None;
        loop {
            let (page, next) = paginate_cursor_rows(items.clone(), 23, token.as_deref()).unwrap();
            seen.extend(page);
            if next.is_none() {
                break;
            }
            token = next;
        }
        assert_eq!(seen.len(), 100);
        for (idx, val) in seen.iter().enumerate() {
            assert_eq!(*val, idx);
        }
    }

    #[test]
    fn multi_column_numeric_and_lexical_sort() {
        let cols = [
            col("index", &["i"], "index", true, false),
            col("docs.count", &["dc"], "docs", true, true),
        ];
        let mut rows = vec![
            vec!["b".to_owned(), "2".to_owned()],
            vec!["a".to_owned(), "10".to_owned()],
            vec!["c".to_owned(), "10".to_owned()],
        ];
        let specs = parse_sort_specs("docs.count:desc,index:asc");
        sort_rows(&cols, &mut rows, &specs).unwrap();
        assert_eq!(rows[0][0], "a");
        assert_eq!(rows[1][0], "c");
        assert_eq!(rows[2][0], "b");
    }

    #[test]
    fn base64_decode_rejects_corrupt_tokens() {
        assert!(decode_next_token("abc").is_err());
        assert!(decode_next_token("!!!=").is_err());
        let encoded = encode_next_token("logs-0042");
        assert_eq!(decode_next_token(&encoded).unwrap(), "logs-0042");
    }
}
