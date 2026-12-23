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
    /// Whether sorting compares this column numerically rather than lexically.
    pub numeric: bool,
}

impl ColumnDef {
    /// Returns `true` if `token` matches the column name or any alias (case-insensitive).
    #[must_use]
    pub fn matches_token(&self, token: &str) -> bool {
        self.name.eq_ignore_ascii_case(token)
            || self.aliases.iter().any(|a| a.eq_ignore_ascii_case(token))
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
        let bytes = match extra.get("bytes") {
            Some(raw) if !raw.trim().is_empty() => Some(ByteUnit::parse(raw)?),
            _ => None,
        };
        let time = match extra.get("time") {
            Some(raw) if !raw.trim().is_empty() => Some(TimeUnit::parse(raw)?),
            _ => None,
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
}

impl ByteUnit {
    /// Parses a `?bytes=` parameter value (`b`, `k`/`kb`, `m`/`mb`, `g`/`gb`, `t`/`tb`).
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "b" => Ok(Self::Bytes),
            "k" | "kb" => Ok(Self::Kb),
            "m" | "mb" => Ok(Self::Mb),
            "g" | "gb" => Ok(Self::Gb),
            "t" | "tb" => Ok(Self::Tb),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!("invalid bytes unit [{raw}]; expected one of b, kb, mb, gb, tb"),
            }),
        }
    }

    /// Formats `bytes` according to this unit.
    #[must_use]
    pub fn format(self, bytes: u64) -> String {
        match self {
            Self::Bytes => bytes.to_string(),
            Self::Kb => format!("{}kb", bytes / 1024),
            Self::Mb => format!("{}mb", bytes / (1024 * 1024)),
            Self::Gb => format!("{}gb", bytes / (1024 * 1024 * 1024)),
            Self::Tb => format!("{}tb", bytes / (1024u64 * 1024 * 1024 * 1024)),
        }
    }
}

/// Formats `bytes` using an explicit unit or automatic human-readable scaling.
#[must_use]
pub fn format_bytes(bytes: u64, unit: Option<ByteUnit>) -> String {
    if let Some(u) = unit {
        return u.format(bytes);
    }
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;
    let b = bytes as f64;
    if b >= TB {
        format!("{:.1}tb", b / TB)
    } else if b >= GB {
        format!("{:.1}gb", b / GB)
    } else if b >= MB {
        format!("{:.1}mb", b / MB)
    } else if b >= KB {
        format!("{:.1}kb", b / KB)
    } else {
        format!("{bytes}b")
    }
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
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "nanos" | "ns" => Ok(Self::Nanos),
            "micros" | "us" => Ok(Self::Micros),
            "ms" | "millis" => Ok(Self::Millis),
            "s" | "seconds" => Ok(Self::Seconds),
            "m" | "minutes" => Ok(Self::Minutes),
            "h" | "hours" => Ok(Self::Hours),
            "d" | "days" => Ok(Self::Days),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid time unit [{raw}]; expected one of nanos, micros, ms, s, m, h, d"
                ),
            }),
        }
    }

    /// Formats a duration given in milliseconds according to this unit.
    #[must_use]
    pub fn format_ms(self, ms: u64) -> String {
        match self {
            Self::Nanos => format!("{}nanos", ms.saturating_mul(1_000_000)),
            Self::Micros => format!("{}micros", ms.saturating_mul(1_000)),
            Self::Millis => format!("{ms}ms"),
            Self::Seconds => format!("{}s", ms / 1_000),
            Self::Minutes => format!("{}m", ms / 60_000),
            Self::Hours => format!("{}h", ms / 3_600_000),
            Self::Days => format!("{}d", ms / 86_400_000),
        }
    }
}

/// Formats a duration in milliseconds using an explicit unit or automatic scaling.
#[must_use]
pub fn format_time_ms(ms: u64, unit: Option<TimeUnit>) -> String {
    if let Some(u) = unit {
        return u.format_ms(ms);
    }
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{}s", ms / 1_000)
    } else if ms < 3_600_000 {
        format!("{}m", ms / 60_000)
    } else if ms < 86_400_000 {
        format!("{}h", ms / 3_600_000)
    } else {
        format!("{}d", ms / 86_400_000)
    }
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

fn resolve_columns(
    columns: &[ColumnDef],
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> Vec<usize> {
    let mut selected: Vec<usize> = match &opts.headers {
        Some(requested) if !requested.is_empty() => {
            let mut indices = Vec::new();
            for pat in requested {
                if pat.contains('*') {
                    for (idx, col) in columns.iter().enumerate() {
                        if (glob_match(pat, col.name)
                            || col.aliases.iter().any(|a| glob_match(pat, a)))
                            && !indices.contains(&idx)
                        {
                            indices.push(idx);
                        }
                    }
                } else if let Some(idx) = columns.iter().position(|c| c.matches_token(pat))
                    && !indices.contains(&idx)
                {
                    indices.push(idx);
                }
            }
            if indices.is_empty() {
                columns
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.default_visible)
                    .map(|(i, _)| i)
                    .collect()
            } else {
                indices
            }
        }
        _ => columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.default_visible)
            .map(|(i, _)| i)
            .collect(),
    };

    if !sec.is_unrestricted() {
        selected.retain(|&idx| sec.is_field_allowed(columns[idx].name));
    }
    selected
}

fn parse_sort_number(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return None;
    }
    // Strip trailing unit suffixes for numeric sorting on formatted byte/time/percent columns.
    let num_part = trimmed
        .trim_end_matches('%')
        .trim_end_matches("nanos")
        .trim_end_matches("micros")
        .trim_end_matches("ms")
        .trim_end_matches("tb")
        .trim_end_matches("gb")
        .trim_end_matches("mb")
        .trim_end_matches("kb")
        .trim_end_matches('b')
        .trim_end_matches('d')
        .trim_end_matches('h')
        .trim_end_matches('m')
        .trim_end_matches('s')
        .trim();
    num_part.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn sort_rows(columns: &[ColumnDef], rows: &mut [Vec<String>], specs: &[SortSpec]) {
    if specs.is_empty() {
        return;
    }
    let resolved: Vec<(usize, bool, SortDir)> = specs
        .iter()
        .filter_map(|spec| {
            columns
                .iter()
                .position(|c| c.matches_token(&spec.column))
                .map(|idx| (idx, columns[idx].numeric, spec.dir))
        })
        .collect();
    if resolved.is_empty() {
        return;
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
}

/// Rendered tabular payload ready to wrap in a Hyper HTTP response.
#[derive(Debug, Clone)]
pub struct RenderedTable {
    pub content_type: HeaderValue,
    pub body: Vec<u8>,
}

/// Renders a `?help` table listing column names, aliases, and descriptions.
pub fn render_help(columns: &[ColumnDef], opts: &TabularOptions) -> QuorixResult<RenderedTable> {
    let help_cols = [
        ColumnDef {
            name: "column",
            aliases: &["name"],
            description: "Column name",
            default_visible: true,
            numeric: false,
        },
        ColumnDef {
            name: "alias",
            aliases: &[],
            description: "Accepted column aliases",
            default_visible: true,
            numeric: false,
        },
        ColumnDef {
            name: "description",
            aliases: &["desc"],
            description: "Column description",
            default_visible: true,
            numeric: false,
        },
    ];
    let rows: Vec<Vec<String>> = columns
        .iter()
        .map(|c| {
            vec![
                c.name.to_owned(),
                c.aliases.join(","),
                c.description.to_owned(),
            ]
        })
        .collect();
    let mut help_opts = opts.clone();
    help_opts.help = false;
    help_opts.headers = None;
    help_opts.sort.clear();
    render_table(
        &help_cols,
        rows,
        &help_opts,
        &SecurityContext::unrestricted(),
        None,
    )
}

/// Renders a `_cat/*` or `_list/*` table applying `?help`, `&SecurityContext` filtering,
/// `?s=` multi-column sorting, `?h=` column projection, and `text`/`json`/`yaml`/`cbor`/`smile`
/// encoding (zero DOM allocation).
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
    sort_rows(columns, &mut rows, &opts.sort);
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
    sort_rows(columns, &mut rows, &opts.sort);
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
    selected: &[usize],
    rows: &[Vec<String>],
) {
    out.push(b'[');
    for (ri, row) in rows.iter().enumerate() {
        if ri > 0 {
            out.push(b',');
        }
        out.push(b'{');
        for (ci, &col_idx) in selected.iter().enumerate() {
            if ci > 0 {
                out.push(b',');
            }
            write_key(out, columns[col_idx].name);
            let val = row.get(col_idx).map_or("", String::as_str);
            write_json_str(out, val);
        }
        out.push(b'}');
    }
    out.push(b']');
}

fn render_text_bytes(
    columns: &[ColumnDef],
    selected: &[usize],
    rows: &[Vec<String>],
    verbose: bool,
    next_token: Option<&str>,
) -> Vec<u8> {
    let mut widths: Vec<usize> = selected
        .iter()
        .map(|&idx| if verbose { columns[idx].name.len() } else { 0 })
        .collect();
    for row in rows {
        for (pos, &idx) in selected.iter().enumerate() {
            if let Some(val) = row.get(idx) {
                widths[pos] = widths[pos].max(val.len());
            }
        }
    }

    let mut out = String::new();
    if verbose {
        for (pos, &idx) in selected.iter().enumerate() {
            if pos > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{:<width$}", columns[idx].name, width = widths[pos]);
        }
        out.push('\n');
    }
    for row in rows {
        for (pos, &idx) in selected.iter().enumerate() {
            if pos > 0 {
                out.push(' ');
            }
            let val = row.get(idx).map_or("", String::as_str);
            let _ = write!(out, "{:<width$}", val, width = widths[pos]);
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

const fn col(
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
    }
}

pub const CAT_HELP_PATHS: &[&str] = &[
    "/_cat/aliases",
    "/_cat/aliases/{name}",
    "/_cat/allocation",
    "/_cat/allocation/{node_id}",
    "/_cat/cluster_manager",
    "/_cat/count",
    "/_cat/count/{index}",
    "/_cat/fielddata",
    "/_cat/fielddata/{fields}",
    "/_cat/health",
    "/_cat/indices",
    "/_cat/indices/{index}",
    "/_cat/master",
    "/_cat/nodeattrs",
    "/_cat/nodes",
    "/_cat/pending_tasks",
    "/_cat/pit_segments",
    "/_cat/pit_segments/_all",
    "/_cat/plugins",
    "/_cat/recovery",
    "/_cat/recovery/{index}",
    "/_cat/repositories",
    "/_cat/segment_replication",
    "/_cat/segment_replication/{index}",
    "/_cat/segments",
    "/_cat/segments/{index}",
    "/_cat/shards",
    "/_cat/shards/{index}",
    "/_cat/snapshots",
    "/_cat/snapshots/{repository}",
    "/_cat/tasks",
    "/_cat/templates",
    "/_cat/templates/{name}",
    "/_cat/thread_pool",
    "/_cat/thread_pool/{thread_pool_patterns}",
];

pub const LIST_HELP_PATHS: &[&str] = &[
    "/_list/indices",
    "/_list/indices/{index}",
    "/_list/shards",
    "/_list/shards/{index}",
];

pub const COLS_CAT_HELP: &[ColumnDef] = &[col(
    "endpoint",
    &["e"],
    "Available _cat endpoint",
    true,
    false,
)];

pub const COLS_CAT_ALIASES: &[ColumnDef] = &[
    col("alias", &["a"], "alias name", true, false),
    col("index", &["i", "idx"], "index alias points to", true, false),
    col("filter", &["f"], "filter", true, false),
    col("routing.index", &["ri"], "index routing", true, false),
    col("routing.search", &["rs"], "search routing", true, false),
    col("is_write_index", &["iwi"], "write index flag", true, false),
];

pub const COLS_CAT_ALLOCATION: &[ColumnDef] = &[
    col("shards", &["s"], "number of shards on node", true, true),
    col("disk.indices", &["di"], "disk used by indices", true, true),
    col("disk.used", &["du"], "disk used", true, true),
    col("disk.avail", &["da"], "disk available", true, true),
    col("disk.total", &["dt"], "disk total", true, true),
    col("disk.percent", &["dp"], "disk used percentage", true, true),
    col("host", &["h"], "host name", true, false),
    col("ip", &[], "ip address", true, false),
    col("node", &["n"], "node name", true, false),
];

pub const COLS_CAT_CLUSTER_MANAGER: &[ColumnDef] = &[
    col("id", &[], "node id", true, false),
    col("host", &["h"], "host name", true, false),
    col("ip", &[], "ip address", true, false),
    col("node", &["n"], "node name", true, false),
];

pub const COLS_CAT_COUNT: &[ColumnDef] = &[
    col(
        "epoch",
        &[],
        "seconds since 1970-01-01 00:00:00",
        true,
        true,
    ),
    col("timestamp", &["ts"], "time in HH:MM:SS", true, false),
    col("count", &["c"], "docs count", true, true),
];

pub const COLS_CAT_FIELDDATA: &[ColumnDef] = &[
    col("id", &[], "node id", true, false),
    col("host", &["h"], "host name", true, false),
    col("ip", &[], "ip address", true, false),
    col("node", &["n"], "node name", true, false),
    col("field", &["f"], "field name", true, false),
    col("size", &["s"], "fielddata memory size", true, true),
];

pub const COLS_CAT_HEALTH: &[ColumnDef] = &[
    col(
        "epoch",
        &[],
        "seconds since 1970-01-01 00:00:00",
        true,
        true,
    ),
    col("timestamp", &["ts"], "time in HH:MM:SS", true, false),
    col("cluster", &["cl"], "cluster name", true, false),
    col("status", &["st"], "health status", true, false),
    col("node.total", &["nt"], "total number of nodes", true, true),
    col("node.data", &["nd"], "number of data nodes", true, true),
    col(
        "discovered_cluster_manager",
        &["dcm"],
        "discovered cluster manager",
        true,
        false,
    ),
    col("shards", &["t", "sh"], "total active shards", true, true),
    col("pri", &["p"], "primary shards", true, true),
    col("relo", &["r"], "relocating shards", true, true),
    col("init", &["i"], "initializing shards", true, true),
    col("unassign", &["u"], "unassigned shards", true, true),
    col("pending_tasks", &["pt"], "pending tasks", true, true),
    col(
        "max_task_wait_time",
        &["mtwt"],
        "max task wait time",
        true,
        true,
    ),
    col(
        "active_shards_percent",
        &["asp"],
        "active shards percentage",
        true,
        true,
    ),
];

pub const COLS_CAT_INDICES: &[ColumnDef] = &[
    col("health", &["h"], "current health status", true, false),
    col("status", &["s"], "open/close status", true, false),
    col("index", &["i", "idx"], "index name", true, false),
    col("uuid", &["id"], "index uuid", true, false),
    col("pri", &["p"], "number of primary shards", true, true),
    col("rep", &["r"], "number of replica shards", true, true),
    col(
        "docs.count",
        &["dc", "docsCount"],
        "available docs",
        true,
        true,
    ),
    col(
        "docs.deleted",
        &["dd", "docsDeleted"],
        "deleted docs",
        true,
        true,
    ),
    col(
        "store.size",
        &["ss", "storeSize"],
        "store size of primaries & replicas",
        true,
        true,
    ),
    col(
        "pri.store.size",
        &["pss"],
        "store size of primaries",
        true,
        true,
    ),
];

pub const COLS_CAT_NODEATTRS: &[ColumnDef] = &[
    col("node", &["n"], "node name", true, false),
    col("host", &["h"], "host name", true, false),
    col("ip", &[], "ip address", true, false),
    col("attr", &["a"], "attribute name", true, false),
    col("value", &["v"], "attribute value", true, false),
];

pub const COLS_CAT_NODES: &[ColumnDef] = &[
    col("ip", &[], "ip address", true, false),
    col("heap.percent", &["hp"], "used heap ratio", true, true),
    col(
        "ram.percent",
        &["rp"],
        "used machine memory ratio",
        true,
        true,
    ),
    col("cpu", &[], "cpu utilization", true, true),
    col("load_1m", &["l"], "1m load average", true, true),
    col("load_5m", &[], "5m load average", true, true),
    col("load_15m", &[], "15m load average", true, true),
    col("node.role", &["r", "role"], "node roles", true, false),
    col(
        "cluster_manager",
        &["m", "master"],
        "is cluster manager",
        true,
        false,
    ),
    col("name", &["n"], "node name", true, false),
];

pub const COLS_CAT_PENDING_TASKS: &[ColumnDef] = &[
    col("insertOrder", &["i"], "insert order", true, true),
    col("timeInQueue", &["t"], "time in queue", true, true),
    col("priority", &["p"], "task priority", true, false),
    col("source", &["s"], "task source", true, false),
];

pub const COLS_CAT_PIT_SEGMENTS: &[ColumnDef] = &[
    col("index", &["i", "idx"], "index name", true, false),
    col("shard", &["s"], "shard number", true, true),
    col("prirep", &["p"], "primary or replica", true, false),
    col("ip", &[], "ip address", true, false),
    col("segment", &["seg"], "segment name", true, false),
    col("generation", &["g"], "segment generation", true, true),
    col("docs.count", &["dc"], "docs count", true, true),
    col("docs.deleted", &["dd"], "docs deleted", true, true),
    col("size", &["sz"], "segment size", true, true),
    col("size.memory", &["sm"], "segment memory", true, true),
    col("committed", &["cm"], "committed flag", true, false),
    col("searchable", &["sr"], "searchable flag", true, false),
    col("version", &["v"], "segment version", true, false),
    col("compound", &["cp"], "compound file flag", true, false),
];

pub const COLS_CAT_PLUGINS: &[ColumnDef] = &[
    col("name", &["n"], "node name", true, false),
    col("component", &["c"], "plugin component", true, false),
    col("version", &["v"], "plugin version", true, false),
    col(
        "description",
        &["d", "desc"],
        "plugin description",
        true,
        false,
    ),
];

pub const COLS_CAT_RECOVERY: &[ColumnDef] = &[
    col("index", &["i", "idx"], "index name", true, false),
    col("shard", &["s"], "shard number", true, true),
    col("time", &["t"], "recovery duration", true, true),
    col("type", &[], "recovery type", true, false),
    col("stage", &[], "recovery stage", true, false),
    col("source_host", &["shost"], "source host", true, false),
    col("source_node", &["snode"], "source node", true, false),
    col("target_host", &["thost"], "target host", true, false),
    col("target_node", &["tnode"], "target node", true, false),
    col("repository", &["r"], "snapshot repository", true, false),
    col("snapshot", &["sn"], "snapshot name", true, false),
    col("files", &["f"], "files recovered", true, true),
    col(
        "files_recovered",
        &["fr"],
        "files recovered count",
        true,
        true,
    ),
    col("files_percent", &["fp"], "files percent", true, true),
    col("files_total", &["ft"], "files total", true, true),
    col("bytes", &["b"], "bytes", true, true),
    col("bytes_recovered", &["br"], "bytes recovered", true, true),
    col("bytes_percent", &["bp"], "bytes percent", true, true),
    col("bytes_total", &["bt"], "bytes total", true, true),
    col("translog_ops", &["to"], "translog ops", true, true),
    col(
        "translog_ops_recovered",
        &["tor"],
        "translog ops recovered",
        true,
        true,
    ),
    col(
        "translog_ops_percent",
        &["top"],
        "translog ops percent",
        true,
        true,
    ),
];

pub const COLS_CAT_REPOSITORIES: &[ColumnDef] = &[
    col("id", &[], "repository id", true, false),
    col("type", &["t"], "repository type", true, false),
];

pub const COLS_CAT_SEGMENT_REPLICATION: &[ColumnDef] = &[
    col("shardId", &["s"], "shard id", true, true),
    col("index", &["i", "idx"], "index name", true, false),
    col("target_node", &["tn"], "target node", true, false),
    col("target_host", &["th"], "target host", true, false),
    col(
        "checkpoints_behind",
        &["cb"],
        "checkpoints behind",
        true,
        true,
    ),
    col("bytes_behind", &["bb"], "bytes behind", true, true),
    col("current_lag", &["cl"], "current lag", true, true),
    col(
        "last_completed_lag",
        &["lcl"],
        "last completed lag",
        true,
        true,
    ),
    col(
        "rejected_requests",
        &["rr"],
        "rejected requests",
        true,
        true,
    ),
];

pub const COLS_CAT_SEGMENTS: &[ColumnDef] = COLS_CAT_PIT_SEGMENTS;

pub const COLS_CAT_SHARDS: &[ColumnDef] = &[
    col("index", &["i", "idx"], "index name", true, false),
    col("shard", &["s"], "shard number", true, true),
    col("prirep", &["p"], "primary or replica", true, false),
    col("state", &["st"], "shard state", true, false),
    col("docs", &["d", "dc"], "docs count", true, true),
    col("store", &["sto"], "store size", true, true),
    col("ip", &[], "ip address", true, false),
    col("node", &["n"], "node name", true, false),
];

pub const COLS_CAT_SNAPSHOTS: &[ColumnDef] = &[
    col("id", &[], "snapshot id", true, false),
    col("status", &["s"], "snapshot status", true, false),
    col("start_epoch", &["se"], "start epoch seconds", true, true),
    col("start_time", &["st"], "start time", true, false),
    col("end_epoch", &["ee"], "end epoch seconds", true, true),
    col("end_time", &["et"], "end time", true, false),
    col("duration", &["dur"], "duration", true, true),
    col("indices", &["i"], "number of indices", true, true),
    col(
        "successful_shards",
        &["ss"],
        "successful shards",
        true,
        true,
    ),
    col("failed_shards", &["fs"], "failed shards", true, true),
    col("total_shards", &["ts"], "total shards", true, true),
    col("reason", &["r"], "reason for failures", false, false),
];

pub const COLS_CAT_TASKS: &[ColumnDef] = &[
    col("action", &["a"], "task action", true, false),
    col("task_id", &["id"], "task id", true, false),
    col("parent_task_id", &["pid"], "parent task id", true, false),
    col("type", &["t"], "task type", true, false),
    col("start_time", &["st"], "start epoch millis", true, true),
    col("timestamp", &["ts"], "timestamp", true, false),
    col("running_time", &["rt"], "running time", true, true),
    col("ip", &[], "ip address", true, false),
    col("node", &["n"], "node name", true, false),
];

pub const COLS_CAT_TEMPLATES: &[ColumnDef] = &[
    col("name", &["n"], "template name", true, false),
    col("index_patterns", &["ip"], "index patterns", true, false),
    col("order", &["o"], "template priority/order", true, true),
    col("version", &["v"], "template version", true, true),
    col("composed_of", &["co"], "component templates", true, false),
];

pub const COLS_CAT_THREAD_POOL: &[ColumnDef] = &[
    col("node_name", &["nn", "node"], "node name", true, false),
    col("name", &["n"], "thread pool name", true, false),
    col("active", &["a"], "active threads", true, true),
    col("queue", &["q"], "queued tasks", true, true),
    col("rejected", &["r"], "rejected tasks", true, true),
    col("completed", &["c"], "completed tasks", true, true),
    col("size", &["s"], "current pool size", true, true),
    col("type", &["t"], "pool type", true, false),
];

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{Principal, Tenant};

    #[test]
    fn bytes_and_time_unit_formatting() {
        assert_eq!(format_bytes(0, None), "0b");
        assert_eq!(format_bytes(2048, Some(ByteUnit::Kb)), "2kb");
        assert_eq!(format_bytes(3 * 1024 * 1024, Some(ByteUnit::Mb)), "3mb");
        assert_eq!(
            format_bytes(2 * 1024 * 1024 * 1024, Some(ByteUnit::Gb)),
            "2gb"
        );
        assert_eq!(
            format_bytes(2u64 * 1024 * 1024 * 1024 * 1024, Some(ByteUnit::Tb)),
            "2tb"
        );
        assert_eq!(format_time_ms(5, Some(TimeUnit::Nanos)), "5000000nanos");
        assert_eq!(format_time_ms(5, Some(TimeUnit::Micros)), "5000micros");
        assert_eq!(format_time_ms(500, Some(TimeUnit::Millis)), "500ms");
        assert_eq!(format_time_ms(5_000, Some(TimeUnit::Seconds)), "5s");
        assert_eq!(format_time_ms(120_000, Some(TimeUnit::Minutes)), "2m");
        assert_eq!(format_time_ms(7_200_000, Some(TimeUnit::Hours)), "2h");
        assert_eq!(format_time_ms(172_800_000, Some(TimeUnit::Days)), "2d");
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
        sort_rows(&cols, &mut rows, &specs);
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
