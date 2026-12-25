//! Typed zero-DOM ingest document representation, streaming `sonic-rs` JSON parser,
//! dotted-path helpers, and mustache template renderer.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};

use crate::json_out::{write_bool, write_i64, write_json_str, write_key};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};

/// Maximum JSON container nesting depth accepted by the ingest parser.
pub const MAX_INGEST_JSON_DEPTH: usize = 64;

/// Owned typed JSON value manipulated by ingest processors (zero `sonic_rs::Value` /
/// `serde_json::Value` DOM dependencies).
#[derive(Debug, Clone, PartialEq)]
pub enum IngestValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<IngestValue>),
    Object(BTreeMap<String, IngestValue>),
}

impl IngestValue {
    /// Returns a human-readable string representation (matches OpenSearch mustache & `convert`).
    #[must_use]
    pub fn to_string_value(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => {
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    format!("{f:.1}")
                } else {
                    f.to_string()
                }
            }
            Self::Str(s) => s.clone(),
            Self::Array(_) | Self::Object(_) => {
                let mut out = Vec::with_capacity(64);
                self.write_json(&mut out);
                String::from_utf8(out).unwrap_or_default()
            }
        }
    }

    /// Returns `true` when the value is considered empty (`null`, `""`, empty array/object).
    #[must_use]
    pub fn is_empty_value(&self) -> bool {
        match self {
            Self::Null => true,
            Self::Str(s) => s.is_empty(),
            Self::Array(a) => a.is_empty(),
            Self::Object(m) => m.is_empty(),
            Self::Bool(_) | Self::Int(_) | Self::Float(_) => false,
        }
    }

    /// Returns the string slice if this is [`IngestValue::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns this value as an `f64` if numeric.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Writes canonical JSON bytes directly using [`crate::json_out`].
    pub fn write_json(&self, out: &mut Vec<u8>) {
        match self {
            Self::Null => out.extend_from_slice(b"null"),
            Self::Bool(b) => write_bool(out, *b),
            Self::Int(i) => write_i64(out, *i),
            Self::Float(f) => write_ingest_f64(out, *f),
            Self::Str(s) => write_json_str(out, s),
            Self::Array(items) => {
                out.push(b'[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    item.write_json(out);
                }
                out.push(b']');
            }
            Self::Object(map) => {
                out.push(b'{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    write_key(out, k);
                    v.write_json(out);
                }
                out.push(b'}');
            }
        }
    }
}

/// Mutable document envelope flowing through an ingest pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct IngestDoc {
    pub index: String,
    pub id: Option<String>,
    pub routing: Option<String>,
    pub source: BTreeMap<String, IngestValue>,
    pub ingest_meta: BTreeMap<String, IngestValue>,
    pub dropped: bool,
    /// `_version`, `_version_type`, `_if_seq_no` and `_if_primary_term` of the request.
    pub version: Option<i64>,
    pub version_type: Option<String>,
    pub if_seq_no: Option<i64>,
    pub if_primary_term: Option<i64>,
    /// Ids of the pipelines that run on this document, innermost last.
    pub executed: Vec<String>,
}

/// The current time as an ISO 8601 string with milliseconds in UTC.
#[must_use]
pub fn now_iso() -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));
    let days = ms.div_euclid(86_400_000);
    let rem = ms.rem_euclid(86_400_000);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3_600_000,
        rem / 60_000 % 60,
        rem / 1000 % 60,
        rem % 1000
    )
}

impl IngestDoc {
    /// The write options of the request with what the pipeline changed in the document metadata,
    /// or `None` when it changed nothing.
    #[must_use]
    pub fn write_options(
        &self,
        base: &crate::engine::WriteOptions,
    ) -> Option<crate::engine::WriteOptions> {
        let version = self.version.and_then(|v| u64::try_from(v).ok());
        if version == base.version
            && self.version_type == base.version_type
            && self.if_seq_no == base.if_seq_no
            && self.routing == base.routing
            && self.if_primary_term.and_then(|v| u64::try_from(v).ok()) == base.if_primary_term
        {
            return None;
        }
        let mut opts = base.clone();
        opts.version = version;
        opts.version_type.clone_from(&self.version_type);
        opts.if_seq_no = self.if_seq_no;
        opts.if_primary_term = self.if_primary_term.and_then(|v| u64::try_from(v).ok());
        opts.routing.clone_from(&self.routing);
        Some(opts)
    }
}

impl IngestDoc {
    /// Takes the version and concurrency settings of the request, so processors see them.
    pub fn seed_write_options(&mut self, opts: &crate::engine::WriteOptions) {
        self.version = opts.version.and_then(|v| i64::try_from(v).ok());
        self.version_type.clone_from(&opts.version_type);
        self.if_seq_no = opts.if_seq_no;
        self.if_primary_term = opts.if_primary_term.and_then(|v| i64::try_from(v).ok());
    }

    /// A document with the given parts and the ingest timestamp.
    #[must_use]
    pub fn new(
        index: String,
        id: Option<String>,
        routing: Option<String>,
        source: BTreeMap<String, IngestValue>,
    ) -> Self {
        Self {
            index,
            id,
            routing,
            source,
            ingest_meta: BTreeMap::from([("timestamp".to_owned(), IngestValue::Str(now_iso()))]),
            dropped: false,
            version: None,
            version_type: None,
            if_seq_no: None,
            if_primary_term: None,
            executed: Vec::new(),
        }
    }

    /// Creates an [`IngestDoc`] by streaming-parsing raw JSON `_source` bytes.
    pub fn from_json_source(
        index: impl Into<String>,
        id: Option<String>,
        routing: Option<String>,
        source_json: &[u8],
    ) -> QuorixResult<Self> {
        let source = if source_json.trim_ascii().is_empty() {
            BTreeMap::new()
        } else {
            match parse_ingest_value(source_json, true)? {
                IngestValue::Object(map) => map,
                _ => {
                    return Err(QuorixError::Parsing {
                        reason: "ingest document _source must be a JSON object".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
            }
        };
        Ok(Self {
            index: index.into(),
            id,
            routing,
            source,
            ingest_meta: BTreeMap::from([("timestamp".to_owned(), IngestValue::Str(now_iso()))]),
            dropped: false,
            version: None,
            version_type: None,
            if_seq_no: None,
            if_primary_term: None,
            executed: Vec::new(),
        })
    }

    /// Encodes `_source` back to canonical UTF-8 JSON bytes.
    #[must_use]
    pub fn source_to_json_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        IngestValue::Object(self.source.clone()).write_json(&mut out);
        out
    }

    /// Reads a field by dotted path (supports `_index`, `_id`, `_routing`, `_ingest.*`).
    #[must_use]
    pub fn get_field(&self, path: &str) -> Option<&IngestValue> {
        if let Some(rest) = path.strip_prefix("_ingest.") {
            return get_dotted_map(&self.ingest_meta, rest);
        }
        if let Some(v) = self.source.get(path) {
            return Some(v);
        }
        get_dotted_map(&self.source, path)
    }

    /// Reads a field strictly by dotted path traversal (does not match literal dotted top-level keys).
    #[must_use]
    pub fn get_field_dotted(&self, path: &str) -> Option<&IngestValue> {
        if let Some(rest) = path.strip_prefix("_ingest.") {
            return get_dotted_map(&self.ingest_meta, rest);
        }
        get_dotted_map(&self.source, path)
    }

    /// Reads a field returning an owned [`IngestValue`] (also handles `_index`/`_id`/`_routing`).
    #[must_use]
    pub fn get_field_owned(&self, path: &str) -> Option<IngestValue> {
        match path {
            "_index" => Some(IngestValue::Str(self.index.clone())),
            "_id" => self.id.clone().map(IngestValue::Str),
            "_routing" => self.routing.clone().map(IngestValue::Str),
            "_version" => self.version.map(IngestValue::Int),
            "_version_type" => self.version_type.clone().map(IngestValue::Str),
            "_if_seq_no" => self.if_seq_no.map(IngestValue::Int),
            "_if_primary_term" => self.if_primary_term.map(IngestValue::Int),
            _ => self.get_field(path).cloned(),
        }
    }

    /// Returns `true` when the dotted path exists on this document.
    #[must_use]
    pub fn has_field(&self, path: &str) -> bool {
        match path {
            "_index" => true,
            "_id" => self.id.is_some(),
            "_routing" => self.routing.is_some(),
            "_version" => self.version.is_some(),
            "_version_type" => self.version_type.is_some(),
            "_if_seq_no" => self.if_seq_no.is_some(),
            "_if_primary_term" => self.if_primary_term.is_some(),
            _ => self.get_field(path).is_some(),
        }
    }

    /// Writes a value at a dotted path (creating intermediate objects as needed).
    pub fn set_field(&mut self, path: &str, value: IngestValue) -> QuorixResult<()> {
        match path {
            "_index" => {
                self.index = value.to_string_value();
                Ok(())
            }
            "_id" => {
                self.id = match value {
                    IngestValue::Null => None,
                    other => Some(other.to_string_value()),
                };
                Ok(())
            }
            "_routing" => {
                self.routing = match value {
                    IngestValue::Null => None,
                    other => Some(other.to_string_value()),
                };
                Ok(())
            }
            "_version" | "_if_seq_no" | "_if_primary_term" => {
                let n = match &value {
                    IngestValue::Int(i) => Some(*i),
                    IngestValue::Null => None,
                    other => Some(other.to_string_value().parse::<i64>().map_err(|_| {
                        QuorixError::IllegalArgument {
                            reason: format!(
                                "Failed to parse parameter [{path}], only int or long is accepted"
                            ),
                        }
                    })?),
                };
                match path {
                    "_version" => self.version = n,
                    "_if_seq_no" => self.if_seq_no = n,
                    _ => self.if_primary_term = n,
                }
                Ok(())
            }
            "_version_type" => {
                self.version_type = match value {
                    IngestValue::Null => None,
                    other => Some(other.to_string_value()),
                };
                Ok(())
            }
            _ => {
                if let Some(rest) = path.strip_prefix("_ingest.") {
                    set_dotted_map(&mut self.ingest_meta, rest, value)
                } else {
                    set_dotted_map(&mut self.source, path, value)
                }
            }
        }
    }

    /// Removes a field at a dotted path, returning the removed value if present.
    pub fn remove_field(&mut self, path: &str) -> Option<IngestValue> {
        match path {
            "_id" => self.id.take().map(IngestValue::Str),
            "_routing" => self.routing.take().map(IngestValue::Str),
            "_version" => self.version.take().map(IngestValue::Int),
            "_version_type" => self.version_type.take().map(IngestValue::Str),
            "_if_seq_no" => self.if_seq_no.take().map(IngestValue::Int),
            "_if_primary_term" => self.if_primary_term.take().map(IngestValue::Int),
            _ => {
                if let Some(rest) = path.strip_prefix("_ingest.") {
                    remove_dotted_map(&mut self.ingest_meta, rest)
                } else if let Some(v) = self.source.remove(path) {
                    Some(v)
                } else {
                    remove_dotted_map(&mut self.source, path)
                }
            }
        }
    }

    /// Renders a lightweight mustache template (`{{field}}` or `{{{field}}}`) against this doc.
    #[must_use]
    pub fn render_template(&self, template: &str) -> String {
        if !template.contains("{{") {
            return template.to_owned();
        }
        let mut out = String::with_capacity(template.len() + 16);
        let mut rest = template;
        while let Some(start) = rest.find("{{") {
            out.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            let (is_triple, inner_start) = if let Some(s) = after.strip_prefix('{') {
                (true, s)
            } else {
                (false, after)
            };
            let close = if is_triple { "}}}" } else { "}}" };
            let Some(end) = inner_start.find(close) else {
                out.push_str(&rest[start..]);
                return out;
            };
            let key = inner_start[..end].trim();
            if let Some(val) = self.get_field_owned(key) {
                out.push_str(&val.to_string_value());
            }
            rest = &inner_start[end + close.len()..];
        }
        out.push_str(rest);
        out
    }

    /// Writes the full simulation document envelope (`_index`, `_id`, `_source`, `_ingest`).
    pub fn write_envelope_json(&self, out: &mut Vec<u8>) {
        out.push(b'{');
        write_key(out, "_index");
        write_json_str(out, &self.index);
        if let Some(ref id) = self.id {
            out.push(b',');
            write_key(out, "_id");
            write_json_str(out, id);
        }
        if let Some(ref routing) = self.routing {
            out.push(b',');
            write_key(out, "_routing");
            write_json_str(out, routing);
        }
        for (key, num) in [
            ("_version", self.version),
            ("_if_seq_no", self.if_seq_no),
            ("_if_primary_term", self.if_primary_term),
        ] {
            if let Some(n) = num {
                out.push(b',');
                write_key(out, key);
                write_json_str(out, &n.to_string());
            }
        }
        if let Some(ref vt) = self.version_type {
            out.push(b',');
            write_key(out, "_version_type");
            write_json_str(out, vt);
        }
        out.extend_from_slice(b",\"_source\":");
        IngestValue::Object(self.source.clone()).write_json(out);
        if !self.ingest_meta.is_empty() {
            out.extend_from_slice(b",\"_ingest\":");
            IngestValue::Object(self.ingest_meta.clone()).write_json(out);
        }
        out.push(b'}');
    }
}

fn write_ingest_f64(out: &mut Vec<u8>, v: f64) {
    if !v.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    let s = v.to_string();
    out.extend_from_slice(s.as_bytes());
    if !s.contains(['.', 'e', 'E']) {
        out.extend_from_slice(b".0");
    }
}

fn array_index(seg: &str, len: usize) -> Option<usize> {
    let n: usize = seg.parse().ok()?;
    (n < len).then_some(n)
}

fn get_dotted_map<'a>(
    map: &'a BTreeMap<String, IngestValue>,
    path: &str,
) -> Option<&'a IngestValue> {
    let mut parts = path.split('.');
    let mut cur = map.get(parts.next()?)?;
    for seg in parts {
        cur = match cur {
            IngestValue::Object(inner) => inner.get(seg)?,
            IngestValue::Array(items) => items.get(array_index(seg, items.len())?)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn set_dotted_map(
    map: &mut BTreeMap<String, IngestValue>,
    path: &str,
    value: IngestValue,
) -> QuorixResult<()> {
    let segments: Vec<&str> = path.split('.').collect();
    if segments.is_empty() || segments.iter().any(|s| s.is_empty()) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid field path [{path}]"),
        });
    }
    let (last, parents) = segments.split_last().expect("non-empty");
    let not_object = |seg: &str| QuorixError::IllegalArgument {
        reason: format!(
            "cannot set [{last}] with parent object of type [{seg}] as part of path [{path}]"
        ),
    };
    let mut cur = map
        .entry((*parents.first().unwrap_or(last)).to_owned())
        .or_insert_with(|| IngestValue::Object(BTreeMap::new()));
    if parents.is_empty() {
        *cur = value;
        return Ok(());
    }
    for seg in parents.iter().skip(1) {
        cur = match cur {
            IngestValue::Object(inner) => inner
                .entry((*seg).to_owned())
                .or_insert_with(|| IngestValue::Object(BTreeMap::new())),
            IngestValue::Array(items) => {
                let idx = array_index(seg, items.len()).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("[{seg}] is out of bounds for array with length [{}] as part of path [{path}]", items.len()),
                })?;
                &mut items[idx]
            }
            _ => {
                let kind = crate::ingest::config::java_type_name(cur);
                return Err(not_object(kind));
            }
        };
    }
    match cur {
        IngestValue::Object(inner) => {
            inner.insert((*last).to_owned(), value);
            Ok(())
        }
        IngestValue::Array(items) => {
            let idx = array_index(last, items.len()).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("[{last}] is out of bounds for array with length [{}] as part of path [{path}]", items.len()),
            })?;
            items[idx] = value;
            Ok(())
        }
        _ => Err(not_object(crate::ingest::config::java_type_name(cur))),
    }
}

fn remove_dotted_map(map: &mut BTreeMap<String, IngestValue>, path: &str) -> Option<IngestValue> {
    let segments: Vec<&str> = path.split('.').collect();
    let (last, parents) = segments.split_last()?;
    let Some((first, rest)) = parents.split_first() else {
        return map.remove(*last);
    };
    let mut cur = map.get_mut(*first)?;
    for seg in rest {
        cur = match cur {
            IngestValue::Object(inner) => inner.get_mut(*seg)?,
            IngestValue::Array(items) => {
                let idx = array_index(seg, items.len())?;
                &mut items[idx]
            }
            _ => return None,
        };
    }
    match cur {
        IngestValue::Object(inner) => inner.remove(*last),
        IngestValue::Array(items) => {
            let idx = array_index(last, items.len())?;
            Some(items.remove(idx))
        }
        _ => None,
    }
}

/// Streaming zero-DOM parser converting UTF-8 JSON bytes into an [`IngestValue`] via
/// [`crate::sax::parse_document_dedup`] (for objects) or a lightweight scalar/array scanner.
pub fn parse_ingest_value(input: &[u8], allow_duplicate_keys: bool) -> QuorixResult<IngestValue> {
    let trimmed = input.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "unexpected EOF while parsing JSON value".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if trimmed[0] == b'{' {
        if !allow_duplicate_keys {
            let mut pool = DocArenaPool::new();
            let parsed = parse_document_dedup(trimmed, &mut pool)?;
            if parsed.duplicate_overrides > 0 {
                return Err(QuorixError::Parsing {
                    reason: "duplicate key not allowed in JSON payload".to_owned(),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
            return arena_value_to_ingest(&ArenaValue::Object(parsed.root), 0);
        }
        let mut pool = DocArenaPool::new();
        let parsed = parse_document_dedup(trimmed, &mut pool)?;
        return arena_value_to_ingest(&ArenaValue::Object(parsed.root), 0);
    }
    // Wrap non-object JSON value inside a synthetic object so `parse_document_dedup` handles
    // strings, escapes, numbers, booleans, nulls, and nested arrays with zero DOM allocations.
    let mut wrapped = Vec::with_capacity(trimmed.len() + 6);
    wrapped.extend_from_slice(b"{\"_\":");
    wrapped.extend_from_slice(trimmed);
    wrapped.push(b'}');
    let mut pool = DocArenaPool::new();
    let parsed = parse_document_dedup(&wrapped, &mut pool)?;
    let Some(inner) = parsed.root.get("_") else {
        return Err(QuorixError::Parsing {
            reason: "failed to parse JSON value".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    arena_value_to_ingest(inner, 0)
}

fn arena_value_to_ingest(val: &ArenaValue<'_>, depth: usize) -> QuorixResult<IngestValue> {
    if depth > MAX_INGEST_JSON_DEPTH {
        return Err(QuorixError::Parsing {
            reason: format!("JSON nesting depth exceeds maximum ({MAX_INGEST_JSON_DEPTH})"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    match val {
        ArenaValue::Null => Ok(IngestValue::Null),
        ArenaValue::Bool(b) => Ok(IngestValue::Bool(*b)),
        ArenaValue::Number(num) => {
            if !num.is_float()
                && let Some(i) = num.as_i64()
            {
                Ok(IngestValue::Int(i))
            } else if let Some(f) = num.as_f64() {
                Ok(IngestValue::Float(f))
            } else {
                Err(QuorixError::Parsing {
                    reason: format!("invalid JSON number [{}]", num.as_raw_str()),
                    line: None,
                    col: None,
                    caused_by: None,
                })
            }
        }
        ArenaValue::Str(s) => Ok(IngestValue::Str((*s).to_owned())),
        ArenaValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(arena_value_to_ingest(item, depth + 1)?);
            }
            Ok(IngestValue::Array(out))
        }
        ArenaValue::Object(obj) => {
            let mut map = BTreeMap::new();
            for field in obj.iter() {
                map.insert(
                    field.key.to_owned(),
                    arena_value_to_ingest(&field.value, depth + 1)?,
                );
            }
            Ok(IngestValue::Object(map))
        }
    }
}
