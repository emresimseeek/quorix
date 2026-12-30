//! Multi-format SQL/PPL serializers, JDBC cursor pagination, `_explain` translators,
//! query datasource CRUD store, and SQL/PPL stats/settings service.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, MemoryReservation, OsRng, QuorixError, QuorixResult,
    QuorixRng, SecurityContext,
};
use quorix_search::ContextOwner;

use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, DictionaryArray, Float32Array,
    Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeStringArray, ListArray,
    NullArray, StringArray, StructArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use datafusion::arrow::datatypes::{DataType, Int32Type, SchemaRef, TimeUnit, UInt32Type};
use datafusion::arrow::record_batch::RecordBatch;
use serde_json::{Map, Value, json};

use crate::ppl::PplLogicalPlan;
use crate::sql::LogicalPlan;

// ---------------------------------------------------------------------------------------------
// Output Formats & Serializers
// ---------------------------------------------------------------------------------------------

/// Supported OpenSearch SQL/PPL response serialization formats (`?format=...`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// OpenSearch JDBC driver JSON schema (`schema`, `datarows`, `total`, `size`, `status`).
    #[default]
    Jdbc,
    /// Standard OpenSearch SQL/PPL JSON output.
    Json,
    /// RFC 4180 CSV output with optional formula-injection sanitization (default `true`).
    Csv {
        /// Prefix cells starting with `=`, `+`, `-`, `@` with `'` when `true`.
        sanitize: bool,
    },
    /// Pipe-delimited ASCII table (`text/plain`).
    Raw,
    /// YAML document (`text/yaml`).
    Yaml,
}

impl OutputFormat {
    /// Parses `?format=` and `?sanitize=` query parameters into an [`OutputFormat`].
    pub fn from_params(format: Option<&str>, sanitize: Option<&str>) -> Result<Self, String> {
        let sanitize_csv = match sanitize.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("true") | Some("1") => true,
            Some("false") | Some("0") => false,
            Some(other) => {
                return Err(format!(
                    "invalid sanitize parameter '{other}': expected true or false"
                ));
            }
        };
        match format.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("jdbc") => Ok(Self::Jdbc),
            Some("json") => Ok(Self::Json),
            Some("csv") => Ok(Self::Csv {
                sanitize: sanitize_csv,
            }),
            Some("raw") => Ok(Self::Raw),
            Some("yaml") | Some("yml") => Ok(Self::Yaml),
            Some(other) => Err(format!(
                "unsupported format '{other}': expected one of jdbc, json, csv, raw, yaml"
            )),
        }
    }

    /// Returns the HTTP `Content-Type` header value for this format.
    #[must_use]
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Jdbc | Self::Json => "application/json; charset=UTF-8",
            Self::Csv { .. } => "text/csv; charset=UTF-8",
            Self::Raw => "text/plain; charset=UTF-8",
            Self::Yaml => "text/yaml; charset=UTF-8",
        }
    }
}

/// Maps an Arrow [`DataType`] to the OpenSearch SQL/JDBC column type string.
#[must_use]
pub fn arrow_type_to_opensearch(dt: &DataType) -> &'static str {
    match dt {
        DataType::Boolean => "boolean",
        DataType::Int8 => "byte",
        DataType::Int16 => "short",
        DataType::Int32 => "integer",
        DataType::Int64 | DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => "long",
        DataType::UInt64 => "unsigned_long",
        DataType::Float32 | DataType::Float16 => "float",
        DataType::Float64 => "double",
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "text",
        DataType::Dictionary(_, value)
            if matches!(**value, DataType::Utf8 | DataType::LargeUtf8) =>
        {
            "keyword"
        }
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) => "date",
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => "array",
        DataType::Struct(_) | DataType::Map(_, _) => "object",
        DataType::Null => "null",
        _ => "text",
    }
}

/// Maps an Arrow [`DataType`] to the OpenSearch 3.10.1 PPL column type string.
#[must_use]
pub fn arrow_type_to_opensearch_ppl(dt: &DataType) -> &'static str {
    match dt {
        DataType::Boolean => "boolean",
        DataType::Int8 => "tinyint",
        DataType::Int16 => "smallint",
        DataType::Int32 => "int",
        DataType::Int64 | DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => "bigint",
        DataType::UInt64 => "unsigned_long",
        DataType::Float32 | DataType::Float16 => "float",
        DataType::Float64 => "double",
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "string",
        DataType::Dictionary(_, value)
            if matches!(**value, DataType::Utf8 | DataType::LargeUtf8) =>
        {
            "string"
        }
        DataType::Date32 => "date",
        DataType::Time32(_) | DataType::Time64(_) => "time",
        DataType::Date64 | DataType::Timestamp(_, _) => "timestamp",
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => "array",
        DataType::Struct(_) | DataType::Map(_, _) => "object",
        DataType::Null => "null",
        _ => "string",
    }
}

/// Replaces `?` parameter placeholders outside quoted strings/identifiers with typed SQL
/// literals from `params`.
pub fn substitute_sql_parameters(query: &str, params: &[Value]) -> QuorixResult<String> {
    let mut literals = Vec::with_capacity(params.len());
    for param in params {
        literals.push(sql_parameter_literal(param)?);
    }
    let bytes = query.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(query.len() + 16);
    let mut next = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    out.push(quote);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if b == b'?' {
            let Some(lit) = literals.get(next) else {
                return Err(QuorixError::IllegalArgument {
                    reason: "SQL parameter count does not match query placeholders".to_owned(),
                });
            };
            out.extend_from_slice(lit.as_bytes());
            next += 1;
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    if next != literals.len() {
        return Err(QuorixError::IllegalArgument {
            reason: "SQL parameter count does not match query placeholders".to_owned(),
        });
    }
    String::from_utf8(out).map_err(|e| QuorixError::IllegalArgument {
        reason: format!("invalid UTF-8 in SQL parameter substitution: {e}"),
    })
}

fn sql_parameter_literal(param: &Value) -> QuorixResult<String> {
    let ty = param
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("string")
        .to_ascii_lowercase();
    let value = param.get("value").unwrap_or(&Value::Null);
    if value.is_null() {
        return Ok("NULL".to_owned());
    }
    match ty.as_str() {
        "integer" | "int" | "long" | "short" | "byte" | "float" | "double" | "half_float"
        | "scaled_float" | "unsigned_long" => {
            let num = match value {
                Value::Number(n) => n.to_string(),
                Value::String(s) => s.trim().to_owned(),
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid numeric SQL parameter value [{value}]"),
                    });
                }
            };
            if num.parse::<f64>().is_err() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid numeric SQL parameter value [{num}]"),
                });
            }
            Ok(num)
        }
        "boolean" | "bool" => {
            let b = match value {
                Value::Bool(b) => *b,
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("invalid boolean SQL parameter value [{s}]"),
                        });
                    }
                },
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid boolean SQL parameter value [{value}]"),
                    });
                }
            };
            Ok(if b {
                "TRUE".to_owned()
            } else {
                "FALSE".to_owned()
            })
        }
        _ => {
            let raw = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Ok(format!("'{}'", raw.replace('\'', "''")))
        }
    }
}

/// Renders an `f32` at its shortest round-trip precision (`0.1`, not `0.10000000149011612`).
fn f32_to_json(v: f32) -> Value {
    if !v.is_finite() {
        return Value::String(v.to_string());
    }
    v.to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// Converts a single cell of an Arrow [`ArrayRef`] into a [`serde_json::Value`].
#[must_use]
pub fn arrow_cell_to_json(col: &ArrayRef, row: usize) -> Value {
    if row >= col.len() || col.is_null(row) {
        return Value::Null;
    }
    match col.data_type() {
        DataType::Null => Value::Null,
        DataType::Boolean => col
            .as_any()
            .downcast_ref::<BooleanArray>()
            .map_or(Value::Null, |a| Value::Bool(a.value(row))),
        DataType::Int8 => col
            .as_any()
            .downcast_ref::<Int8Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Int16 => col
            .as_any()
            .downcast_ref::<Int16Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Int32 => col
            .as_any()
            .downcast_ref::<Int32Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::UInt8 => col
            .as_any()
            .downcast_ref::<UInt8Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::UInt16 => col
            .as_any()
            .downcast_ref::<UInt16Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::UInt32 => col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::UInt64 => col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Float32 => col
            .as_any()
            .downcast_ref::<Float32Array>()
            .map_or(Value::Null, |a| f32_to_json(a.value(row))),
        DataType::Float64 => col
            .as_any()
            .downcast_ref::<Float64Array>()
            .map_or(Value::Null, |a| {
                let v = a.value(row);
                if v.is_finite() {
                    json!(v)
                } else {
                    Value::String(v.to_string())
                }
            }),
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .map_or(Value::Null, |a| Value::String(a.value(row).to_owned())),
        DataType::LargeUtf8 => col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map_or(Value::Null, |a| Value::String(a.value(row).to_owned())),
        DataType::Dictionary(key, val)
            if matches!(**key, DataType::UInt32) && matches!(**val, DataType::Utf8) =>
        {
            if let Some(dict) = col.as_any().downcast_ref::<DictionaryArray<UInt32Type>>()
                && let Some(values) = dict.values().as_any().downcast_ref::<StringArray>()
            {
                let idx = dict.keys().value(row) as usize;
                if idx < values.len() {
                    return Value::String(values.value(idx).to_owned());
                }
            }
            Value::Null
        }
        DataType::Dictionary(key, val)
            if matches!(**key, DataType::Int32) && matches!(**val, DataType::Utf8) =>
        {
            if let Some(dict) = col.as_any().downcast_ref::<DictionaryArray<Int32Type>>()
                && let Some(values) = dict.values().as_any().downcast_ref::<StringArray>()
            {
                let idx = dict.keys().value(row);
                if idx >= 0 {
                    return Value::String(values.value(idx as usize).to_owned());
                }
            }
            Value::Null
        }
        DataType::Date32 => col
            .as_any()
            .downcast_ref::<Date32Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Date64 => col
            .as_any()
            .downcast_ref::<Date64Array>()
            .map_or(Value::Null, |a| json!(a.value(row))),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => col
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .map_or(Value::Null, |a| json!(a.value(row))),
            TimeUnit::Millisecond => col
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .map_or(Value::Null, |a| json!(a.value(row))),
            TimeUnit::Microsecond => col
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .map_or(Value::Null, |a| json!(a.value(row))),
            TimeUnit::Nanosecond => col
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .map_or(Value::Null, |a| json!(a.value(row))),
        },
        DataType::List(_) => col
            .as_any()
            .downcast_ref::<ListArray>()
            .map_or(Value::Null, |a| {
                let inner = a.value(row);
                let items: Vec<Value> = (0..inner.len())
                    .map(|i| arrow_cell_to_json(&inner, i))
                    .collect();
                Value::Array(items)
            }),
        DataType::Struct(fields) => {
            col.as_any()
                .downcast_ref::<StructArray>()
                .map_or(Value::Null, |a| {
                    let mut obj = Map::new();
                    for (idx, field) in fields.iter().enumerate() {
                        if let Some(child) = a.columns().get(idx) {
                            let value = arrow_cell_to_json(child, row);
                            if !value.is_null() {
                                obj.insert(field.name().clone(), value);
                            }
                        }
                    }
                    Value::Object(obj)
                })
        }
        _ => {
            if let Some(_nulls) = col.as_any().downcast_ref::<NullArray>() {
                Value::Null
            } else {
                Value::String(
                    datafusion::arrow::util::display::array_value_to_string(col, row)
                        .unwrap_or_default(),
                )
            }
        }
    }
}

fn mapping_type_to_opensearch(field_type: &str, is_ppl: bool) -> Option<&'static str> {
    if is_ppl {
        match field_type {
            "boolean" | "bool" => Some("boolean"),
            "byte" => Some("tinyint"),
            "short" => Some("smallint"),
            "integer" | "int" => Some("int"),
            "long" | "i64" => Some("bigint"),
            "unsigned_long" => Some("unsigned_long"),
            "float" | "half_float" => Some("float"),
            "double" | "f64" | "scaled_float" => Some("double"),
            "keyword" | "constant_keyword" | "text" | "wildcard" | "match_only_text" => {
                Some("string")
            }
            "ip" => Some("ip"),
            "geo_point" => Some("geo_point"),
            "nested" => Some("array"),
            "object" => Some("object"),
            "date" | "date_nanos" | "timestamp" => Some("timestamp"),
            _ => None,
        }
    } else {
        match field_type {
            "boolean" | "bool" => Some("boolean"),
            "byte" => Some("byte"),
            "short" => Some("short"),
            "integer" | "int" => Some("integer"),
            "long" | "i64" => Some("long"),
            "unsigned_long" => Some("unsigned_long"),
            "float" | "half_float" => Some("float"),
            "double" | "f64" | "scaled_float" => Some("double"),
            "keyword" | "constant_keyword" => Some("keyword"),
            "text" | "match_only_text" => Some("text"),
            "ip" => Some("ip"),
            "geo_point" => Some("geo_point"),
            "nested" => Some("nested"),
            "object" => Some("object"),
            "date" | "date_nanos" => Some("date"),
            _ => None,
        }
    }
}

struct SchemaColumn {
    name: String,
    ty: &'static str,
    alias: Option<String>,
}

/// Flattens a slice of [`RecordBatch`]es into `(schema_entries, rows)`.
fn extract_schema_and_rows_with_mode(
    batches: &[RecordBatch],
    is_ppl: bool,
) -> (Vec<SchemaColumn>, Vec<Vec<Value>>) {
    let Some(first) = batches.first() else {
        return (Vec::new(), Vec::new());
    };
    let schema: SchemaRef = first.schema();
    let cols: Vec<SchemaColumn> = schema
        .fields()
        .iter()
        .map(|f| {
            let ty = f
                .metadata()
                .get("quorix.field_type")
                .and_then(|ft| mapping_type_to_opensearch(ft, is_ppl))
                .unwrap_or_else(|| {
                    if is_ppl {
                        arrow_type_to_opensearch_ppl(f.data_type())
                    } else {
                        arrow_type_to_opensearch(f.data_type())
                    }
                });
            let name = if is_ppl {
                f.name().clone()
            } else {
                f.metadata()
                    .get("quorix.sql_name")
                    .cloned()
                    .unwrap_or_else(|| f.name().clone())
            };
            let alias = if is_ppl {
                None
            } else {
                f.metadata().get("quorix.sql_alias").cloned()
            };
            SchemaColumn { name, ty, alias }
        })
        .collect();
    let single_precision: Vec<bool> = cols.iter().map(|c| c.ty == "float").collect();
    let mut rows = Vec::new();
    for batch in batches {
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for c in 0..batch.num_columns() {
                let col = batch.column(c);
                let narrowed =
                    if single_precision.get(c).copied().unwrap_or(false) && !col.is_null(r) {
                        col.as_any()
                            .downcast_ref::<Float64Array>()
                            .map(|a| a.value(r))
                    } else {
                        None
                    };
                row.push(match narrowed {
                    Some(v) => f32_to_json(v as f32),
                    None if is_ppl => format_ppl_temporal(col, r)
                        .map_or_else(|| arrow_cell_to_json(col, r), Value::String),
                    None => arrow_cell_to_json(col, r),
                });
            }
            rows.push(row);
        }
    }
    (cols, rows)
}

/// Formats a `Date32`, `Time32(Second)`, or `Timestamp` cell for PPL JSON output.
fn format_ppl_temporal(col: &ArrayRef, row: usize) -> Option<String> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::Date32 => {
            let days = col.as_any().downcast_ref::<Date32Array>()?.value(row);
            let (y, m, d) = crate::ppl_exec::ops::civil_from_days(i64::from(days));
            Some(format!("{y:04}-{m:02}-{d:02}"))
        }
        DataType::Time32(TimeUnit::Second) => {
            let secs = col
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Time32SecondArray>()?
                .value(row)
                .max(0) as u32;
            Some(format!(
                "{:02}:{:02}:{:02}",
                secs / 3600,
                (secs % 3600) / 60,
                secs % 60
            ))
        }
        _ => format_timestamp_utc(col, row),
    }
}

/// Renders a timestamp cell as `yyyy-MM-dd HH:mm:ss[.fraction]` (UTC); `None` for other
/// column types and null cells.
pub(crate) fn format_timestamp_utc(col: &ArrayRef, row: usize) -> Option<String> {
    let DataType::Timestamp(unit, _) = col.data_type() else {
        return None;
    };
    if col.is_null(row) {
        return None;
    }
    let (secs, nanos) = match unit {
        TimeUnit::Second => (
            col.as_any()
                .downcast_ref::<TimestampSecondArray>()?
                .value(row),
            0_i64,
        ),
        TimeUnit::Millisecond => {
            let v = col
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()?
                .value(row);
            (v.div_euclid(1_000), v.rem_euclid(1_000) * 1_000_000)
        }
        TimeUnit::Microsecond => {
            let v = col
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()?
                .value(row);
            (v.div_euclid(1_000_000), v.rem_euclid(1_000_000) * 1_000)
        }
        TimeUnit::Nanosecond => {
            let v = col
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()?
                .value(row);
            (v.div_euclid(1_000_000_000), v.rem_euclid(1_000_000_000))
        }
    };
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil date from days since 1970-01-01 (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let mut out = format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    );
    if nanos != 0 {
        let frac = format!("{nanos:09}");
        out.push('.');
        out.push_str(frac.trim_end_matches('0'));
    }
    Some(out)
}

fn value_to_plain_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn escape_csv_cell(raw: &str, sanitize: bool) -> String {
    let sanitized;
    let cell = if sanitize
        && matches!(
            raw.as_bytes().first(),
            Some(b'=') | Some(b'+') | Some(b'-') | Some(b'@')
        ) {
        sanitized = format!("'{raw}");
        sanitized.as_str()
    } else {
        raw
    };
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') || cell.contains('\r') {
        let mut out = String::with_capacity(cell.len() + 2);
        out.push('"');
        for ch in cell.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        cell.to_owned()
    }
}

fn yaml_scalar(v: &Value) -> String {
    match v {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            if s.is_empty()
                || s.contains('\n')
                || s.contains(':')
                || s.contains('#')
                || s.contains('"')
                || s.contains('\'')
                || s.starts_with(' ')
                || s.ends_with(' ')
                || matches!(s.as_str(), "true" | "false" | "null" | "~" | "yes" | "no")
            {
                let escaped = s
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"")
                    .replace('\n', "\\n");
                format!("\"{escaped}\"")
            } else {
                s.clone()
            }
        }
        other => other.to_string(),
    }
}

/// Serializes Arrow [`RecordBatch`]es into the requested [`OutputFormat`] using OpenSearch SQL
/// column type names.
///
/// Returns `(content_type, body)`.
#[must_use]
pub fn serialize_batches(
    batches: &[RecordBatch],
    format: OutputFormat,
    total: usize,
    cursor: Option<&str>,
) -> (String, String) {
    serialize_batches_inner(batches, format, total, cursor, false)
}

/// Serializes Arrow [`RecordBatch`]es into the requested [`OutputFormat`] using OpenSearch 3.10.1
/// PPL column type names (`string`, `int`, `bigint`, `timestamp`, ...).
///
/// Returns `(content_type, body)`.
#[must_use]
pub fn serialize_batches_ppl(
    batches: &[RecordBatch],
    format: OutputFormat,
    total: usize,
    cursor: Option<&str>,
) -> (String, String) {
    serialize_batches_inner(batches, format, total, cursor, true)
}

fn serialize_batches_inner(
    batches: &[RecordBatch],
    format: OutputFormat,
    total: usize,
    cursor: Option<&str>,
    is_ppl: bool,
) -> (String, String) {
    let (schema, rows) = extract_schema_and_rows_with_mode(batches, is_ppl);
    let size = rows.len();
    let reported_total = if cursor.is_some() { size } else { total };
    let content_type = format.content_type().to_owned();

    let body = match format {
        OutputFormat::Jdbc | OutputFormat::Json => {
            let schema_json: Vec<Value> = schema
                .iter()
                .map(|col| {
                    let mut entry = Map::new();
                    if let Some(alias) = &col.alias {
                        entry.insert("alias".to_owned(), Value::String(alias.clone()));
                    }
                    entry.insert("name".to_owned(), Value::String(col.name.clone()));
                    entry.insert("type".to_owned(), Value::String(col.ty.to_owned()));
                    Value::Object(entry)
                })
                .collect();
            let mut obj = Map::new();
            obj.insert("schema".to_owned(), Value::Array(schema_json));
            obj.insert(
                "datarows".to_owned(),
                Value::Array(rows.into_iter().map(Value::Array).collect()),
            );
            obj.insert("total".to_owned(), json!(reported_total));
            obj.insert("size".to_owned(), json!(size));
            if !is_ppl {
                obj.insert("status".to_owned(), json!(200));
            }
            if let Some(c) = cursor {
                obj.insert("cursor".to_owned(), Value::String(c.to_owned()));
            }
            Value::Object(obj).to_string()
        }
        OutputFormat::Csv { sanitize } => {
            let mut out = String::new();
            let mut wrote_line = false;
            if !schema.is_empty() {
                for (i, col) in schema.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&escape_csv_cell(&col.name, sanitize));
                }
                wrote_line = true;
            }
            for row in &rows {
                if wrote_line {
                    out.push('\n');
                }
                for (i, cell) in row.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let plain = value_to_plain_string(cell);
                    out.push_str(&escape_csv_cell(&plain, sanitize));
                }
                wrote_line = true;
            }
            out
        }
        OutputFormat::Raw => {
            let mut out = String::new();
            let mut wrote_line = false;
            if !schema.is_empty() {
                for (i, col) in schema.iter().enumerate() {
                    if i > 0 {
                        out.push('|');
                    }
                    out.push_str(&col.name);
                }
                wrote_line = true;
            }
            for row in &rows {
                if wrote_line {
                    out.push('\n');
                }
                for (i, cell) in row.iter().enumerate() {
                    if i > 0 {
                        out.push('|');
                    }
                    out.push_str(&value_to_plain_string(cell));
                }
                wrote_line = true;
            }
            out
        }
        OutputFormat::Yaml => {
            let mut out = String::from("schema:\n");
            for col in &schema {
                out.push_str("  - name: ");
                out.push_str(&yaml_scalar(&Value::String(col.name.clone())));
                out.push_str("\n    type: ");
                out.push_str(col.ty);
                out.push('\n');
            }
            out.push_str("datarows:\n");
            for row in &rows {
                out.push_str("  - [");
                for (i, cell) in row.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&yaml_scalar(cell));
                }
                out.push_str("]\n");
            }
            out.push_str(&format!(
                "total: {reported_total}\nsize: {size}\nstatus: 200\n"
            ));
            if let Some(c) = cursor {
                out.push_str("cursor: ");
                out.push_str(&yaml_scalar(&Value::String(c.to_owned())));
                out.push('\n');
            }
            out
        }
    };

    (content_type, body)
}

// ---------------------------------------------------------------------------------------------
// JDBC Cursor Pagination
// ---------------------------------------------------------------------------------------------

/// Error returned when looking up or advancing a JDBC cursor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CursorError {
    /// Cursor ID does not exist or has already been closed.
    NotFound(String),
    /// Cursor exceeded its `keep_alive` TTL.
    Expired(String),
}

impl std::fmt::Display for CursorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(id) => write!(f, "Cursor [{id}] not found or already closed"),
            Self::Expired(id) => write!(f, "Cursor [{id}] expired"),
        }
    }
}

impl std::error::Error for CursorError {}

struct CursorEntry {
    pages: Vec<RecordBatch>,
    next_page: usize,
    total_rows: usize,
    owner: ContextOwner,
    security_epoch: u64,
    expires_at: Instant,
    keep_alive: Duration,
    _reservation: Option<MemoryReservation>,
}

/// Thread-safe JDBC cursor pagination manager.
pub struct SqlCursorManager {
    cursors: RwLock<BTreeMap<String, CursorEntry>>,
}

impl Default for SqlCursorManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SqlCursorManager {
    /// Creates an empty [`SqlCursorManager`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            cursors: RwLock::new(BTreeMap::new()),
        }
    }

    /// Slices `batches` into `fetch_size`-row pages, returns the first page plus an optional
    /// opaque cursor token bound to `sec` if additional pages remain.
    pub fn create_cursor(
        &self,
        batches: Vec<RecordBatch>,
        fetch_size: usize,
        keep_alive: Duration,
        sec: &SecurityContext,
    ) -> (Option<String>, Vec<RecordBatch>, usize) {
        self.create_cursor_inner(batches, fetch_size, keep_alive, sec, None)
            .unwrap_or((None, Vec::new(), 0))
    }

    /// Like [`Self::create_cursor`], reserving memory for the remaining buffered pages against
    /// `breaker` ([`BreakerKind::Request`]) until the cursor is exhausted, closed, or expires.
    pub fn create_cursor_bounded(
        &self,
        batches: Vec<RecordBatch>,
        fetch_size: usize,
        keep_alive: Duration,
        sec: &SecurityContext,
        breaker: &CircuitBreakerRegistry,
    ) -> QuorixResult<(Option<String>, Vec<RecordBatch>, usize)> {
        self.create_cursor_inner(batches, fetch_size, keep_alive, sec, Some(breaker))
    }

    fn create_cursor_inner(
        &self,
        batches: Vec<RecordBatch>,
        fetch_size: usize,
        keep_alive: Duration,
        sec: &SecurityContext,
        breaker: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<(Option<String>, Vec<RecordBatch>, usize)> {
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if fetch_size == 0 || total_rows <= fetch_size {
            return Ok((None, batches, total_rows));
        }

        let pages = slice_batches_into_pages(&batches, fetch_size);
        let first_page = pages.first().cloned().into_iter().collect();
        if pages.len() <= 1 {
            return Ok((None, first_page, total_rows));
        }

        let reservation = match breaker {
            Some(b) => {
                let held_bytes: u64 = pages[1..]
                    .iter()
                    .map(|p| u64::try_from(p.get_array_memory_size()).unwrap_or(u64::MAX))
                    .fold(0u64, u64::saturating_add);
                Some(b.reserve(BreakerKind::Request, held_bytes)?)
            }
            None => None,
        };

        let mut rand_bytes = [0u8; 16];
        OsRng::new().fill_bytes(&mut rand_bytes);
        let mut hex = String::with_capacity(32);
        for b in rand_bytes {
            let _ = write!(&mut hex, "{b:02x}");
        }
        let cursor_id = format!("n:quorix-cursor-{hex}");
        let now = Instant::now();

        let mut map = self.cursors.write().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, e| e.expires_at > now);
        map.insert(
            cursor_id.clone(),
            CursorEntry {
                pages,
                next_page: 1,
                total_rows,
                owner: ContextOwner::from_security(sec),
                security_epoch: sec.security_epoch,
                expires_at: now + keep_alive,
                keep_alive,
                _reservation: reservation,
            },
        );
        Ok((Some(cursor_id), first_page, total_rows))
    }

    /// Advances an active cursor owned by `sec` and returns `(page_batches, next_cursor, total_rows)`.
    /// A caller that does not match the creator's user, tenant, and security epoch receives the
    /// same error as an unknown id, without advancing or extending the cursor.
    pub fn fetch_next(
        &self,
        cursor_id: &str,
        sec: &SecurityContext,
    ) -> Result<(Vec<RecordBatch>, Option<String>, usize), CursorError> {
        let now = Instant::now();
        let mut map = self.cursors.write().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = map.get_mut(cursor_id) else {
            return Err(CursorError::NotFound(cursor_id.to_owned()));
        };
        if !entry.owner.matches(sec) || entry.security_epoch != sec.security_epoch {
            return Err(CursorError::NotFound(cursor_id.to_owned()));
        }
        if entry.expires_at <= now {
            map.remove(cursor_id);
            return Err(CursorError::Expired(cursor_id.to_owned()));
        }

        let idx = entry.next_page;
        let total = entry.total_rows;
        let page = entry.pages.get(idx).cloned().into_iter().collect();
        entry.next_page += 1;
        entry.expires_at = now + entry.keep_alive;

        if entry.next_page >= entry.pages.len() {
            map.remove(cursor_id);
            Ok((page, None, total))
        } else {
            Ok((page, Some(cursor_id.to_owned()), total))
        }
    }

    /// Closes and removes a cursor owned by `sec`. Returns `false` for unknown or foreign ids.
    pub fn close_cursor(&self, cursor_id: &str, sec: &SecurityContext) -> bool {
        let mut map = self.cursors.write().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = map.get(cursor_id) else {
            return false;
        };
        if !entry.owner.matches(sec) || entry.security_epoch != sec.security_epoch {
            return false;
        }
        map.remove(cursor_id).is_some()
    }

    /// Returns the number of currently active (non-expired) cursors.
    #[must_use]
    pub fn active_count(&self) -> usize {
        let now = Instant::now();
        let mut map = self.cursors.write().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, e| e.expires_at > now);
        map.len()
    }
}

fn slice_batches_into_pages(batches: &[RecordBatch], page_size: usize) -> Vec<RecordBatch> {
    let Some(first) = batches.first() else {
        return Vec::new();
    };
    let schema = first.schema();
    let merged = if batches.len() == 1 {
        first.clone()
    } else {
        match datafusion::arrow::compute::concat_batches(&schema, batches) {
            Ok(b) => b,
            Err(_) => return batches.to_vec(),
        }
    };
    let mut pages = Vec::new();
    let mut offset = 0usize;
    let total = merged.num_rows();
    while offset < total {
        let len = page_size.min(total - offset);
        pages.push(merged.slice(offset, len));
        offset += len;
    }
    pages
}

// ---------------------------------------------------------------------------------------------
// OpenSearch `_explain` Translator
// ---------------------------------------------------------------------------------------------

/// Translates a SQL [`LogicalPlan`] (and optional DataFusion physical plan string) into an
/// OpenSearch-compatible `_explain` JSON document.
#[must_use]
pub fn explain_sql_plan(plan: &LogicalPlan, physical: Option<&str>) -> Value {
    let mut root = sql_node_to_json(plan);
    if let Some(phys) = physical
        && let Some(desc) = root.get_mut("description").and_then(Value::as_object_mut)
    {
        desc.insert("physicalPlan".to_owned(), Value::String(phys.to_owned()));
    }
    json!({ "root": root })
}

fn sql_node_to_json(plan: &LogicalPlan) -> Value {
    match plan {
        LogicalPlan::Scan {
            index_pattern,
            alias,
            required_fields,
        } => json!({
            "name": "TableScanOperator",
            "description": {
                "table": index_pattern,
                "alias": alias,
                "requiredFields": required_fields,
            },
            "children": []
        }),
        LogicalPlan::SubqueryScan { input, alias } => json!({
            "name": "SubqueryScanOperator",
            "description": { "alias": alias },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::EmptyRelation => json!({
            "name": "EmptyRelationOperator",
            "description": {},
            "children": []
        }),
        LogicalPlan::NestedUnnest {
            input,
            path,
            fields,
        } => json!({
            "name": "NestedOperator",
            "description": { "path": path, "fields": fields },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Filter { input, predicate } => json!({
            "name": "FilterOperator",
            "description": { "conditions": format!("{predicate:?}") },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Join {
            kind,
            left,
            right,
            on,
        } => json!({
            "name": "JoinOperator",
            "description": {
                "joinType": format!("{kind:?}"),
                "on": on.as_ref().map(|e| format!("{e:?}")),
            },
            "children": [sql_node_to_json(left), sql_node_to_json(right)]
        }),
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggs,
        } => json!({
            "name": "AggregateOperator",
            "description": {
                "groupByCount": group_by.len(),
                "aggCount": aggs.len(),
            },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Project {
            input,
            exprs,
            distinct,
        } => json!({
            "name": "ProjectOperator",
            "description": {
                "projectionCount": exprs.len(),
                "distinct": distinct,
            },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Sort { input, items } => json!({
            "name": "SortOperator",
            "description": { "sortKeyCount": items.len() },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Limit {
            input,
            limit,
            offset,
        } => json!({
            "name": "LimitOperator",
            "description": { "limit": limit, "offset": offset },
            "children": [sql_node_to_json(input)]
        }),
        LogicalPlan::Union { left, right, all } => json!({
            "name": "UnionOperator",
            "description": { "all": all },
            "children": [sql_node_to_json(left), sql_node_to_json(right)]
        }),
        LogicalPlan::ShowTables { pattern } => json!({
            "name": "ShowTablesOperator",
            "description": { "pattern": pattern },
            "children": []
        }),
        LogicalPlan::DescribeTables { pattern } => json!({
            "name": "DescribeTablesOperator",
            "description": { "pattern": pattern },
            "children": []
        }),
        LogicalPlan::Explain(inner) => json!({
            "name": "ExplainOperator",
            "description": {},
            "children": [sql_node_to_json(inner)]
        }),
    }
}

/// Translates a PPL [`PplLogicalPlan`] (and optional DataFusion physical plan string) into an
/// OpenSearch-compatible `_explain` JSON document.
#[must_use]
pub fn explain_ppl_plan(plan: &PplLogicalPlan, physical: Option<&str>) -> Value {
    let mut root = ppl_node_to_json(plan);
    if let Some(phys) = physical
        && let Some(desc) = root.get_mut("description").and_then(Value::as_object_mut)
    {
        desc.insert("physicalPlan".to_owned(), Value::String(phys.to_owned()));
    }
    json!({ "root": root })
}

fn ppl_node_to_json(plan: &PplLogicalPlan) -> Value {
    match plan {
        PplLogicalPlan::Scan {
            index_pattern,
            required_fields,
            ..
        } => json!({
            "name": "OpenSearchIndexScan",
            "description": {
                "table": index_pattern,
                "requiredFields": required_fields.iter().collect::<Vec<_>>(),
            },
            "children": []
        }),
        PplLogicalPlan::Filter {
            input, predicate, ..
        } => json!({
            "name": "FilterOperator",
            "description": { "conditions": format!("{predicate:?}") },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Project {
            input,
            include,
            fields,
        } => json!({
            "name": "ProjectOperator",
            "description": { "include": include, "fields": fields },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Rename { input, mappings } => json!({
            "name": "RenameOperator",
            "description": { "mappings": mappings },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Eval {
            input, assignments, ..
        } => json!({
            "name": "EvalOperator",
            "description": { "assignmentCount": assignments.len() },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Stats {
            input, aggs, by, ..
        } => json!({
            "name": "AggregateOperator",
            "description": { "aggCount": aggs.len(), "groupByCount": by.len() },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::EventStats {
            input, aggs, by, ..
        } => json!({
            "name": "EventStatsOperator",
            "description": { "aggCount": aggs.len(), "groupByCount": by.len() },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::StreamStats {
            input,
            current,
            window,
            global,
            ..
        } => json!({
            "name": "StreamStatsOperator",
            "description": { "current": current, "window": window, "global": global },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Sort { input, limit, keys } => json!({
            "name": "SortOperator",
            "description": { "limit": limit, "sortKeyCount": keys.len() },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Head { input, limit, from } => json!({
            "name": "LimitOperator",
            "description": { "limit": limit, "from": from },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Top {
            input,
            limit,
            fields,
            by,
        } => json!({
            "name": "TopOperator",
            "description": { "limit": limit, "fields": fields, "by": by },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Rare {
            input,
            limit,
            fields,
            by,
        } => json!({
            "name": "RareOperator",
            "description": { "limit": limit, "fields": fields, "by": by },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Dedup {
            input,
            count,
            fields,
            keep_empty,
            consecutive,
        } => json!({
            "name": "DedupeOperator",
            "description": {
                "count": count,
                "fields": fields,
                "keepEmpty": keep_empty,
                "consecutive": consecutive,
            },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::FillNull { input, .. } => json!({
            "name": "FillNullOperator",
            "description": {},
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Parse {
            input,
            field,
            pattern,
        } => json!({
            "name": "ParseOperator",
            "description": { "field": field, "pattern": pattern },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Grok {
            input,
            field,
            pattern,
        } => json!({
            "name": "GrokOperator",
            "description": { "field": field, "pattern": pattern },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Rex {
            input,
            field,
            pattern,
            ..
        } => json!({
            "name": "RexOperator",
            "description": { "field": field, "pattern": pattern },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Patterns { input, field, .. } => json!({
            "name": "PatternsOperator",
            "description": { "field": field },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Spath {
            input,
            input_field,
            output_field,
            path,
            ..
        } => json!({
            "name": "SpathOperator",
            "description": {
                "inputField": input_field,
                "outputField": output_field,
                "path": path,
            },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::MvExpand {
            input,
            field,
            limit,
            ..
        } => json!({
            "name": "MvExpandOperator",
            "description": { "field": field, "limit": limit },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Join {
            left,
            right,
            join_type,
            ..
        } => json!({
            "name": "JoinOperator",
            "description": { "joinType": format!("{join_type:?}") },
            "children": [ppl_node_to_json(left), ppl_node_to_json(right)]
        }),
        PplLogicalPlan::Append { left, right } => json!({
            "name": "AppendOperator",
            "description": {},
            "children": [ppl_node_to_json(left), ppl_node_to_json(right)]
        }),
        PplLogicalPlan::Lookup {
            input,
            table,
            join_field,
            ..
        } => json!({
            "name": "LookupOperator",
            "description": { "table": table, "joinField": join_field },
            "children": [ppl_node_to_json(input)]
        }),
        PplLogicalPlan::Describe { index_pattern } => json!({
            "name": "DescribeOperator",
            "description": { "table": index_pattern },
            "children": []
        }),
        PplLogicalPlan::Explain { plan } => json!({
            "name": "ExplainOperator",
            "description": {},
            "children": [ppl_node_to_json(plan)]
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Query Datasources CRUD Store
// ---------------------------------------------------------------------------------------------

/// Property names that end with one of these hold credentials: no answer and no log shows them.
const CONFIDENTIAL_PROPERTY_SUFFIXES: [&str; 4] = [
    "auth.username",
    "auth.password",
    "auth.access_key",
    "auth.secret_key",
];

/// The properties of a datasource without its credentials.
fn without_credentials(properties: &Value) -> Value {
    match properties {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(key, _)| {
                    !CONFIDENTIAL_PROPERTY_SUFFIXES
                        .iter()
                        .any(|suffix| key.ends_with(suffix))
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Stored query datasource definition (`/_plugins/_query/_datasources`).
#[derive(Clone)]
pub struct DatasourceRecord {
    /// Datasource name (unique key).
    pub name: String,
    /// Connector type (e.g., `PROMETHEUS`, `S3GLUE`, `OPENSEARCH`).
    pub connector: String,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Optional list of allowed roles.
    pub allowed_roles: Vec<String>,
    /// Raw connector properties object.
    pub properties: Value,
    /// Lifecycle status (`ACTIVE` / `DISABLED`).
    pub status: String,
}

impl std::fmt::Debug for DatasourceRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatasourceRecord")
            .field("name", &self.name)
            .field("connector", &self.connector)
            .field("status", &self.status)
            .field("properties", &without_credentials(&self.properties))
            .finish_non_exhaustive()
    }
}

impl DatasourceRecord {
    /// Serializes this record the way an answer shows it: without credentials.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "connector": self.connector,
            "description": self.description,
            "allowedRoles": self.allowed_roles,
            "properties": without_credentials(&self.properties),
            "status": self.status,
        })
    }

    /// Serializes this record with everything, credentials included, for the stored state.
    #[must_use]
    pub fn to_stored_json(&self) -> Value {
        json!({
            "name": self.name,
            "connector": self.connector,
            "description": self.description,
            "allowedRoles": self.allowed_roles,
            "properties": self.properties,
            "status": self.status,
        })
    }
}

/// Thread-safe CRUD store for `/_plugins/_query/_datasources`.
pub struct DatasourceStore {
    items: RwLock<BTreeMap<String, DatasourceRecord>>,
}

impl Default for DatasourceStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DatasourceStore {
    /// Creates an empty [`DatasourceStore`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            items: RwLock::new(BTreeMap::new()),
        }
    }

    /// Creates a new datasource. Fails if a datasource with the same name already exists.
    pub fn create(&self, record: DatasourceRecord) -> Result<(), String> {
        let mut map = self.items.write().unwrap_or_else(|p| p.into_inner());
        if map.contains_key(&record.name) {
            return Err(format!("Datasource [{}] already exists", record.name));
        }
        map.insert(record.name.clone(), record);
        Ok(())
    }

    /// Stores `record`, replacing a datasource of the same name.
    pub fn upsert(&self, record: DatasourceRecord) {
        let mut map = self.items.write().unwrap_or_else(|p| p.into_inner());
        map.insert(record.name.clone(), record);
    }

    /// Lists all registered datasources in deterministic name order.
    #[must_use]
    pub fn list(&self) -> Vec<DatasourceRecord> {
        let map = self.items.read().unwrap_or_else(|p| p.into_inner());
        map.values().cloned().collect()
    }

    /// Retrieves a datasource by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<DatasourceRecord> {
        let map = self.items.read().unwrap_or_else(|p| p.into_inner());
        map.get(name).cloned()
    }

    /// Updates an existing datasource. Fails if it does not exist.
    pub fn update(&self, record: DatasourceRecord) -> Result<(), String> {
        let mut map = self.items.write().unwrap_or_else(|p| p.into_inner());
        if !map.contains_key(&record.name) {
            return Err(format!("Datasource [{}] does not exist", record.name));
        }
        map.insert(record.name.clone(), record);
        Ok(())
    }

    /// Deletes a datasource by name. Returns `true` if removed.
    pub fn delete(&self, name: &str) -> bool {
        let mut map = self.items.write().unwrap_or_else(|p| p.into_inner());
        map.remove(name).is_some()
    }
}

// ---------------------------------------------------------------------------------------------
// Stats, Settings & Unified Service State
// ---------------------------------------------------------------------------------------------

/// Atomic execution counters for SQL or PPL queries.
#[derive(Debug, Default)]
pub struct QueryEngineStats {
    total_queries: AtomicU64,
    failed_queries: AtomicU64,
    total_latency_us: AtomicU64,
}

impl QueryEngineStats {
    /// Records one completed query execution.
    pub fn record(&self, latency: Duration, succeeded: bool) {
        self.total_queries.fetch_add(1, Ordering::Relaxed);
        if !succeeded {
            self.failed_queries.fetch_add(1, Ordering::Relaxed);
        }
        self.total_latency_us
            .fetch_add(latency.as_micros() as u64, Ordering::Relaxed);
    }

    /// Returns a JSON snapshot compatible with `/_plugins/_sql/stats` and `/_plugins/_ppl/stats`.
    #[must_use]
    pub fn snapshot_json(&self, active_cursors: usize) -> Value {
        let total = self.total_queries.load(Ordering::Relaxed);
        let failed = self.failed_queries.load(Ordering::Relaxed);
        let latency_us = self.total_latency_us.load(Ordering::Relaxed);
        let avg_latency_ms = if total == 0 {
            0.0
        } else {
            (latency_us as f64 / total as f64) / 1000.0
        };
        json!({
            "total_queries": total,
            "failed_queries": failed,
            "active_cursors": active_cursors,
            "avg_latency_ms": avg_latency_ms,
        })
    }
}

/// Dynamic settings for SQL and PPL engines.
#[derive(Debug, Clone)]
pub struct SqlPplSettings {
    /// `plugins.sql.enabled`.
    pub sql_enabled: bool,
    /// `plugins.ppl.enabled`.
    pub ppl_enabled: bool,
    /// `plugins.query.size_limit`.
    pub query_size_limit: usize,
    /// `plugins.sql.cursor.keep_alive` in seconds.
    pub cursor_keep_alive_secs: u64,
}

impl Default for SqlPplSettings {
    fn default() -> Self {
        Self {
            sql_enabled: true,
            ppl_enabled: true,
            query_size_limit: 200,
            cursor_keep_alive_secs: 60,
        }
    }
}

impl SqlPplSettings {
    /// Returns the cursor keep-alive as a [`Duration`].
    #[must_use]
    pub const fn cursor_keep_alive(&self) -> Duration {
        Duration::from_secs(self.cursor_keep_alive_secs)
    }

    /// Applies settings updates from a JSON body (supports `persistent` / `transient` wrappers
    /// as well as flat key-value objects).
    pub fn apply_json(&mut self, body: &Value) {
        let mut apply_map = |map: &Map<String, Value>| {
            if let Some(v) = map.get("plugins.sql.enabled").and_then(Value::as_bool) {
                self.sql_enabled = v;
            }
            if let Some(v) = map.get("plugins.ppl.enabled").and_then(Value::as_bool) {
                self.ppl_enabled = v;
            }
            if let Some(v) = map.get("plugins.query.size_limit").and_then(Value::as_u64) {
                self.query_size_limit = v.max(1) as usize;
            }
            if let Some(v) = map.get("plugins.sql.cursor.keep_alive") {
                if let Some(secs) = v.as_u64() {
                    self.cursor_keep_alive_secs = secs.max(1);
                } else if let Some(s) = v.as_str()
                    && let Some(secs) = parse_keep_alive_secs(s)
                {
                    self.cursor_keep_alive_secs = secs.max(1);
                }
            }
        };

        if let Some(obj) = body.as_object() {
            apply_map(obj);
            if let Some(p) = obj.get("persistent").and_then(Value::as_object) {
                apply_map(p);
            }
            if let Some(t) = obj.get("transient").and_then(Value::as_object) {
                apply_map(t);
            }
        }
    }

    /// Serializes current settings to JSON.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "plugins.sql.enabled": self.sql_enabled,
            "plugins.ppl.enabled": self.ppl_enabled,
            "plugins.query.size_limit": self.query_size_limit,
            "plugins.sql.cursor.keep_alive": format!("{}s", self.cursor_keep_alive_secs),
        })
    }
}

fn parse_keep_alive_secs(s: &str) -> Option<u64> {
    let trimmed = s.trim().to_ascii_lowercase();
    if let Some(v) = trimmed.strip_suffix("ms") {
        v.trim().parse::<u64>().ok().map(|ms| (ms / 1000).max(1))
    } else if let Some(v) = trimmed.strip_suffix('s') {
        v.trim().parse::<u64>().ok()
    } else if let Some(v) = trimmed.strip_suffix('m') {
        v.trim().parse::<u64>().ok().map(|m| m * 60)
    } else if let Some(v) = trimmed.strip_suffix('h') {
        v.trim().parse::<u64>().ok().map(|h| h * 3600)
    } else {
        trimmed.parse::<u64>().ok()
    }
}

/// Shared runtime state backing SQL, PPL, and query datasource HTTP endpoints.
pub struct SqlPplService {
    /// Active JDBC cursor manager.
    pub cursors: Arc<SqlCursorManager>,
    /// Query datasource CRUD store.
    pub datasources: Arc<DatasourceStore>,
    /// SQL engine execution statistics.
    pub sql_stats: Arc<QueryEngineStats>,
    /// PPL engine execution statistics.
    pub ppl_stats: Arc<QueryEngineStats>,
    /// Dynamic SQL/PPL settings.
    pub settings: RwLock<SqlPplSettings>,
}

impl Default for SqlPplService {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SqlPplService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqlPplService")
            .field("active_cursors", &self.cursors.active_count())
            .finish_non_exhaustive()
    }
}

impl SqlPplService {
    /// Creates a new [`SqlPplService`] with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cursors: Arc::new(SqlCursorManager::new()),
            datasources: Arc::new(DatasourceStore::new()),
            sql_stats: Arc::new(QueryEngineStats::default()),
            ppl_stats: Arc::new(QueryEngineStats::default()),
            settings: RwLock::new(SqlPplSettings::default()),
        }
    }

    /// Returns a cloned snapshot of current [`SqlPplSettings`].
    #[must_use]
    pub fn settings(&self) -> SqlPplSettings {
        self.settings
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns a cloned snapshot with `body` applied, without mutating live settings.
    #[must_use]
    pub fn prepare_settings(&self, body: &Value) -> SqlPplSettings {
        let mut next = self.settings();
        next.apply_json(body);
        next
    }

    /// Atomically replaces all dynamic settings under a single write lock.
    pub fn replace_settings(&self, next: SqlPplSettings) {
        let mut guard = self.settings.write().unwrap_or_else(|p| p.into_inner());
        *guard = next;
    }

    /// Updates dynamic settings from a JSON payload and returns the updated snapshot.
    #[must_use]
    pub fn update_settings(&self, body: &Value) -> SqlPplSettings {
        let mut guard = self.settings.write().unwrap_or_else(|p| p.into_inner());
        guard.apply_json(body);
        guard.clone()
    }

    /// Restores dynamic settings to their built-in defaults.
    pub fn reset_settings(&self) {
        let mut guard = self.settings.write().unwrap_or_else(|p| p.into_inner());
        *guard = SqlPplSettings::default();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn a_datasource_answer_and_debug_text_show_no_credentials() {
        let record = DatasourceRecord {
            name: "prom".to_owned(),
            connector: "PROMETHEUS".to_owned(),
            description: None,
            allowed_roles: Vec::new(),
            properties: json!({
                "prometheus.uri": "http://example.invalid",
                "prometheus.auth.username": "user-secret",
                "prometheus.auth.password": "pw-secret",
                "glue.auth.secret_key": "key-secret"
            }),
            status: "ACTIVE".to_owned(),
        };
        let shown = record.to_json().to_string();
        let debug = format!("{record:?}");
        for text in [shown, debug] {
            assert!(text.contains("prometheus.uri"));
            assert!(!text.contains("secret"));
        }
        // The stored form keeps them, so that a restart and the other nodes get them.
        assert!(record.to_stored_json().to_string().contains("pw-secret"));
        let store = DatasourceStore::new();
        store.upsert(record.clone());
        store.upsert(record);
        assert_eq!(store.list().len(), 1);
    }

    fn sample_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("host", DataType::Utf8, false),
            Field::new("status", DataType::Int64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["=SUM(A1)", "web-1", "web-2"])),
                Arc::new(Int64Array::from(vec![200, 404, 500])),
            ],
        )
        .expect("sample batch")
    }

    #[test]
    fn csv_sanitizes_formulas_by_default() {
        let batch = sample_batch();
        let (ct, body) = serialize_batches(&[batch], OutputFormat::Csv { sanitize: true }, 3, None);
        assert!(ct.starts_with("text/csv"));
        assert!(body.contains("'=SUM(A1),200"));
    }

    #[test]
    fn jdbc_cursor_paginates_and_closes() {
        let mgr = SqlCursorManager::new();
        let sec = SecurityContext::unrestricted();
        let (cursor, page1, total) =
            mgr.create_cursor(vec![sample_batch()], 2, Duration::from_secs(86_400), &sec);
        assert_eq!(total, 3);
        assert_eq!(page1[0].num_rows(), 2);
        let cursor = cursor.expect("expected cursor");
        assert!(cursor.starts_with("n:quorix-cursor-"));
        assert_eq!(cursor.len(), "n:quorix-cursor-".len() + 32);
        let (page2, next, _) = mgr.fetch_next(&cursor, &sec).expect("page 2");
        assert_eq!(page2[0].num_rows(), 1);
        assert!(next.is_none());
        assert_eq!(mgr.active_count(), 0);
        assert!(matches!(
            mgr.fetch_next(&cursor, &sec),
            Err(CursorError::NotFound(_))
        ));
    }

    #[test]
    fn jdbc_cursor_rejects_foreign_user_tenant_and_epoch() {
        use quorix_common::{Principal, Tenant};

        let mgr = SqlCursorManager::new();
        let alice = SecurityContext::new(Principal::new("alice"), Tenant::Global, 1);
        let bob = SecurityContext::new(Principal::new("bob"), Tenant::Global, 1);
        let alice_other_tenant = SecurityContext::new(
            Principal::new("alice"),
            Tenant::Custom("team-b".to_owned()),
            1,
        );
        let alice_new_epoch = SecurityContext::new(Principal::new("alice"), Tenant::Global, 2);

        let (cursor, _, _) =
            mgr.create_cursor(vec![sample_batch()], 1, Duration::from_secs(60), &alice);
        let cursor = cursor.expect("cursor");
        let (cursor2, _, _) =
            mgr.create_cursor(vec![sample_batch()], 1, Duration::from_secs(60), &alice);
        assert_ne!(cursor, cursor2.expect("cursor2"));

        let missing = mgr.fetch_next("n:quorix-cursor-00000000000000000000000000000000", &bob);
        let missing_msg = missing.expect_err("missing").to_string();
        for foreign in [&bob, &alice_other_tenant, &alice_new_epoch] {
            let err = mgr.fetch_next(&cursor, foreign).expect_err("foreign fetch");
            assert!(matches!(err, CursorError::NotFound(ref id) if id == &cursor));
            assert!(missing_msg.contains("not found or already closed"));
            assert!(!mgr.close_cursor(&cursor, foreign));
        }

        // Foreign calls must not advance or remove Alice's cursor.
        let (page2, next, _) = mgr.fetch_next(&cursor, &alice).expect("alice page 2");
        assert_eq!(page2[0].num_rows(), 1);
        assert!(next.is_some());
        assert!(mgr.close_cursor(&cursor, &alice));
    }

    #[test]
    fn raw_and_yaml_formats_render_cleanly() {
        let batch = sample_batch();
        let (raw_ct, raw_body) =
            serialize_batches(std::slice::from_ref(&batch), OutputFormat::Raw, 3, None);
        assert!(raw_ct.starts_with("text/plain"));
        assert!(raw_body.starts_with("host|status\n"));

        let (yaml_ct, yaml_body) = serialize_batches(&[batch], OutputFormat::Yaml, 3, None);
        assert!(yaml_ct.starts_with("text/yaml"));
        assert!(yaml_body.contains("schema:"));
        assert!(yaml_body.contains("total: 3"));
    }
}
