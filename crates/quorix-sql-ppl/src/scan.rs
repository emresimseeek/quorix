//! DataFusion `TableProvider` and `ExecutionPlan` (`QuorixScanExec`) backed by
//! immutable `.qseg` [`SegmentReader`] instances with fail-closed [`SecurityContext`]
//! enforcement.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use datafusion::arrow::array::{
    ArrayRef, BooleanBuilder, DictionaryArray, Float32Builder, Float64Builder, Int64Builder,
    ListArray, StringBuilder, StructArray, TimestampMillisecondBuilder, UInt32Builder,
    new_null_array,
};
use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
use datafusion::arrow::datatypes::{
    DataType, Field, Fields, Schema, SchemaRef, TimeUnit, UInt32Type,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result as DfResult, ScalarValue, Statistics};
use datafusion::datasource::TableType;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::memory::MemoryStream;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use quorix_common::{InternalSystemPrivilege, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, ExistsQuery, Query, QueryExecOptions, RangeBound, RangeQuery,
    RangeValue, TermQuery, TermValue, TermsQuery, execute_query_on_segment,
};

/// Virtual relevance score column exposed on every `QuorixTableProvider` schema.
pub const SCORE_COLUMN_NAME: &str = "_score";

/// Virtual source index metadata column exposed when a SQL/PPL query references `_index`.
pub const INDEX_COLUMN_NAME: &str = "_index";

/// Arrow field metadata key recording the original OpenSearch/Quorix mapping type.
pub const FIELD_TYPE_METADATA_KEY: &str = "quorix.field_type";

/// Arrow field metadata key set to `"1"` when merged member indices disagree on a field's
/// mapping or Arrow type, disabling filter pushdown on that field so DataFusion evaluates the
/// exact predicate after casting.
pub const FIELD_MIXED_METADATA_KEY: &str = "quorix.field_mixed";

/// Arrow field metadata key carrying the 400 error message for a structural type conflict
/// (e.g., `geo_point` or `List` vs a scalar). Kept in the schema so `SHOW`/`DESCRIBE` and queries
/// that do not project or filter the column succeed, and raised lazily when the column is used.
pub const FIELD_CONFLICT_METADATA_KEY: &str = "quorix.field_conflict";

/// Arrow field metadata key set to `"0"` when every discovered segment records the field as
/// single-valued, or `"1"` when any segment records it as multi-valued (or lacks field info).
pub const FIELD_MULTI_VALUED_METADATA_KEY: &str = "quorix.multi_valued";

/// Internal marker field attached to root documents in nested Block-Join segments.
const QUORIX_ROOT_FIELD: &str = "_quorix_root";

/// Default batch size (rows) emitted per Arrow [`RecordBatch`] during scan.
const DEFAULT_BATCH_SIZE: usize = 1024;

/// Maps an OpenSearch/Quorix `.qseg` field type name to its default scalar Arrow [`DataType`].
///
/// Keyword and text fields map to zero-copy `Dictionary<UInt32, Utf8>` built directly from
/// sorted keyword Doc Values ordinals.
#[must_use]
pub fn field_type_to_arrow(field_type: &str) -> DataType {
    match field_type {
        "long" | "i64" | "integer" | "int" | "short" | "byte" | "unsigned_long" => DataType::Int64,
        "double" | "f64" | "float" | "half_float" | "scaled_float" => DataType::Float64,
        "boolean" | "bool" => DataType::Boolean,
        "date" | "timestamp" | "date_nanos" => {
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))
        }
        "geo_point" => DataType::Struct(geo_point_fields()),
        "keyword" | "constant_keyword" | "text" | "wildcard" | "match_only_text" => {
            keyword_dictionary_type()
        }
        _ => keyword_dictionary_type(),
    }
}

/// Canonical `Dictionary<UInt32, Utf8>` Arrow type used for keyword and text Doc Values.
#[must_use]
pub fn keyword_dictionary_type() -> DataType {
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8))
}

/// Arrow struct field list for `geo_point` columns (`{lat, lon}`).
fn geo_point_fields() -> Fields {
    Fields::from(vec![
        Field::new("lat", DataType::Float64, true),
        Field::new("lon", DataType::Float64, true),
    ])
}

/// Resolves an Arrow [`DataType`] from a segment `ColumnKind` when `FieldInfoEntry.field_type`
/// is unavailable or generic.
#[must_use]
fn column_kind_to_arrow(kind: ColumnKind) -> DataType {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::NumericU64 => DataType::Int64,
        ColumnKind::NumericF64 => DataType::Float64,
        ColumnKind::DateMillis => DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
        ColumnKind::Boolean => DataType::Boolean,
        ColumnKind::SortedKeyword => keyword_dictionary_type(),
    }
}

/// Wraps `base_type` in `List<item: base_type>` when `field_name` is explicitly demanded by a
/// multi-value operator (`mvindex`, `mvjoin`, `mvexpand`, `spath`, `ARRAY`, `nested(...)`).
fn maybe_wrap_list(
    field_name: &str,
    base_type: DataType,
    multi_value_fields: &BTreeSet<String>,
) -> DataType {
    if multi_value_fields.contains(field_name) {
        DataType::List(Arc::new(Field::new("item", base_type, true)))
    } else {
        base_type
    }
}

/// Discovers the FLS-scoped Arrow schema across `segments`, honoring `multi_value_fields`.
///
/// Ordinary fields default to scalar Arrow types (even if stored multi-valued in `.qseg`).
/// Only columns explicitly present in `multi_value_fields` are wrapped in `DataType::List<T>`.
/// Virtual `_score: Float32` is always appended as a nullable column.
#[must_use]
pub fn discover_schema(
    segments: &[Arc<dyn SegmentReader>],
    security: &SecurityContext,
    multi_value_fields: &BTreeSet<String>,
) -> SchemaRef {
    let mut fields_map: BTreeMap<String, (DataType, Option<String>, bool)> = BTreeMap::new();

    for seg in segments {
        for name in seg.scoped_field_names(security) {
            if !security.is_field_allowed(&name)
                || name == SCORE_COLUMN_NAME
                || name == INDEX_COLUMN_NAME
                || name == QUORIX_ROOT_FIELD
            {
                continue;
            }
            let Some(fid) = seg.field_id_by_name(&name, security) else {
                continue;
            };
            let info = seg.field_info(fid, security);
            let seg_multi = info.as_ref().is_none_or(|i| i.multi_valued);
            if let Some((_, _, multi)) = fields_map.get_mut(&name) {
                *multi = *multi || seg_multi;
                continue;
            }
            let (base_type, orig_type) = if let Some(info) = info {
                (
                    field_type_to_arrow(&info.field_type),
                    Some(info.field_type.clone()),
                )
            } else if let Some(dv) = seg.doc_values(fid, security) {
                (column_kind_to_arrow(dv.column_kind()), None)
            } else {
                (keyword_dictionary_type(), None)
            };
            let dt = maybe_wrap_list(&name, base_type, multi_value_fields);
            fields_map.insert(name, (dt, orig_type, seg_multi));
        }
    }

    let names: Vec<String> = fields_map.keys().cloned().collect();
    let mut arrow_fields: Vec<Field> = Vec::with_capacity(names.len() + 1);
    for name in crate::field_order::tree_order(&names) {
        let Some((dt, orig_type, multi_valued)) = fields_map.remove(&name) else {
            continue;
        };
        let mut meta = std::collections::HashMap::with_capacity(2);
        if let Some(ft) = orig_type {
            meta.insert(FIELD_TYPE_METADATA_KEY.to_owned(), ft);
        }
        meta.insert(
            FIELD_MULTI_VALUED_METADATA_KEY.to_owned(),
            if multi_valued { "1" } else { "0" }.to_owned(),
        );
        let field = Field::new(name, dt, true).with_metadata(meta);
        arrow_fields.push(field);
    }
    arrow_fields.push(Field::new(SCORE_COLUMN_NAME, DataType::Float32, true));

    Arc::new(Schema::new(arrow_fields))
}

/// One concrete local index belonging to a multi-index table scan.
///
/// Each member keeps its own [`SecurityContext`] (DLS/FLS/masking) and `base_query`
/// (e.g. alias filter) so rules from one index never leak into another.
#[derive(Clone)]
pub struct LocalIndexMember {
    /// Concrete index name exposed via `_index`.
    pub index_name: String,
    /// Immutable local `.qseg` segments for this index.
    pub segments: Vec<Arc<dyn SegmentReader>>,
    /// Per-index security context (DLS/FLS/masking).
    pub security: SecurityContext,
    /// Optional per-index base query (e.g. alias filter or pushed full-text query).
    pub base_query: Option<Query>,
    /// Analyzer registry used when running `base_query` / pushed filters on this index.
    pub analyzers: Arc<AnalyzerRegistry>,
    /// Optional mapping-merged schema so mapped fields with no indexed values remain present.
    pub schema: Option<SchemaRef>,
}

/// Pure, commutative, and associative merge of two definitions of the same field from different
/// indices.
///
/// Rules:
/// - Structural conflicts ([`FIELD_CONFLICT_METADATA_KEY`]) are absorbing (top element).
/// - `Null` is the identity element.
/// - Integer types widen to the widest integer type; integer + float widens to `Float64`.
/// - Float types widen to `Float64` when mixed (`scaled_float` mixed with `float`/`half_float`
///   promotes to `double`).
/// - Date types widen to the finer time unit (`date` + `date_nanos` -> `Timestamp(Nanosecond, UTC)`
///   with `quorix.field_type = "date_nanos"`).
/// - String-like types (`keyword`, `constant_keyword`, `wildcard`, `match_only_text`, `text`,
///   plain or dictionary-encoded UTF-8) unify to one string type (`Dictionary<UInt32, Utf8>` when
///   both sides use it, otherwise `Utf8`).
/// - Two different scalar families (string, numeric, boolean, date, ip) widen to `Utf8` with
///   `quorix.field_type = "keyword"` and `quorix.field_mixed = "1"`; each member is cast directly
///   from its own original type to `Utf8` so text values never depend on merge order.
/// - `List<T>` merges item types recursively.
/// - Structural conflicts (e.g. `geo_point`, struct, or `List` vs scalar) stay in the schema with
///   `DataType::Null` and [`FIELD_CONFLICT_METADATA_KEY`] so queries that do not project or filter
///   the column succeed, and raise `400` lazily when the column is used.
pub fn merge_field_types(
    field_name: &str,
    left_index: &str,
    left: &Field,
    right_index: &str,
    right: &Field,
) -> QuorixResult<Field> {
    let nullable = left.is_nullable() || right.is_nullable();
    if left.metadata().contains_key(FIELD_CONFLICT_METADATA_KEY)
        || right.metadata().contains_key(FIELD_CONFLICT_METADATA_KEY)
    {
        return Ok(make_conflict_field(
            field_name,
            left_index,
            left,
            right_index,
            right,
            nullable,
        ));
    }
    if matches!(left.data_type(), DataType::Null) {
        return Ok(right.clone());
    }
    if matches!(right.data_type(), DataType::Null) {
        return Ok(left.clone());
    }

    let mixed_in = is_field_mixed(left) || is_field_mixed(right);
    let merged_mv = match (
        left.metadata().get(FIELD_MULTI_VALUED_METADATA_KEY),
        right.metadata().get(FIELD_MULTI_VALUED_METADATA_KEY),
    ) {
        (Some(a), Some(b)) if a == "0" && b == "0" => Some("0"),
        (Some(a), _) if a == "1" => Some("1"),
        (_, Some(b)) if b == "1" => Some("1"),
        _ => None,
    };

    if let (DataType::List(li), DataType::List(ri)) = (left.data_type(), right.data_type()) {
        let merged_item = merge_field_types(
            field_name,
            left_index,
            li.as_ref(),
            right_index,
            ri.as_ref(),
        )?;
        if let Some(reason) = merged_item.metadata().get(FIELD_CONFLICT_METADATA_KEY) {
            let mut meta = std::collections::HashMap::with_capacity(2);
            meta.insert(FIELD_CONFLICT_METADATA_KEY.to_owned(), reason.clone());
            meta.insert(FIELD_MIXED_METADATA_KEY.to_owned(), "1".to_owned());
            return Ok(Field::new(field_name, DataType::Null, nullable).with_metadata(meta));
        }
        let mut meta = std::collections::HashMap::new();
        if let Some(ft) = merged_item.metadata().get(FIELD_TYPE_METADATA_KEY) {
            meta.insert(FIELD_TYPE_METADATA_KEY.to_owned(), ft.clone());
        }
        if mixed_in || is_field_mixed(&merged_item) || left.data_type() != right.data_type() {
            meta.insert(FIELD_MIXED_METADATA_KEY.to_owned(), "1".to_owned());
        }
        if let Some(mv) = merged_mv {
            meta.insert(FIELD_MULTI_VALUED_METADATA_KEY.to_owned(), mv.to_owned());
        }
        return Ok(
            Field::new(field_name, DataType::List(Arc::new(merged_item)), nullable)
                .with_metadata(meta),
        );
    }

    let lc = classify_field(left);
    let rc = classify_field(right);
    let (merged_dt, merged_ft, newly_mixed) = match (&lc, &rc) {
        (FieldClass::Int(a), FieldClass::Int(b)) => {
            let rank = (*a).max(*b);
            let dt = widest_int_arrow(left.data_type(), right.data_type())
                .unwrap_or_else(|| left.data_type().clone());
            let mixed = a != b || left.data_type() != right.data_type();
            (dt, Some(int_rank_name(rank)), mixed)
        }
        (FieldClass::Int(_), FieldClass::Float(_)) | (FieldClass::Float(_), FieldClass::Int(_)) => {
            (DataType::Float64, Some("double"), true)
        }
        (FieldClass::Float(a), FieldClass::Float(b)) => {
            if a == b && left.data_type() == right.data_type() {
                (left.data_type().clone(), Some(float_rank_name(*a)), false)
            } else {
                let rank = if (*a == 2 && *b != 2) || (*b == 2 && *a != 2) {
                    3
                } else {
                    (*a).max(*b)
                };
                (DataType::Float64, Some(float_rank_name(rank)), true)
            }
        }
        (
            FieldClass::Date {
                unit: u1,
                tz: tz1,
                nanos_mapping: n1,
            },
            FieldClass::Date {
                unit: u2,
                tz: tz2,
                nanos_mapping: n2,
            },
        ) => {
            if *n1 && *n2 && left.data_type() == right.data_type() {
                (left.data_type().clone(), Some("date_nanos"), false)
            } else if *n1 || *n2 {
                (
                    DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                    Some("date_nanos"),
                    true,
                )
            } else {
                let unit = if time_unit_rank(*u1) >= time_unit_rank(*u2) {
                    *u1
                } else {
                    *u2
                };
                let tz = if tz1 == tz2 {
                    tz1.clone()
                } else {
                    Some("UTC".into())
                };
                let mixed = u1 != u2 || left.data_type() != right.data_type();
                (DataType::Timestamp(unit, tz), Some("date"), mixed)
            }
        }
        (FieldClass::String(a), FieldClass::String(b)) => {
            let rank = match (a, b) {
                (Some(x), Some(y)) => Some((*x).max(*y)),
                (Some(x), None) | (None, Some(x)) => Some(*x),
                (None, None) => None,
            };
            let dt = if is_u32_utf8_dict(left.data_type()) && is_u32_utf8_dict(right.data_type()) {
                keyword_dictionary_type()
            } else {
                DataType::Utf8
            };
            let mixed = a != b || left.data_type() != right.data_type();
            (dt, rank.map(string_rank_name), mixed)
        }
        (FieldClass::Boolean, FieldClass::Boolean) => (DataType::Boolean, Some("boolean"), false),
        (FieldClass::GeoPoint, FieldClass::GeoPoint) => (
            DataType::Struct(geo_point_fields()),
            Some("geo_point"),
            false,
        ),
        (FieldClass::Ip, FieldClass::Ip) => (left.data_type().clone(), Some("ip"), false),
        (FieldClass::Other(a), FieldClass::Other(b))
            if a == b && left.data_type() == right.data_type() =>
        {
            (
                left.data_type().clone(),
                left.metadata()
                    .get(FIELD_TYPE_METADATA_KEY)
                    .map(String::as_str),
                false,
            )
        }
        // Two different scalar families unify to plain Utf8 (`keyword`, `mixed = 1`).
        _ if lc.is_scalar()
            && rc.is_scalar()
            && !matches!(left.data_type(), DataType::List(_))
            && !matches!(right.data_type(), DataType::List(_)) =>
        {
            (DataType::Utf8, Some("keyword"), true)
        }
        _ => {
            return Ok(make_conflict_field(
                field_name,
                left_index,
                left,
                right_index,
                right,
                nullable,
            ));
        }
    };

    let mut meta = std::collections::HashMap::new();
    if let Some(ft) = merged_ft {
        meta.insert(FIELD_TYPE_METADATA_KEY.to_owned(), ft.to_owned());
    }
    if mixed_in || newly_mixed {
        meta.insert(FIELD_MIXED_METADATA_KEY.to_owned(), "1".to_owned());
    }
    if let Some(mv) = merged_mv {
        meta.insert(FIELD_MULTI_VALUED_METADATA_KEY.to_owned(), mv.to_owned());
    }
    Ok(Field::new(field_name, merged_dt, nullable).with_metadata(meta))
}

fn make_conflict_field(
    field_name: &str,
    left_index: &str,
    left: &Field,
    right_index: &str,
    right: &Field,
    nullable: bool,
) -> Field {
    let reason = if let Some(existing) = left.metadata().get(FIELD_CONFLICT_METADATA_KEY) {
        existing.clone()
    } else if let Some(existing) = right.metadata().get(FIELD_CONFLICT_METADATA_KEY) {
        existing.clone()
    } else {
        let a = (left_index, field_type_label(left));
        let b = (right_index, field_type_label(right));
        let (first, second) = if a <= b { (a, b) } else { (b, a) };
        format!(
            "field [{field_name}] has incompatible types across indices: [{}] is [{}] and [{}] is [{}]",
            first.0, first.1, second.0, second.1
        )
    };
    let mut meta = std::collections::HashMap::with_capacity(2);
    meta.insert(FIELD_CONFLICT_METADATA_KEY.to_owned(), reason);
    meta.insert(FIELD_MIXED_METADATA_KEY.to_owned(), "1".to_owned());
    Field::new(field_name, DataType::Null, nullable).with_metadata(meta)
}

/// Returns `true` when casting a member column from `from` to the merged schema type `to` is
/// permitted by the same safe widening families as [`merge_field_types`].
///
/// Prevents Arrow's permissive string-to-number casts from hiding incompatible types sent by a
/// remote node.
#[must_use]
pub fn is_safe_member_cast(from: &DataType, to: &DataType) -> bool {
    if from == to || matches!(from, DataType::Null) {
        return true;
    }
    match (from, to) {
        (DataType::List(a), DataType::List(b)) => is_safe_member_cast(a.data_type(), b.data_type()),
        (a, b) if is_arrow_int(a) && is_arrow_int(b) => widest_int_arrow(a, b).as_ref() == Some(b),
        (a, DataType::Float64) if is_arrow_int(a) || is_arrow_float(a) => true,
        (a, b) if is_arrow_string(a) && is_arrow_string(b) => true,
        // Scalar families widen to plain string when mixed across indices.
        (a, b) if is_arrow_scalar(a) && is_arrow_string(b) => true,
        (DataType::Timestamp(u1, _), DataType::Timestamp(u2, _)) => {
            time_unit_rank(*u2) >= time_unit_rank(*u1)
        }
        _ => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldClass {
    Int(u8),
    Float(u8),
    Boolean,
    Date {
        unit: TimeUnit,
        tz: Option<Arc<str>>,
        nanos_mapping: bool,
    },
    String(Option<u8>),
    GeoPoint,
    Ip,
    Other(String),
}

impl FieldClass {
    const fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Int(_)
                | Self::Float(_)
                | Self::Boolean
                | Self::Date { .. }
                | Self::String(_)
                | Self::Ip
        )
    }
}

fn classify_field(field: &Field) -> FieldClass {
    let dt = field.data_type();
    if let Some(ft) = field.metadata().get(FIELD_TYPE_METADATA_KEY) {
        return match ft.as_str() {
            "byte" => FieldClass::Int(0),
            "short" => FieldClass::Int(1),
            "integer" | "int" => FieldClass::Int(2),
            "long" | "i64" => FieldClass::Int(3),
            "unsigned_long" => FieldClass::Int(4),
            "half_float" => FieldClass::Float(0),
            "float" => FieldClass::Float(1),
            "scaled_float" => FieldClass::Float(2),
            "double" | "f64" => FieldClass::Float(3),
            "boolean" | "bool" => FieldClass::Boolean,
            "date" | "timestamp" => {
                let (unit, tz) = match dt {
                    DataType::Timestamp(u, tz) => (*u, tz.clone()),
                    _ => (TimeUnit::Millisecond, Some("UTC".into())),
                };
                FieldClass::Date {
                    unit,
                    tz,
                    nanos_mapping: false,
                }
            }
            "date_nanos" => {
                let (unit, tz) = match dt {
                    DataType::Timestamp(u, tz) => (*u, tz.clone()),
                    _ => (TimeUnit::Millisecond, Some("UTC".into())),
                };
                FieldClass::Date {
                    unit,
                    tz,
                    nanos_mapping: true,
                }
            }
            "constant_keyword" => FieldClass::String(Some(0)),
            "keyword" => FieldClass::String(Some(1)),
            "wildcard" => FieldClass::String(Some(2)),
            "match_only_text" => FieldClass::String(Some(3)),
            "text" => FieldClass::String(Some(4)),
            "geo_point" => FieldClass::GeoPoint,
            "ip" => FieldClass::Ip,
            other => FieldClass::Other(other.to_owned()),
        };
    }
    match dt {
        DataType::Int8 => FieldClass::Int(0),
        DataType::Int16 => FieldClass::Int(1),
        DataType::Int32 => FieldClass::Int(2),
        DataType::Int64 => FieldClass::Int(3),
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            FieldClass::Int(4)
        }
        DataType::Float16 => FieldClass::Float(0),
        DataType::Float32 => FieldClass::Float(1),
        DataType::Float64 => FieldClass::Float(3),
        DataType::Boolean => FieldClass::Boolean,
        DataType::Timestamp(u, tz) => FieldClass::Date {
            unit: *u,
            tz: tz.clone(),
            nanos_mapping: *u == TimeUnit::Nanosecond,
        },
        d if is_arrow_string(d) => FieldClass::String(None),
        DataType::Struct(fields) if is_geo_point_fields(fields) => FieldClass::GeoPoint,
        other => FieldClass::Other(format!("{other:?}")),
    }
}

fn is_field_mixed(field: &Field) -> bool {
    field
        .metadata()
        .get(FIELD_MIXED_METADATA_KEY)
        .is_some_and(|v| v == "1")
}

fn is_field_single_valued(field: &Field) -> bool {
    field
        .metadata()
        .get(FIELD_MULTI_VALUED_METADATA_KEY)
        .is_some_and(|v| v == "0")
}

/// Allow-list of mapping types whose indexed postings/doc values match OpenSearch 3.10.1 SQL
/// predicate semantics directly.
fn is_exact_pushdown_field_type(field_type: &str) -> bool {
    matches!(
        field_type,
        "long"
            | "i64"
            | "integer"
            | "int"
            | "short"
            | "byte"
            | "double"
            | "f64"
            | "boolean"
            | "bool"
            | "date"
            | "timestamp"
            | "keyword"
            | "constant_keyword"
            | "text"
    )
}

/// Returns the index field name to query for term/terms equality predicates.
///
/// Matches OpenSearch 3.10.1 SQL: `=`/`!=`/`IN`/`NOT IN` on a `text` field with a `.keyword`
/// subfield queries `<field>.keyword`, while ranges and `text` fields without `.keyword` query
/// `<field>` directly.
fn resolve_term_field(schema: Option<&Schema>, field_name: &str, is_term_op: bool) -> String {
    if is_term_op
        && let Some(s) = schema
        && let Ok(field) = s.field_with_name(field_name)
        && field
            .metadata()
            .get(FIELD_TYPE_METADATA_KEY)
            .is_some_and(|ft| ft == "text")
    {
        let kw_name = format!("{field_name}.keyword");
        if s.field_with_name(&kw_name).is_ok() {
            return kw_name;
        }
    }
    field_name.to_owned()
}

fn field_type_label(field: &Field) -> String {
    field
        .metadata()
        .get(FIELD_TYPE_METADATA_KEY)
        .cloned()
        .unwrap_or_else(|| format!("{:?}", field.data_type()))
}

const fn int_rank_name(rank: u8) -> &'static str {
    match rank {
        0 => "byte",
        1 => "short",
        2 => "integer",
        3 => "long",
        _ => "unsigned_long",
    }
}

const fn float_rank_name(rank: u8) -> &'static str {
    match rank {
        0 => "half_float",
        1 => "float",
        2 => "scaled_float",
        _ => "double",
    }
}

const fn string_rank_name(rank: u8) -> &'static str {
    match rank {
        0 => "constant_keyword",
        1 => "keyword",
        2 => "wildcard",
        3 => "match_only_text",
        _ => "text",
    }
}

const fn time_unit_rank(unit: TimeUnit) -> u8 {
    match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 1,
        TimeUnit::Microsecond => 2,
        TimeUnit::Nanosecond => 3,
    }
}

fn is_arrow_int(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

fn is_arrow_float(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    )
}

fn is_arrow_scalar(dt: &DataType) -> bool {
    is_arrow_int(dt)
        || is_arrow_float(dt)
        || is_arrow_string(dt)
        || matches!(dt, DataType::Boolean | DataType::Timestamp(_, _))
}

fn is_plain_utf8(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn is_arrow_string(dt: &DataType) -> bool {
    is_plain_utf8(dt) || matches!(dt, DataType::Dictionary(_, v) if is_plain_utf8(v.as_ref()))
}

fn is_u32_utf8_dict(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Dictionary(k, v)
            if matches!(k.as_ref(), DataType::UInt32) && matches!(v.as_ref(), DataType::Utf8)
    )
}

fn is_geo_point_fields(fields: &Fields) -> bool {
    fields.len() == 2
        && fields
            .iter()
            .any(|f| f.name() == "lat" && matches!(f.data_type(), DataType::Float64))
        && fields
            .iter()
            .any(|f| f.name() == "lon" && matches!(f.data_type(), DataType::Float64))
}

fn widest_int_arrow(a: &DataType, b: &DataType) -> Option<DataType> {
    if !is_arrow_int(a) || !is_arrow_int(b) {
        return None;
    }
    let signed_rank = |dt: &DataType| match dt {
        DataType::Int8 => Some(0_u8),
        DataType::Int16 => Some(1),
        DataType::Int32 => Some(2),
        DataType::Int64 => Some(3),
        _ => None,
    };
    let unsigned_rank = |dt: &DataType| match dt {
        DataType::UInt8 => Some(0_u8),
        DataType::UInt16 => Some(1),
        DataType::UInt32 => Some(2),
        DataType::UInt64 => Some(3),
        _ => None,
    };
    if let (Some(ra), Some(rb)) = (signed_rank(a), signed_rank(b)) {
        return Some(match ra.max(rb) {
            0 => DataType::Int8,
            1 => DataType::Int16,
            2 => DataType::Int32,
            _ => DataType::Int64,
        });
    }
    if let (Some(ra), Some(rb)) = (unsigned_rank(a), unsigned_rank(b)) {
        return Some(match ra.max(rb) {
            0 => DataType::UInt8,
            1 => DataType::UInt16,
            2 => DataType::UInt32,
            _ => DataType::UInt64,
        });
    }
    Some(DataType::Int64)
}

/// Merges member index schemas deterministically using [`merge_field_types`].
///
/// Order-independent: every node computes the same merged schema regardless of discovery order.
/// When `expose_index_col` is `true`, appends `_index: Dictionary<UInt32, Utf8>` right before
/// `_score: Float32`.
pub fn discover_merged_schema(
    member_schemas: &[(&str, SchemaRef)],
    expose_index_col: bool,
) -> QuorixResult<SchemaRef> {
    let mut fields_map: BTreeMap<String, (String, Field)> = BTreeMap::new();
    for (index_name, schema) in member_schemas {
        for field in schema.fields() {
            let name = field.name();
            if name == SCORE_COLUMN_NAME || name == INDEX_COLUMN_NAME {
                continue;
            }
            if let Some((prev_index, prev_field)) = fields_map.get(name) {
                let merged =
                    merge_field_types(name, prev_index, prev_field, index_name, field.as_ref())?;
                let right_won = merged.metadata().get(FIELD_TYPE_METADATA_KEY)
                    == field.metadata().get(FIELD_TYPE_METADATA_KEY)
                    && merged.data_type() == field.data_type()
                    && (merged.metadata().get(FIELD_TYPE_METADATA_KEY)
                        != prev_field.metadata().get(FIELD_TYPE_METADATA_KEY)
                        || merged.data_type() != prev_field.data_type());
                let origin = if right_won {
                    (*index_name).to_owned()
                } else {
                    prev_index.clone()
                };
                fields_map.insert(name.clone(), (origin, merged));
            } else {
                fields_map.insert(
                    name.clone(),
                    ((*index_name).to_owned(), field.as_ref().clone()),
                );
            }
        }
    }
    let names: Vec<String> = fields_map.keys().cloned().collect();
    let mut arrow_fields: Vec<Field> =
        Vec::with_capacity(names.len() + 1 + usize::from(expose_index_col));
    for name in crate::field_order::tree_order(&names) {
        if let Some((_, field)) = fields_map.remove(&name) {
            arrow_fields.push(field);
        }
    }
    if expose_index_col {
        arrow_fields.push(Field::new(
            INDEX_COLUMN_NAME,
            keyword_dictionary_type(),
            true,
        ));
    }
    arrow_fields.push(Field::new(SCORE_COLUMN_NAME, DataType::Float32, true));
    Ok(Arc::new(Schema::new(arrow_fields)))
}

/// Table backing store: immutable local `.qseg` segments, multiple local indices with per-index
/// security/alias filters, or a remote per-unit batch source.
enum TableSource {
    Local(Vec<Arc<dyn SegmentReader>>),
    Multi { members: Vec<LocalIndexMember> },
    Remote(Arc<dyn crate::remote_scan::RemoteUnitSource>),
}

/// DataFusion [`TableProvider`] wrapping Quorix immutable `.qseg` segments or a remote per-unit
/// batch source.
///
/// Enforces fail-closed [`SecurityContext`] (DLS/FLS/masking) on schema discovery,
/// filter pushdown, statistics reporting, and execution.
pub struct QuorixTableProvider {
    source: TableSource,
    security: SecurityContext,
    multi_value_fields: BTreeSet<String>,
    base_query: Option<Query>,
    base_query_dsl: Option<Vec<u8>>,
    analyzers: Arc<AnalyzerRegistry>,
    schema: SchemaRef,
    doc_value_fields: RwLock<BTreeSet<String>>,
}

impl fmt::Debug for QuorixTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (is_remote, segment_count) = match &self.source {
            TableSource::Local(segments) => (false, segments.len()),
            TableSource::Multi { members, .. } => {
                (false, members.iter().map(|m| m.segments.len()).sum())
            }
            TableSource::Remote(remote) => (true, remote.units().len()),
        };
        f.debug_struct("QuorixTableProvider")
            .field("remote", &is_remote)
            .field("segment_or_unit_count", &segment_count)
            .field("has_dls", &self.security.has_dls())
            .field("has_fls", &self.security.has_fls())
            .field("multi_value_fields", &self.multi_value_fields)
            .field(
                "has_base_query",
                &(self.base_query.is_some() || self.base_query_dsl.is_some()),
            )
            .field("schema", &self.schema)
            .finish()
    }
}

impl QuorixTableProvider {
    /// Creates a new [`QuorixTableProvider`] discovering its FLS-scoped schema from `segments`.
    #[must_use]
    pub fn new(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
    ) -> Self {
        let schema = discover_schema(&segments, &security, &multi_value_fields);
        Self {
            source: TableSource::Local(segments),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Creates a [`QuorixTableProvider`] with an explicit Arrow schema (useful when callers
    /// need a fixed schema contract where FLS-excluded columns project as null).
    #[must_use]
    pub fn with_schema(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            source: TableSource::Local(segments),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Creates a [`QuorixTableProvider`] over multiple concrete local indices, each with its
    /// own [`SecurityContext`] and optional `base_query` (e.g. alias filter).
    pub fn from_members(
        members: Vec<LocalIndexMember>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        expose_index_col: bool,
    ) -> QuorixResult<Self> {
        let member_schemas: Vec<(&str, SchemaRef)> = members
            .iter()
            .map(|m| {
                (
                    m.index_name.as_str(),
                    m.schema.clone().unwrap_or_else(|| {
                        discover_schema(&m.segments, &m.security, &multi_value_fields)
                    }),
                )
            })
            .collect();
        let schema = discover_merged_schema(&member_schemas, expose_index_col)?;
        Ok(Self {
            source: TableSource::Multi { members },
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        })
    }

    /// Creates a [`QuorixTableProvider`] backed by a remote per-unit Arrow batch source.
    #[must_use]
    pub fn from_remote(source: Arc<dyn crate::remote_scan::RemoteUnitSource>) -> Self {
        let security = source.security().clone();
        let multi_value_fields = source.multi_value_fields().clone();
        let schema = source.schema();
        Self {
            source: TableSource::Remote(source),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Attaches a pushed-down full-text / structured `quorix_query::Query` (e.g., `MATCH`,
    /// `MATCH_PHRASE`, `TERM`, `RANGE`) whose BM25 scores populate `_score: Float32`.
    #[must_use]
    pub fn with_query(mut self, query: Query) -> Self {
        self.base_query = Some(query);
        self
    }

    /// Attaches raw OpenSearch Query DSL JSON bytes forwarded to remote scan units.
    #[must_use]
    pub fn with_base_query_dsl(mut self, query_dsl: Vec<u8>) -> Self {
        self.base_query_dsl = Some(query_dsl);
        self
    }

    /// Returns `true` when this table scans units over a remote batch source.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        matches!(self.source, TableSource::Remote(_))
    }

    /// Overrides the analyzer registry used when executing pushed-down full-text queries.
    #[must_use]
    pub fn with_analyzers(mut self, analyzers: Arc<AnalyzerRegistry>) -> Self {
        self.analyzers = analyzers;
        self
    }

    /// Names the fields that filters and aggregations of the running query read.
    ///
    /// `scaled_float` and `half_float` columns outside this set expose the number of the
    /// stored `_source`, as OpenSearch SQL/PPL does for projections; columns inside it expose
    /// the indexed doc values (the scaled long, the half-precision value), which are what
    /// OpenSearch filters and aggregates on.
    pub fn set_doc_value_fields(&self, fields: BTreeSet<String>) {
        *self
            .doc_value_fields
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = fields;
    }

    /// Returns the active [`SecurityContext`].
    #[must_use]
    pub const fn security(&self) -> &SecurityContext {
        &self.security
    }

    /// Returns the configured multi-value field demand set.
    #[must_use]
    pub const fn multi_value_fields(&self) -> &BTreeSet<String> {
        &self.multi_value_fields
    }

    fn translate_filter(&self, expr: &Expr) -> Option<(Query, bool)> {
        translate_expr_with_schema(expr, self.schema.as_ref(), false)
    }

    fn compute_source_fields(&self, projected_schema: &SchemaRef) -> BTreeSet<String> {
        let doc_value_fields = self
            .doc_value_fields
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        projected_schema
            .fields()
            .iter()
            .filter(|f| needs_source_field(f, &doc_value_fields))
            .map(|f| f.name().clone())
            .collect()
    }

    fn project_and_push_filters(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
    ) -> DfResult<(SchemaRef, Vec<Query>)> {
        let projected_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices).map_err(|e| {
                DataFusionError::ArrowError(Box::new(e), Some("projection failed".to_owned()))
            })?),
            None => Arc::clone(&self.schema),
        };
        // Raise structural field conflicts lazily only when a query projects or filters the field.
        for field in projected_schema.fields() {
            if let Some(reason) = field.metadata().get(FIELD_CONFLICT_METADATA_KEY) {
                return Err(crate::remote_scan::quorix_to_df_err(
                    QuorixError::IllegalArgument {
                        reason: reason.clone(),
                    },
                ));
            }
        }
        for expr in filters {
            for col in expr.column_refs() {
                if let Ok(field) = self.schema.field_with_name(&col.name)
                    && let Some(reason) = field.metadata().get(FIELD_CONFLICT_METADATA_KEY)
                {
                    return Err(crate::remote_scan::quorix_to_df_err(
                        QuorixError::IllegalArgument {
                            reason: reason.clone(),
                        },
                    ));
                }
            }
        }
        let mut pushed_filters = Vec::new();
        for expr in filters {
            if let Some((q, _exact)) = self.translate_filter(expr) {
                pushed_filters.push(q);
            }
        }
        Ok((projected_schema, pushed_filters))
    }

    /// Builds a [`QuorixScanExec`] directly for inspection (e.g., checking `partition_statistics`).
    pub fn build_scan_exec(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<QuorixScanExec> {
        let TableSource::Local(ref segments) = self.source else {
            return Err(DataFusionError::Execution(
                "cannot build local QuorixScanExec for a remote table".to_owned(),
            ));
        };
        let (projected_schema, pushed_filters) =
            self.project_and_push_filters(projection, filters)?;
        let effective_query = combine_queries(self.base_query.as_ref(), &pushed_filters);
        let source_fields = self.compute_source_fields(&projected_schema);

        Ok(QuorixScanExec::new(
            segments.clone(),
            self.security.clone(),
            self.multi_value_fields.clone(),
            projected_schema,
            effective_query,
            Arc::clone(&self.analyzers),
            limit,
        )
        .with_source_fields(source_fields))
    }

    /// Builds either [`QuorixScanExec`] (local tables) or
    /// [`crate::remote_scan::RemoteScanExec`] (tables with remote units).
    pub fn build_exec(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        match &self.source {
            TableSource::Local(_) => {
                Ok(Arc::new(self.build_scan_exec(projection, filters, limit)?)
                    as Arc<dyn ExecutionPlan>)
            }
            TableSource::Multi { members } => {
                let (projected_schema, pushed_filters) =
                    self.project_and_push_filters(projection, filters)?;
                let doc_value_fields = self
                    .doc_value_fields
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                Ok(Arc::new(MultiIndexScanExec::new(
                    members.clone(),
                    self.multi_value_fields.clone(),
                    Arc::clone(&self.schema),
                    projected_schema,
                    self.base_query.clone(),
                    pushed_filters,
                    doc_value_fields,
                    limit,
                )) as Arc<dyn ExecutionPlan>)
            }
            TableSource::Remote(remote) => {
                let (projected_schema, pushed_filters) =
                    self.project_and_push_filters(projection, filters)?;
                let pushed_only = if self.base_query_dsl.is_some() {
                    combine_queries(None, &pushed_filters)
                } else {
                    combine_queries(self.base_query.as_ref(), &pushed_filters)
                };
                let query_dsl = crate::remote_scan::combine_query_dsl(
                    self.base_query_dsl.as_deref(),
                    pushed_only.as_ref(),
                );
                let source_fields = self.compute_source_fields(&projected_schema);
                let doc_value_fields = self
                    .doc_value_fields
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                Ok(Arc::new(
                    crate::remote_scan::RemoteScanExec::new(
                        Arc::clone(remote),
                        projected_schema,
                        query_dsl,
                        self.multi_value_fields.clone(),
                        source_fields,
                        limit,
                    )
                    .with_doc_value_fields(doc_value_fields),
                ) as Arc<dyn ExecutionPlan>)
            }
        }
    }
}

impl TableProvider for QuorixTableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|expr| match self.translate_filter(expr) {
                Some((_, true)) => TableProviderFilterPushDown::Exact,
                Some((_, false)) => TableProviderFilterPushDown::Inexact,
                None => TableProviderFilterPushDown::Unsupported,
            })
            .collect())
    }

    fn scan<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        _state: &'life1 dyn Session,
        projection: Option<&'life2 [usize]>,
        filters: &'life3 [Expr],
        limit: Option<usize>,
    ) -> Pin<Box<dyn Future<Output = DfResult<Arc<dyn ExecutionPlan>>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        let res = self.build_exec(projection, filters, limit);
        Box::pin(async move { res })
    }
}

/// Physical DataFusion [`ExecutionPlan`] scanning Quorix `.qseg` segments into Arrow batches.
///
/// Guarantees:
/// - Default scalar Arrow columns (`Int64`, `Float64`, `Boolean`, `Timestamp(ms, UTC)`,
///   `Dictionary<UInt32, Utf8>`).
/// - Projection-driven `List<T>` ONLY for columns in `multi_value_fields`.
/// - Fail-closed [`SecurityContext`] passed to every `SegmentReader` / `ScopedDocValues` /
///   `quorix-query` call.
/// - Disables metadata statistics pushdown (`Statistics::new_unknown`) whenever DLS, FLS,
///   masking, or a pushed-down query/filter is active.
pub struct QuorixScanExec {
    segments: Vec<Arc<dyn SegmentReader>>,
    security: SecurityContext,
    multi_value_fields: BTreeSet<String>,
    projected_schema: SchemaRef,
    pushed_query: Option<Query>,
    analyzers: Arc<AnalyzerRegistry>,
    limit: Option<usize>,
    properties: Arc<PlanProperties>,
    source_fields: BTreeSet<String>,
}

impl fmt::Debug for QuorixScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuorixScanExec")
            .field("segment_count", &self.segments.len())
            .field("has_dls", &self.security.has_dls())
            .field("has_fls", &self.security.has_fls())
            .field("has_masking", &self.security.has_masking())
            .field("has_pushed_query", &self.pushed_query.is_some())
            .field("limit", &self.limit)
            .field("projected_schema", &self.projected_schema)
            .finish()
    }
}

impl QuorixScanExec {
    /// Constructs a new [`QuorixScanExec`].
    #[must_use]
    pub fn new(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        projected_schema: SchemaRef,
        pushed_query: Option<Query>,
        analyzers: Arc<AnalyzerRegistry>,
        limit: Option<usize>,
    ) -> Self {
        let eq_properties = EquivalenceProperties::new(Arc::clone(&projected_schema));
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            segments,
            security,
            multi_value_fields,
            projected_schema,
            pushed_query,
            analyzers,
            limit,
            properties,
            source_fields: BTreeSet::new(),
        }
    }

    /// Sets the float columns that expose the stored `_source` number instead of doc values.
    #[must_use]
    pub fn with_source_fields(mut self, source_fields: BTreeSet<String>) -> Self {
        self.source_fields = source_fields;
        self
    }

    /// Returns whether metadata-based statistics pushdown MUST be disabled for this scan.
    #[must_use]
    pub const fn statistics_disabled(&self) -> bool {
        self.security.has_dls()
            || !self.security.fls.is_unrestricted()
            || self.security.has_masking()
            || self.pushed_query.is_some()
            || self.limit.is_some()
    }

    /// Computes statistics for this plan, returning `Statistics::new_unknown` (`Precision::Absent`)
    /// whenever DLS, FLS, masking, or a pushed-down query is active.
    #[must_use]
    pub fn compute_statistics(&self) -> Statistics {
        if self.statistics_disabled() {
            return Statistics::new_unknown(&self.projected_schema);
        }
        let mut num_rows = 0_usize;
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-sql-ppl::scan_stats");
        for seg in &self.segments {
            let live = seg.effective_live_docs(&self.security);
            let bj = seg.block_join(&self.security);
            let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
            let doc_count = seg.doc_count_internal(&priv_token);
            let mut cursor = 0_u32;
            while let Some(doc) = live.next_live(cursor) {
                if doc >= doc_count {
                    break;
                }
                if root_bits.is_none_or(|pb| pb.is_parent(doc)) {
                    num_rows = num_rows.saturating_add(1);
                }
                match doc.checked_add(1) {
                    Some(next) => cursor = next,
                    None => break,
                }
            }
        }
        let mut stats = Statistics::new_unknown(&self.projected_schema);
        stats.num_rows = datafusion::common::stats::Precision::Exact(num_rows);
        stats
    }

    /// Executes the scan synchronously across all segments into Arrow [`RecordBatch`]es.
    pub fn collect_batches(&self) -> DfResult<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        let mut remaining = self.limit;

        for seg in &self.segments {
            if matches!(remaining, Some(0)) {
                break;
            }

            let matched_docs = self.collect_matching_docs(seg.as_ref(), remaining)?;
            if matched_docs.is_empty() {
                continue;
            }

            if let Some(ref mut rem) = remaining {
                *rem = rem.saturating_sub(matched_docs.len());
            }

            for chunk in matched_docs.chunks(DEFAULT_BATCH_SIZE) {
                let batch = build_record_batch(
                    seg.as_ref(),
                    &self.security,
                    &self.projected_schema,
                    &self.multi_value_fields,
                    &self.source_fields,
                    chunk,
                )?;
                batches.push(batch);
            }
        }

        Ok(batches)
    }

    fn collect_matching_docs(
        &self,
        seg: &dyn SegmentReader,
        limit: Option<usize>,
    ) -> DfResult<Vec<(u32, f32)>> {
        collect_matching_docs_on_segment(
            seg,
            &self.security,
            self.pushed_query.as_ref(),
            &self.analyzers,
            limit,
        )
    }
}

/// Collects matching `(doc_id, score)` rows from `seg` honoring block-join root filtering and
/// fail-closed [`SecurityContext`] enforcement.
pub fn collect_matching_docs_on_segment(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    pushed_query: Option<&Query>,
    analyzers: &AnalyzerRegistry,
    limit: Option<usize>,
) -> DfResult<Vec<(u32, f32)>> {
    if let Some(query) = pushed_query {
        let res = execute_query_on_segment(query, seg, sec, analyzers, QueryExecOptions::default())
            .map_err(|e| DataFusionError::Execution(format!("quorix-query failed: {e}")))?;

        let bj = seg.block_join(sec);
        let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
        let mut out: Vec<(u32, f32)> = res
            .hits
            .into_iter()
            .filter(|hit| root_bits.is_none_or(|pb| pb.is_parent(hit.doc_id)))
            .map(|hit| (hit.doc_id, hit.score))
            .collect();
        if let Some(max) = limit {
            out.truncate(max);
        }
        return Ok(out);
    }

    let live = seg.effective_live_docs(sec);
    let bj = seg.block_join(sec);
    let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-sql-ppl::scan_live_docs");
    let doc_count = seg.doc_count_internal(&priv_token);
    let mut out = Vec::new();
    let mut cursor = 0_u32;
    while let Some(doc) = live.next_live(cursor) {
        if doc >= doc_count {
            break;
        }
        if root_bits.is_none_or(|pb| pb.is_parent(doc)) {
            out.push((doc, 1.0_f32));
            if let Some(max) = limit
                && out.len() >= max
            {
                break;
            }
        }
        match doc.checked_add(1) {
            Some(next) => cursor = next,
            None => break,
        }
    }
    Ok(out)
}

impl DisplayAs for QuorixScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "QuorixScanExec: segments={}, dls={}, fls={}, pushed_query={}, limit={:?}",
                    self.segments.len(),
                    self.security.has_dls(),
                    self.security.has_fls(),
                    self.pushed_query.is_some(),
                    self.limit
                )
            }
        }
    }
}

impl ExecutionPlan for QuorixScanExec {
    fn name(&self) -> &str {
        "QuorixScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "QuorixScanExec does not accept child execution plans".to_owned(),
            ));
        }
        Ok(self)
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        Ok(Arc::new(self.compute_statistics()))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.projected_schema);
        let batches = self.collect_batches()?;
        let stream = MemoryStream::try_new(batches, schema, None)?;
        Ok(Box::pin(stream))
    }
}

/// Physical DataFusion [`ExecutionPlan`] scanning multiple local indices into a single
/// logical table while enforcing each member index's own [`SecurityContext`] and base query.
pub struct MultiIndexScanExec {
    members: Vec<LocalIndexMember>,
    multi_value_fields: BTreeSet<String>,
    table_schema: SchemaRef,
    projected_schema: SchemaRef,
    base_query: Option<Query>,
    pushed_filters: Vec<Query>,
    doc_value_fields: BTreeSet<String>,
    limit: Option<usize>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for MultiIndexScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiIndexScanExec")
            .field("member_count", &self.members.len())
            .field("pushed_filter_count", &self.pushed_filters.len())
            .field("limit", &self.limit)
            .field("projected_schema", &self.projected_schema)
            .finish()
    }
}

impl MultiIndexScanExec {
    /// Constructs a new [`MultiIndexScanExec`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        members: Vec<LocalIndexMember>,
        multi_value_fields: BTreeSet<String>,
        table_schema: SchemaRef,
        projected_schema: SchemaRef,
        base_query: Option<Query>,
        pushed_filters: Vec<Query>,
        doc_value_fields: BTreeSet<String>,
        limit: Option<usize>,
    ) -> Self {
        let eq_properties = EquivalenceProperties::new(Arc::clone(&projected_schema));
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            members,
            multi_value_fields,
            table_schema,
            projected_schema,
            base_query,
            pushed_filters,
            doc_value_fields,
            limit,
            properties,
        }
    }

    fn statistics_disabled(&self) -> bool {
        self.base_query.is_some()
            || !self.pushed_filters.is_empty()
            || self.limit.is_some()
            || self.members.iter().any(|m| {
                m.security.has_dls()
                    || !m.security.fls.is_unrestricted()
                    || m.security.has_masking()
                    || m.base_query.is_some()
            })
    }

    fn collect_batches(&self) -> DfResult<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        let mut remaining = self.limit;

        for member in &self.members {
            if matches!(remaining, Some(0)) {
                break;
            }
            let member_schema =
                discover_schema(&member.segments, &member.security, &self.multi_value_fields);
            let scan_schema = build_member_scan_schema(&self.projected_schema, &member_schema);
            let member_source_fields: BTreeSet<String> = scan_schema
                .fields()
                .iter()
                .filter(|f| needs_source_field(f, &self.doc_value_fields))
                .map(|f| f.name().clone())
                .collect();
            let member_pushed: Vec<Query> = self
                .pushed_filters
                .iter()
                .filter(|q| query_matches_schema(q, &member_schema, &self.table_schema))
                .cloned()
                .collect();
            let effective_base = match (&member.base_query, &self.base_query) {
                (None, None) => None,
                (Some(m), None) => Some(m.clone()),
                (None, Some(q)) => Some(q.clone()),
                (Some(m), Some(q)) => {
                    let mut b = BoolQuery::default();
                    b.must.push(m.clone());
                    b.filter.push(q.clone());
                    Some(Query::Bool(b))
                }
            };
            let effective_query = combine_queries(effective_base.as_ref(), &member_pushed);

            for seg in &member.segments {
                if matches!(remaining, Some(0)) {
                    break;
                }
                let matched_docs = collect_matching_docs_on_segment(
                    seg.as_ref(),
                    &member.security,
                    effective_query.as_ref(),
                    &member.analyzers,
                    remaining,
                )?;
                if matched_docs.is_empty() {
                    continue;
                }
                if let Some(ref mut rem) = remaining {
                    *rem = rem.saturating_sub(matched_docs.len());
                }
                for chunk in matched_docs.chunks(DEFAULT_BATCH_SIZE) {
                    let raw = build_record_batch(
                        seg.as_ref(),
                        &member.security,
                        &scan_schema,
                        &self.multi_value_fields,
                        &member_source_fields,
                        chunk,
                    )?;
                    let aligned = crate::remote_scan::align_batch_to_schema_with_index(
                        &raw,
                        &self.projected_schema,
                        Some(&member.index_name),
                    )?;
                    batches.push(aligned);
                }
            }
        }
        Ok(batches)
    }
}

fn build_member_scan_schema(projected_schema: &SchemaRef, member_schema: &SchemaRef) -> SchemaRef {
    let mut fields = Vec::with_capacity(projected_schema.fields().len());
    for target_field in projected_schema.fields() {
        if target_field.name() == INDEX_COLUMN_NAME {
            continue;
        }
        if target_field.name() == SCORE_COLUMN_NAME {
            fields.push(target_field.as_ref().clone());
            continue;
        }
        // Scan each member with its own type and metadata; align_batch_to_schema_with_index casts
        // to the merged schema afterwards.
        if let Ok(member_field) = member_schema.field_with_name(target_field.name()) {
            fields.push(member_field.clone());
        }
    }
    Arc::new(Schema::new(fields))
}

fn query_matches_schema(
    query: &Query,
    member_schema: &SchemaRef,
    target_schema: &SchemaRef,
) -> bool {
    let field_ok = |name: &str| {
        matches!(
            (
                member_schema.field_with_name(name),
                target_schema.field_with_name(name),
            ),
            (Ok(mf), Ok(tf))
                if !is_field_mixed(tf)
                    && mf.data_type() == tf.data_type()
                    && mf.metadata().get(FIELD_TYPE_METADATA_KEY)
                        == tf.metadata().get(FIELD_TYPE_METADATA_KEY)
                    && mf
                        .metadata()
                        .get(FIELD_TYPE_METADATA_KEY)
                        .is_some_and(|ft| is_exact_pushdown_field_type(ft))
        )
    };
    match query {
        Query::Term(t) => field_ok(&t.field),
        Query::Terms(t) => field_ok(&t.field),
        Query::Range(r) => field_ok(&r.field),
        Query::Exists(e) => field_ok(&e.field),
        Query::Bool(b) => {
            b.must
                .iter()
                .all(|q| query_matches_schema(q, member_schema, target_schema))
                && b.filter
                    .iter()
                    .all(|q| query_matches_schema(q, member_schema, target_schema))
                && b.should
                    .iter()
                    .all(|q| query_matches_schema(q, member_schema, target_schema))
                && b.must_not
                    .iter()
                    .all(|q| query_matches_schema(q, member_schema, target_schema))
        }
        Query::MatchAll(_) => true,
        _ => false,
    }
}

impl DisplayAs for MultiIndexScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "MultiIndexScanExec: members={}, pushed_filters={}, limit={:?}",
                    self.members.len(),
                    self.pushed_filters.len(),
                    self.limit
                )
            }
        }
    }
}

impl ExecutionPlan for MultiIndexScanExec {
    fn name(&self) -> &str {
        "MultiIndexScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "MultiIndexScanExec does not accept child execution plans".to_owned(),
            ));
        }
        Ok(self)
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        if self.statistics_disabled() {
            return Ok(Arc::new(Statistics::new_unknown(&self.projected_schema)));
        }
        Ok(Arc::new(Statistics::new_unknown(&self.projected_schema)))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.projected_schema);
        let batches = self.collect_batches()?;
        let stream = MemoryStream::try_new(batches, schema, None)?;
        Ok(Box::pin(stream))
    }
}

/// Builds a single Arrow [`RecordBatch`] from matched `(doc_id, score)` rows on `seg`,
/// strictly passing `&SecurityContext` to every `SegmentReader` / `ScopedDocValues` access.
pub fn build_record_batch_from_docs(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
    multi_value_fields: &BTreeSet<String>,
    source_fields: &BTreeSet<String>,
    docs: &[(u32, f32)],
) -> DfResult<RecordBatch> {
    build_record_batch(seg, sec, schema, multi_value_fields, source_fields, docs)
}

/// Builds a single Arrow [`RecordBatch`] from matched `(doc_id, score)` rows on `seg`,
/// strictly passing `&SecurityContext` to every `SegmentReader` / `ScopedDocValues` access.
fn build_record_batch(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
    multi_value_fields: &BTreeSet<String>,
    source_fields: &BTreeSet<String>,
    docs: &[(u32, f32)],
) -> DfResult<RecordBatch> {
    if schema.fields().is_empty() {
        return RecordBatch::try_new_with_options(
            Arc::clone(schema),
            Vec::new(),
            &datafusion::arrow::record_batch::RecordBatchOptions::new()
                .with_row_count(Some(docs.len())),
        )
        .map_err(|e| {
            DataFusionError::ArrowError(
                Box::new(e),
                Some("failed to construct empty-schema RecordBatch".to_owned()),
            )
        });
    }
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());

    let needs_source = schema_has_source_fallback(seg, sec, schema)
        || schema
            .fields()
            .iter()
            .any(|f| source_fields.contains(f.name()));
    let source_values = if needs_source {
        fetch_source_values(seg, sec, docs)
    } else {
        None
    };

    for field in schema.fields() {
        let name = field.name();
        let data_type = field.data_type();

        if name == SCORE_COLUMN_NAME {
            let mut builder = Float32Builder::with_capacity(docs.len());
            for &(_, score) in docs {
                builder.append_value(score);
            }
            columns.push(Arc::new(builder.finish()));
            continue;
        }

        // Fail closed under FLS: emit all-null array if field is disallowed.
        if !sec.is_field_allowed(name) {
            columns.push(new_null_array(data_type, docs.len()));
            continue;
        }

        let Some(fid) = seg.field_id_by_name(name, sec) else {
            columns.push(new_null_array(data_type, docs.len()));
            continue;
        };
        let dv_opt = seg.doc_values(fid, sec);

        let is_list = multi_value_fields.contains(name) || matches!(data_type, DataType::List(_));
        let col = if is_list {
            match data_type {
                DataType::List(item_field)
                    if source_fields.contains(name)
                        && is_dict_utf8_type(item_field.data_type())
                        && let Some(sources) = source_values.as_deref() =>
                {
                    build_source_keyword_list_column(
                        dv_opt.as_ref(),
                        sources,
                        name,
                        item_field,
                        docs,
                    )?
                }
                DataType::List(item_field) => match dv_opt {
                    Some(dv) => build_list_column(&dv, item_field, docs)?,
                    None => new_null_array(data_type, docs.len()),
                },
                _ => new_null_array(data_type, docs.len()),
            }
        } else if let DataType::Struct(fields) = data_type {
            match dv_opt {
                Some(dv) if dv.is_numeric() => build_geo_struct_column(&dv, fields, docs)?,
                _ => new_null_array(data_type, docs.len()),
            }
        } else if matches!(data_type, DataType::Dictionary(_, _)) {
            match dv_opt {
                Some(dv) if dv.is_sorted_keyword() => {
                    build_keyword_dict_scalar(seg, sec, &dv, name, docs, source_values.as_deref())?
                }
                _ => build_dict_from_sources(source_values.as_deref(), name, data_type, docs.len()),
            }
        } else if source_fields.contains(name)
            && let Some(sources) = source_values.as_deref()
        {
            let half = field
                .metadata()
                .get("quorix.field_type")
                .is_some_and(|t| t == "half_float");
            build_source_float_column(dv_opt.as_ref(), sources, name, half, docs)?
        } else {
            match dv_opt {
                Some(dv) => build_scalar_column(&dv, data_type, docs)?,
                None => new_null_array(data_type, docs.len()),
            }
        };
        columns.push(col);
    }

    RecordBatch::try_new(Arc::clone(schema), columns).map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct RecordBatch".to_owned()),
        )
    })
}

fn schema_has_source_fallback(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
) -> bool {
    for field in schema.fields() {
        let name = field.name();
        if name == SCORE_COLUMN_NAME || !sec.is_field_allowed(name) {
            continue;
        }
        let DataType::Dictionary(key, value) = field.data_type() else {
            continue;
        };
        if !matches!(key.as_ref(), DataType::UInt32) || !matches!(value.as_ref(), DataType::Utf8) {
            continue;
        }
        let Some(fid) = seg.field_id_by_name(name, sec) else {
            continue;
        };
        if !matches!(seg.doc_values(fid, sec), Some(dv) if dv.is_sorted_keyword()) {
            return true;
        }
    }
    false
}

fn fetch_source_values(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    docs: &[(u32, f32)],
) -> Option<Vec<Option<serde_json::Value>>> {
    if sec.has_fls() || sec.has_masking() {
        return None;
    }
    let doc_ids: Vec<u32> = docs.iter().map(|&(doc_id, _)| doc_id).collect();
    let mut fut = seg.fetch_stored_sources(&doc_ids, sec);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let fetched = match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(Ok(values)) => values,
        _ => return None,
    };
    Some(
        fetched
            .into_iter()
            .map(|bytes| {
                let bytes = bytes?;
                if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    return Some(value);
                }
                if bytes.first() == Some(&1) {
                    return serde_json::from_slice::<serde_json::Value>(&bytes[1..]).ok();
                }
                None
            })
            .collect(),
    )
}

fn lookup_source_value<'a>(
    source: &'a serde_json::Value,
    name: &str,
) -> Option<&'a serde_json::Value> {
    if let Some(value) = source.get(name) {
        return Some(value);
    }
    let mut current = source;
    for part in name.split('.') {
        match current {
            serde_json::Value::Object(map) => {
                current = map.get(part)?;
            }
            serde_json::Value::Array(items) => {
                let first = items.iter().find_map(|item| item.get(part))?;
                current = first;
            }
            _ => return None,
        }
    }
    Some(current)
}

fn source_value_to_string(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        other => Some(other.to_string()),
    }
}

fn build_dict_from_sources(
    sources: Option<&[Option<serde_json::Value>]>,
    field_name: &str,
    data_type: &DataType,
    len: usize,
) -> ArrayRef {
    let Some(sources) = sources else {
        return new_null_array(data_type, len);
    };
    let raw: Vec<Option<String>> = (0..len)
        .map(|row| {
            sources
                .get(row)
                .and_then(Option::as_ref)
                .and_then(|source| lookup_source_value(source, field_name))
                .and_then(source_value_to_string)
        })
        .collect();
    let mut ord_to_local: BTreeMap<String, u32> = BTreeMap::new();
    for value in raw.iter().flatten() {
        ord_to_local.entry(value.clone()).or_insert(0);
    }
    let mut dict_values = StringBuilder::new();
    for (local_idx, (value, slot)) in ord_to_local.iter_mut().enumerate() {
        *slot = local_idx as u32;
        dict_values.append_value(value);
    }
    let mut keys = UInt32Builder::with_capacity(len);
    for value in &raw {
        match value.as_ref().and_then(|v| ord_to_local.get(v).copied()) {
            Some(idx) => keys.append_value(idx),
            None => keys.append_null(),
        }
    }
    match DictionaryArray::<UInt32Type>::try_new(keys.finish(), Arc::new(dict_values.finish())) {
        Ok(dict) => Arc::new(dict),
        Err(_) => new_null_array(data_type, len),
    }
}

fn build_geo_struct_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    fields: &Fields,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut lat_builder = Float64Builder::with_capacity(docs.len());
    let mut lon_builder = Float64Builder::with_capacity(docs.len());
    let mut valid = Vec::with_capacity(docs.len());
    for &(doc_id, _) in docs {
        let points = dv.doc_geo_points(doc_id).map_err(dv_err)?;
        if let Some(&(lat, lon)) = points.first() {
            lat_builder.append_value(lat);
            lon_builder.append_value(lon);
            valid.push(true);
        } else {
            lat_builder.append_null();
            lon_builder.append_null();
            valid.push(false);
        }
    }
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(lat_builder.finish()),
        Arc::new(lon_builder.finish()),
    ];
    let nulls = NullBuffer::from(valid);
    let array = StructArray::try_new(fields.clone(), arrays, Some(nulls)).map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct geo_point StructArray".to_owned()),
        )
    })?;
    Ok(Arc::new(array))
}

/// Builds a `Float64` column from the `_source` numbers: the number as written for a
/// `scaled_float`, narrowed to `f32` for a `half_float`. A document whose source holds no number
/// for the field (no source, `copy_to`, object arrays) falls back to its doc value.
fn build_source_float_column(
    dv: Option<&quorix_index::ScopedDocValues<'_>>,
    sources: &[Option<serde_json::Value>],
    field_name: &str,
    narrow_to_f32: bool,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut builder = Float64Builder::with_capacity(docs.len());
    for (row, &(doc_id, _)) in docs.iter().enumerate() {
        let from_source = sources
            .get(row)
            .and_then(Option::as_ref)
            .and_then(|source| lookup_source_value(source, field_name))
            .map(|raw| match raw {
                serde_json::Value::Array(items) => items.first().unwrap_or(raw),
                other => other,
            })
            .and_then(|raw| match raw {
                serde_json::Value::Number(n) => n.as_f64(),
                serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
                _ => None,
            })
            .map(|v| {
                if narrow_to_f32 {
                    f64::from(v as f32)
                } else {
                    v
                }
            });
        let value = match (from_source, dv) {
            (Some(v), _) => Some(v),
            (None, Some(dv)) => dv.iter_doc_values_f64(doc_id).map_err(dv_err)?.next(),
            (None, None) => None,
        };
        match value {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn build_scalar_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    data_type: &DataType,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    match data_type {
        DataType::Int64 => {
            let mut builder = Int64Builder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                match dv.column_kind() {
                    ColumnKind::NumericU64 => {
                        let vals = dv.iter_doc_values_u64(doc_id).map_err(dv_err)?;
                        if let Some(v) = vals.into_iter().next() {
                            builder.append_value(v as i64);
                        } else {
                            builder.append_null();
                        }
                    }
                    _ => {
                        let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                        if let Some(v) = vals.into_iter().next() {
                            builder.append_value(v);
                        } else {
                            builder.append_null();
                        }
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let mut builder = TimestampMillisecondBuilder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish().with_timezone("UTC")))
        }
        DataType::Float64 => {
            let mut builder = Float64Builder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_f64(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Boolean => {
            let mut builder = BooleanBuilder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_bool(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Dictionary(key, val)
            if matches!(key.as_ref(), DataType::UInt32)
                && matches!(val.as_ref(), DataType::Utf8) =>
        {
            if !dv.is_sorted_keyword() {
                return Ok(new_null_array(data_type, docs.len()));
            }
            let mut ord_to_local: BTreeMap<u32, u32> = BTreeMap::new();
            let mut doc_ords = Vec::new();
            let mut raw_keys: Vec<Option<u32>> = Vec::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                doc_ords.clear();
                dv.doc_ordinals(doc_id, &mut doc_ords).map_err(dv_err)?;
                if let Some(&ord) = doc_ords.first() {
                    ord_to_local.entry(ord).or_insert(0);
                    raw_keys.push(Some(ord));
                } else {
                    raw_keys.push(None);
                }
            }
            finish_keyword_dict(dv, &mut ord_to_local, &raw_keys)
        }
        _ => Ok(new_null_array(data_type, docs.len())),
    }
}

/// Reads a scalar `Dictionary<UInt32, Utf8>` column from doc values. If any document holds
/// multiple values for the column, fetches `_source` only for those rows (respecting FLS and
/// masking) so the first value matches `_source` order instead of the sorted-set minimum.
fn build_keyword_dict_scalar(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    dv: &quorix_index::ScopedDocValues<'_>,
    field_name: &str,
    docs: &[(u32, f32)],
    prefetched_sources: Option<&[Option<serde_json::Value>]>,
) -> DfResult<ArrayRef> {
    let mut ord_to_local: BTreeMap<u32, u32> = BTreeMap::new();
    let mut doc_ords = Vec::new();
    let mut raw_keys: Vec<Option<u32>> = Vec::with_capacity(docs.len());
    let mut multi_rows: Vec<(usize, (u32, f32))> = Vec::new();

    for (row, &doc_entry) in docs.iter().enumerate() {
        doc_ords.clear();
        dv.doc_ordinals(doc_entry.0, &mut doc_ords)
            .map_err(dv_err)?;
        if doc_ords.len() > 1 {
            multi_rows.push((row, doc_entry));
        }
        if let Some(&ord) = doc_ords.first() {
            ord_to_local.entry(ord).or_insert(0);
            raw_keys.push(Some(ord));
        } else {
            raw_keys.push(None);
        }
    }

    // Fast path: every row is single-valued (zero `_source` I/O).
    if multi_rows.is_empty() {
        return finish_keyword_dict(dv, &mut ord_to_local, &raw_keys);
    }

    let multi_source_values: Option<Vec<Option<serde_json::Value>>> =
        if prefetched_sources.is_some() {
            None
        } else {
            let mv_docs: Vec<(u32, f32)> = multi_rows.iter().map(|&(_, d)| d).collect();
            fetch_source_values(seg, sec, &mv_docs)
        };
    let mut overrides: BTreeMap<usize, String> = BTreeMap::new();
    for (idx, &(row, _)) in multi_rows.iter().enumerate() {
        let source_opt = if let Some(all) = prefetched_sources {
            all.get(row).and_then(Option::as_ref)
        } else {
            multi_source_values
                .as_deref()
                .and_then(|v| v.get(idx))
                .and_then(Option::as_ref)
        };
        if let Some(raw) = source_opt.and_then(|s| lookup_source_value(s, field_name)) {
            let first = match raw {
                serde_json::Value::Array(items) => items.first(),
                other => Some(other),
            };
            if let Some(text) = first.and_then(source_value_to_string) {
                overrides.insert(row, text);
            }
        }
    }
    if overrides.is_empty() {
        return finish_keyword_dict(dv, &mut ord_to_local, &raw_keys);
    }

    let mut dict_values = StringBuilder::new();
    let mut str_to_local: BTreeMap<String, u32> = BTreeMap::new();
    let mut keys_builder = UInt32Builder::with_capacity(docs.len());
    let mut term_buf = Vec::new();
    for (row, key_opt) in raw_keys.into_iter().enumerate() {
        let text = if let Some(s) = overrides.get(&row) {
            Some(s.as_str().to_owned())
        } else if let Some(ord) = key_opt {
            term_buf.clear();
            if dv.decode_ord_into(ord, &mut term_buf).map_err(dv_err)? {
                Some(String::from_utf8_lossy(&term_buf).into_owned())
            } else {
                None
            }
        } else {
            None
        };
        match text {
            Some(t) => {
                let local = push_interned_term(&mut str_to_local, &mut dict_values, t);
                keys_builder.append_value(local);
            }
            None => keys_builder.append_null(),
        }
    }
    let dict = DictionaryArray::<UInt32Type>::try_new(
        keys_builder.finish(),
        Arc::new(dict_values.finish()),
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct DictionaryArray".to_owned()),
        )
    })?;
    Ok(Arc::new(dict))
}

fn push_interned_term(
    table: &mut BTreeMap<String, u32>,
    dict_values: &mut StringBuilder,
    term: String,
) -> u32 {
    if let Some(&existing) = table.get(&term) {
        return existing;
    }
    let next = table.len() as u32;
    dict_values.append_value(&term);
    table.insert(term, next);
    next
}

fn finish_keyword_dict(
    dv: &quorix_index::ScopedDocValues<'_>,
    ord_to_local: &mut BTreeMap<u32, u32>,
    raw_keys: &[Option<u32>],
) -> DfResult<ArrayRef> {
    let mut dict_values = StringBuilder::new();
    let mut term_buf = Vec::new();
    for (local_idx, (ord, slot)) in ord_to_local.iter_mut().enumerate() {
        *slot = local_idx as u32;
        term_buf.clear();
        if dv.decode_ord_into(*ord, &mut term_buf).map_err(dv_err)? {
            dict_values.append_value(String::from_utf8_lossy(&term_buf));
        } else {
            dict_values.append_null();
        }
    }
    let mut keys_builder = UInt32Builder::with_capacity(raw_keys.len());
    for &key_opt in raw_keys {
        match key_opt.and_then(|ord| ord_to_local.get(&ord).copied()) {
            Some(local) => keys_builder.append_value(local),
            None => keys_builder.append_null(),
        }
    }
    let dict = DictionaryArray::<UInt32Type>::try_new(
        keys_builder.finish(),
        Arc::new(dict_values.finish()),
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct DictionaryArray".to_owned()),
        )
    })?;
    Ok(Arc::new(dict))
}

fn is_dict_utf8_type(dt: &DataType) -> bool {
    matches!(dt, DataType::Dictionary(k, v)
        if matches!(k.as_ref(), DataType::UInt32) && matches!(v.as_ref(), DataType::Utf8))
}

fn needs_source_field(field: &Field, doc_value_fields: &BTreeSet<String>) -> bool {
    if doc_value_fields.contains(field.name()) {
        return false;
    }
    let is_source_float = matches!(field.data_type(), DataType::Float64)
        && field
            .metadata()
            .get(FIELD_TYPE_METADATA_KEY)
            .is_some_and(|t| t == "scaled_float" || t == "half_float");
    let is_multi_valued_dict = matches!(
        field.data_type(),
        DataType::List(item) if is_dict_utf8_type(item.data_type())
    );
    is_source_float || is_multi_valued_dict
}

/// Builds a multi-valued keyword/ip `List` column from `_source` so original array order and
/// duplicates are preserved (keyword/ip doc values are sorted sets per document). Falls back to
/// doc values per document when `_source` is absent or excludes the field.
fn build_source_keyword_list_column(
    dv: Option<&quorix_index::ScopedDocValues<'_>>,
    sources: &[Option<serde_json::Value>],
    field_name: &str,
    item_field: &Arc<Field>,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut offsets: Vec<i32> = Vec::with_capacity(docs.len() + 1);
    offsets.push(0);
    let mut value_to_local: BTreeMap<String, u32> = BTreeMap::new();
    let mut dict_values = StringBuilder::new();
    let mut flat_keys: Vec<u32> = Vec::new();
    let mut doc_ords = Vec::new();
    let mut term_buf = Vec::new();

    for (row, &(doc_id, _)) in docs.iter().enumerate() {
        let from_source = sources
            .get(row)
            .and_then(Option::as_ref)
            .and_then(|source| lookup_source_value(source, field_name));
        match from_source {
            Some(serde_json::Value::Array(items)) => {
                for item in items {
                    if let Some(text) = source_value_to_string(item) {
                        flat_keys.push(push_interned_term(
                            &mut value_to_local,
                            &mut dict_values,
                            text,
                        ));
                    }
                }
            }
            Some(other) => {
                if let Some(text) = source_value_to_string(other) {
                    flat_keys.push(push_interned_term(
                        &mut value_to_local,
                        &mut dict_values,
                        text,
                    ));
                }
            }
            None => {
                if let Some(dv) = dv
                    && dv.is_sorted_keyword()
                {
                    doc_ords.clear();
                    dv.doc_ordinals(doc_id, &mut doc_ords).map_err(dv_err)?;
                    for &ord in &doc_ords {
                        term_buf.clear();
                        if dv.decode_ord_into(ord, &mut term_buf).map_err(dv_err)? {
                            flat_keys.push(push_interned_term(
                                &mut value_to_local,
                                &mut dict_values,
                                String::from_utf8_lossy(&term_buf).into_owned(),
                            ));
                        }
                    }
                }
            }
        }
        offsets.push(flat_keys.len() as i32);
    }

    let dict = DictionaryArray::<UInt32Type>::try_new(
        datafusion::arrow::array::UInt32Array::from(flat_keys),
        Arc::new(dict_values.finish()),
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct source DictionaryArray".to_owned()),
        )
    })?;
    let list = ListArray::try_new(
        Arc::clone(item_field),
        OffsetBuffer::new(offsets.into()),
        Arc::new(dict),
        None,
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct source ListArray".to_owned()),
        )
    })?;
    Ok(Arc::new(list))
}

fn build_list_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    item_field: &Arc<Field>,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut offsets: Vec<i32> = Vec::with_capacity(docs.len() + 1);
    offsets.push(0);
    let mut cur_offset: i32 = 0;

    let values_array: ArrayRef = match item_field.data_type() {
        DataType::Int64 => {
            let mut builder = Int64Builder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let mut builder = TimestampMillisecondBuilder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish().with_timezone("UTC"))
        }
        DataType::Float64 => {
            let mut builder = Float64Builder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_f64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Boolean => {
            let mut builder = BooleanBuilder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_bool(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Dictionary(key, val)
            if matches!(key.as_ref(), DataType::UInt32)
                && matches!(val.as_ref(), DataType::Utf8) =>
        {
            if !dv.is_sorted_keyword() {
                return Ok(new_null_array(
                    &DataType::List(Arc::clone(item_field)),
                    docs.len(),
                ));
            }
            let mut ord_to_local: BTreeMap<u32, u32> = BTreeMap::new();
            let mut doc_ords = Vec::new();
            let mut flat_ords: Vec<u32> = Vec::new();
            for &(doc_id, _) in docs {
                doc_ords.clear();
                dv.doc_ordinals(doc_id, &mut doc_ords).map_err(dv_err)?;
                for &ord in &doc_ords {
                    ord_to_local.entry(ord).or_insert(0);
                    flat_ords.push(ord);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            let mut dict_values = StringBuilder::new();
            let mut term_buf = Vec::new();
            for (local_idx, (ord, slot)) in ord_to_local.iter_mut().enumerate() {
                *slot = local_idx as u32;
                term_buf.clear();
                if dv.decode_ord_into(*ord, &mut term_buf).map_err(dv_err)? {
                    dict_values.append_value(String::from_utf8_lossy(&term_buf));
                } else {
                    dict_values.append_null();
                }
            }
            let mut keys_builder = UInt32Builder::with_capacity(flat_ords.len());
            for ord in flat_ords {
                if let Some(&local) = ord_to_local.get(&ord) {
                    keys_builder.append_value(local);
                } else {
                    keys_builder.append_null();
                }
            }
            let dict = DictionaryArray::<UInt32Type>::try_new(
                keys_builder.finish(),
                Arc::new(dict_values.finish()),
            )
            .map_err(|e| {
                DataFusionError::ArrowError(
                    Box::new(e),
                    Some("failed to construct List DictionaryArray".to_owned()),
                )
            })?;
            Arc::new(dict)
        }
        _ => {
            return Ok(new_null_array(
                &DataType::List(Arc::clone(item_field)),
                docs.len(),
            ));
        }
    };

    let list = ListArray::try_new(
        Arc::clone(item_field),
        OffsetBuffer::new(offsets.into()),
        values_array,
        None,
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct ListArray".to_owned()),
        )
    })?;
    Ok(Arc::new(list))
}

fn dv_err(err: quorix_index::DocValuesError) -> DataFusionError {
    DataFusionError::Execution(format!("doc values error: {err}"))
}

fn combine_queries(base_query: Option<&Query>, filters: &[Query]) -> Option<Query> {
    if base_query.is_none() && filters.is_empty() {
        return None;
    }
    if base_query.is_none() && filters.len() == 1 {
        return Some(filters[0].clone());
    }
    if filters.is_empty() {
        return base_query.cloned();
    }
    let mut b = BoolQuery::default();
    if let Some(q) = base_query {
        b.must.push(q.clone());
    }
    b.filter.extend(filters.iter().cloned());
    Some(Query::Bool(b))
}

/// Translates a supported DataFusion [`Expr`] predicate into a `quorix_query::Query`.
///
/// Does not strip `Cast` or `TryCast` nodes. When a table schema is available, prefer
/// `translate_expr_with_schema`, which enforces the OpenSearch 3.10.1 allow-list and selects
/// `Exact` pushdown for multi-valued and `text` fields.
#[must_use]
pub fn translate_expr_to_query(expr: &Expr) -> Option<Query> {
    translate_expr_inner(expr, None, false).map(|(q, _)| q)
}

/// Translates `expr` using the OpenSearch 3.10.1 pushdown allow-list.
///
/// Returns `(query, requires_exact)`: `requires_exact` is `true` whenever a multi-valued or
/// `text` field participates, so DataFusion keeps the index answer instead of re-filtering over
/// a single scalar element or verbatim `_source` string.
fn translate_expr_with_schema(
    expr: &Expr,
    schema: &Schema,
    forbid_exists_negation: bool,
) -> Option<(Query, bool)> {
    translate_expr_inner(expr, Some(schema), forbid_exists_negation)
}

fn translate_expr_inner(
    expr: &Expr,
    schema: Option<&Schema>,
    forbid_exists_negation: bool,
) -> Option<(Query, bool)> {
    match expr {
        Expr::BinaryExpr(bin) => match bin.op {
            Operator::And => {
                let (left, l_exact) =
                    translate_expr_inner(&bin.left, schema, forbid_exists_negation)?;
                let (right, r_exact) =
                    translate_expr_inner(&bin.right, schema, forbid_exists_negation)?;
                let mut b = BoolQuery::default();
                b.filter.push(left);
                b.filter.push(right);
                Some((Query::Bool(b), l_exact || r_exact))
            }
            Operator::Or => {
                let (left, l_exact) =
                    translate_expr_inner(&bin.left, schema, forbid_exists_negation)?;
                let (right, r_exact) =
                    translate_expr_inner(&bin.right, schema, forbid_exists_negation)?;
                let mut b = BoolQuery::default();
                b.should.push(left);
                b.should.push(right);
                Some((Query::Bool(b), l_exact || r_exact))
            }
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq => {
                let (field, value, op) =
                    extract_col_lit_pair(&bin.left, &bin.right, bin.op, schema)?;
                if field == SCORE_COLUMN_NAME || field == INDEX_COLUMN_NAME {
                    return None;
                }
                if op == Operator::NotEq && forbid_exists_negation {
                    return None;
                }
                let requires_exact = if let Some(s) = schema {
                    binary_pushdown_requires_exact(s, &field, op, value)?
                } else {
                    false
                };
                let is_eq = matches!(op, Operator::Eq | Operator::NotEq);
                let target_field = resolve_term_field(schema, &field, is_eq);
                let query = match op {
                    Operator::Eq => Query::Term(TermQuery {
                        doc_freq: None,
                        field: target_field,
                        value: scalar_to_term_value(value)?,
                        boost: 1.0,
                    }),
                    Operator::NotEq => {
                        // SQL `!=` excludes NULL/missing/empty values, matching OpenSearch 3.10.1.
                        let mut b = BoolQuery::default();
                        b.filter.push(Query::Exists(ExistsQuery {
                            field: target_field.clone(),
                            boost: 1.0,
                            is_leaf: true,
                        }));
                        b.must_not.push(Query::Term(TermQuery {
                            doc_freq: None,
                            field: target_field,
                            value: scalar_to_term_value(value)?,
                            boost: 1.0,
                        }));
                        Query::Bool(b)
                    }
                    Operator::Lt => Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field: target_field,
                        lower: RangeBound::Unbounded,
                        upper: RangeBound::Excluded(scalar_to_range_value(value)?),
                        boost: 1.0,
                    }),
                    Operator::LtEq => Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field: target_field,
                        lower: RangeBound::Unbounded,
                        upper: RangeBound::Included(scalar_to_range_value(value)?),
                        boost: 1.0,
                    }),
                    Operator::Gt => Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field: target_field,
                        lower: RangeBound::Excluded(scalar_to_range_value(value)?),
                        upper: RangeBound::Unbounded,
                        boost: 1.0,
                    }),
                    Operator::GtEq => Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field: target_field,
                        lower: RangeBound::Included(scalar_to_range_value(value)?),
                        upper: RangeBound::Unbounded,
                        boost: 1.0,
                    }),
                    _ => return None,
                };
                Some((query, requires_exact))
            }
            _ => None,
        },
        Expr::InList(in_list) => {
            if in_list.negated && forbid_exists_negation {
                return None;
            }
            let field = unwrap_column_name(&in_list.expr, schema)?;
            if field == SCORE_COLUMN_NAME || field == INDEX_COLUMN_NAME {
                return None;
            }
            let requires_exact = if let Some(s) = schema {
                let f = s.field_with_name(&field).ok()?;
                field_in_list_requires_exact(f)?
            } else {
                false
            };
            let mut values = Vec::with_capacity(in_list.list.len());
            for item in &in_list.list {
                let lit = unwrap_literal(item)?;
                if let Some(s) = schema {
                    let f = s.field_with_name(&field).ok()?;
                    if !literal_matches_field_type(f, lit, true) {
                        return None;
                    }
                }
                values.push(scalar_to_term_value(lit)?);
            }
            let target_field = resolve_term_field(schema, &field, true);
            let terms = Query::Terms(TermsQuery {
                field: target_field,
                values,
                boost: 1.0,
            });
            let query = if in_list.negated {
                let mut b = BoolQuery::default();
                b.must_not.push(terms);
                Query::Bool(b)
            } else {
                terms
            };
            // OpenSearch 3.10.1 SQL `NOT IN` pushes `bool.must_not`, keeping NULL/missing rows
            // that DataFusion's 3-valued residual filter would drop.
            Some((query, requires_exact || in_list.negated))
        }
        Expr::Not(inner) => {
            if forbid_exists_negation {
                return None;
            }
            let (q, _exact) = translate_expr_inner(inner, schema, true)?;
            let mut b = BoolQuery::default();
            b.must_not.push(q);
            // OpenSearch 3.10.1 SQL `NOT (...)` pushes `bool.must_not`, keeping NULL/missing rows.
            Some((Query::Bool(b), true))
        }
        _ => None,
    }
}

/// Validates a binary predicate against the allow-list and returns whether `Exact` pushdown is
/// required (multi-valued fields, unknown cardinality, or `text` fields).
fn binary_pushdown_requires_exact(
    schema: &Schema,
    field_name: &str,
    op: Operator,
    value: &ScalarValue,
) -> Option<bool> {
    let field = schema.field_with_name(field_name).ok()?;
    if is_field_mixed(field) {
        return None;
    }
    let ft = field.metadata().get(FIELD_TYPE_METADATA_KEY)?;
    if !is_exact_pushdown_field_type(ft) {
        return None;
    }
    let is_eq = matches!(op, Operator::Eq | Operator::NotEq);
    if matches!(ft.as_str(), "boolean" | "bool") && !is_eq {
        return None;
    }
    if !literal_matches_field_type(field, value, is_eq) {
        return None;
    }
    Some(ft == "text" || !is_field_single_valued(field))
}

fn field_in_list_requires_exact(field: &Field) -> Option<bool> {
    if is_field_mixed(field) {
        return None;
    }
    let ft = field.metadata().get(FIELD_TYPE_METADATA_KEY)?;
    if !is_exact_pushdown_field_type(ft) {
        return None;
    }
    Some(ft == "text" || !is_field_single_valued(field))
}

fn literal_matches_field_type(field: &Field, value: &ScalarValue, is_eq: bool) -> bool {
    if let ScalarValue::Dictionary(_, inner) = value {
        return literal_matches_field_type(field, inner, is_eq);
    }
    let Some(ft) = field.metadata().get(FIELD_TYPE_METADATA_KEY) else {
        return false;
    };
    match ft.as_str() {
        "long" | "i64" | "integer" | "int" | "short" | "byte" => matches!(
            value,
            ScalarValue::Int64(Some(_))
                | ScalarValue::Int32(Some(_))
                | ScalarValue::Int16(Some(_))
                | ScalarValue::Int8(Some(_))
        ),
        "double" | "f64" => match value {
            ScalarValue::Float64(Some(v)) => v.is_finite(),
            ScalarValue::Float32(Some(v)) => v.is_finite(),
            _ => false,
        },
        "boolean" | "bool" => is_eq && matches!(value, ScalarValue::Boolean(Some(_))),
        "date" | "timestamp" => {
            !is_eq && matches!(value, ScalarValue::TimestampMillisecond(Some(_), _))
        }
        "keyword" | "constant_keyword" | "text" => matches!(
            value,
            ScalarValue::Utf8(Some(_))
                | ScalarValue::LargeUtf8(Some(_))
                | ScalarValue::Utf8View(Some(_))
        ),
        _ => false,
    }
}

fn is_string_arrow_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

/// Returns `true` only for lossless string/dictionary representation casts inserted by DataFusion
/// during type coercion (for example `Dictionary<UInt32, Utf8> -> Utf8`). Never matches narrowing
/// numeric casts or int/string conversions.
fn is_identity_string_cast(from: &DataType, to: &DataType) -> bool {
    match (from, to) {
        (DataType::Dictionary(_, inner), target) => {
            is_string_arrow_type(inner.as_ref()) && is_string_arrow_type(target)
        }
        (src, DataType::Dictionary(_, inner)) => {
            is_string_arrow_type(src) && is_string_arrow_type(inner.as_ref())
        }
        (src, target) => is_string_arrow_type(src) && is_string_arrow_type(target),
    }
}

fn unwrap_column_name(expr: &Expr, schema: Option<&Schema>) -> Option<String> {
    match expr {
        Expr::Column(col) => Some(col.name.clone()),
        Expr::Cast(cast) => {
            let col_name = unwrap_column_name(&cast.expr, schema)?;
            let field = schema?.field_with_name(&col_name).ok()?;
            is_identity_string_cast(field.data_type(), cast.field.data_type()).then_some(col_name)
        }
        _ => None,
    }
}

fn unwrap_literal(expr: &Expr) -> Option<&ScalarValue> {
    match expr {
        Expr::Literal(val, _) => Some(val),
        Expr::Cast(cast) => {
            let val = unwrap_literal(&cast.expr)?;
            let src_dt = val.data_type();
            is_identity_string_cast(&src_dt, cast.field.data_type()).then_some(val)
        }
        _ => None,
    }
}

fn flip_comparison(op: Operator) -> Operator {
    match op {
        Operator::Lt => Operator::Gt,
        Operator::LtEq => Operator::GtEq,
        Operator::Gt => Operator::Lt,
        Operator::GtEq => Operator::LtEq,
        other => other,
    }
}

fn extract_col_lit_pair<'a>(
    left: &'a Expr,
    right: &'a Expr,
    op: Operator,
    schema: Option<&Schema>,
) -> Option<(String, &'a ScalarValue, Operator)> {
    if let (Some(col), Some(lit)) = (unwrap_column_name(left, schema), unwrap_literal(right)) {
        Some((col, lit, op))
    } else if let (Some(lit), Some(col)) = (unwrap_literal(left), unwrap_column_name(right, schema))
    {
        Some((col, lit, flip_comparison(op)))
    } else {
        None
    }
}

fn scalar_to_term_value(val: &ScalarValue) -> Option<TermValue> {
    match val {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(TermValue::String(s.clone())),
        ScalarValue::Dictionary(_, inner) => scalar_to_term_value(inner),
        ScalarValue::Int64(Some(v)) => Some(TermValue::Int(*v)),
        ScalarValue::Int32(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::Int16(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::Int8(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::UInt64(Some(v)) => Some(TermValue::Uint(*v)),
        ScalarValue::UInt32(Some(v)) => Some(TermValue::Uint(u64::from(*v))),
        ScalarValue::Float64(Some(v)) if v.is_finite() => Some(TermValue::Float(*v)),
        ScalarValue::Float32(Some(v)) if v.is_finite() => Some(TermValue::Float(f64::from(*v))),
        ScalarValue::Boolean(Some(b)) => Some(TermValue::Bool(*b)),
        _ => None,
    }
}

fn scalar_to_range_value(val: &ScalarValue) -> Option<RangeValue> {
    match val {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(RangeValue::Keyword(s.clone())),
        ScalarValue::Dictionary(_, inner) => scalar_to_range_value(inner),
        ScalarValue::Int64(Some(v)) => Some(RangeValue::Int(*v)),
        ScalarValue::Int32(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::Int16(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::Int8(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::UInt64(Some(v)) => Some(RangeValue::Uint(*v)),
        ScalarValue::UInt32(Some(v)) => Some(RangeValue::Uint(u64::from(*v))),
        ScalarValue::Float64(Some(v)) if v.is_finite() => Some(RangeValue::Float(*v)),
        ScalarValue::Float32(Some(v)) if v.is_finite() => Some(RangeValue::Float(f64::from(*v))),
        ScalarValue::TimestampMillisecond(Some(ms), _) => Some(RangeValue::DateMillis(*ms)),
        _ => None,
    }
}

#[cfg(test)]
mod merge_tests {
    use std::collections::HashMap;

    use super::*;

    fn typed_field(name: &str, dt: DataType, ft: &str) -> Field {
        let mut meta = HashMap::new();
        meta.insert(FIELD_TYPE_METADATA_KEY.to_owned(), ft.to_owned());
        Field::new(name, dt, true).with_metadata(meta)
    }

    #[test]
    fn merge_field_types_is_commutative_associative_and_rejects_incompatible() {
        // long + double (both orders) -> Float64 / double / mixed
        let long_f = typed_field("v", DataType::Int64, "long");
        let double_f = typed_field("v", DataType::Float64, "double");
        let ab = merge_field_types("v", "logs-1", &long_f, "logs-2", &double_f).expect("l+d");
        let ba = merge_field_types("v", "logs-2", &double_f, "logs-1", &long_f).expect("d+l");
        assert_eq!(ab, ba);
        assert_eq!(ab.data_type(), &DataType::Float64);
        assert_eq!(
            ab.metadata()
                .get(FIELD_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("double")
        );
        assert_eq!(
            ab.metadata()
                .get(FIELD_MIXED_METADATA_KEY)
                .map(String::as_str),
            Some("1")
        );

        // integer + long (both orders) -> Int64 / long / mixed
        let int_f = typed_field("n", DataType::Int32, "integer");
        let n_long = typed_field("n", DataType::Int64, "long");
        let n_ab = merge_field_types("n", "i1", &int_f, "i2", &n_long).expect("i+l");
        let n_ba = merge_field_types("n", "i2", &n_long, "i1", &int_f).expect("l+i");
        assert_eq!(n_ab, n_ba);
        assert_eq!(n_ab.data_type(), &DataType::Int64);
        assert_eq!(
            n_ab.metadata()
                .get(FIELD_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("long")
        );
        assert_eq!(
            n_ab.metadata()
                .get(FIELD_MIXED_METADATA_KEY)
                .map(String::as_str),
            Some("1")
        );

        // integer + float + double associativity
        let float_f = typed_field("v", DataType::Float64, "float");
        let left_assoc = merge_field_types(
            "v",
            "i1",
            &merge_field_types("v", "i1", &int_f, "i2", &float_f).expect("i+f"),
            "i3",
            &double_f,
        )
        .expect("(i+f)+d");
        let right_assoc = merge_field_types(
            "v",
            "i1",
            &int_f,
            "i2",
            &merge_field_types("v", "i2", &float_f, "i3", &double_f).expect("f+d"),
        )
        .expect("i+(f+d)");
        assert_eq!(left_assoc, right_assoc);
        assert_eq!(left_assoc.data_type(), &DataType::Float64);

        // date + date_nanos (both orders) -> Timestamp(Nanosecond, UTC) / date_nanos / mixed
        let date_ms = typed_field(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            "date",
        );
        let date_ns = typed_field(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            "date_nanos",
        );
        let d_ab = merge_field_types("ts", "i1", &date_ms, "i2", &date_ns).expect("d+dn");
        let d_ba = merge_field_types("ts", "i2", &date_ns, "i1", &date_ms).expect("dn+d");
        assert_eq!(d_ab, d_ba);
        assert_eq!(
            d_ab.data_type(),
            &DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()))
        );
        assert_eq!(
            d_ab.metadata()
                .get(FIELD_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("date_nanos")
        );
        assert_eq!(
            d_ab.metadata()
                .get(FIELD_MIXED_METADATA_KEY)
                .map(String::as_str),
            Some("1")
        );

        // text + keyword (both orders), and dictionary + plain Utf8 -> Utf8
        let kw_f = typed_field("s", keyword_dictionary_type(), "keyword");
        let txt_f = typed_field("s", keyword_dictionary_type(), "text");
        let s_ab = merge_field_types("s", "i1", &kw_f, "i2", &txt_f).expect("k+t");
        let s_ba = merge_field_types("s", "i2", &txt_f, "i1", &kw_f).expect("t+k");
        assert_eq!(s_ab, s_ba);
        assert_eq!(
            s_ab.metadata()
                .get(FIELD_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("text")
        );
        assert_eq!(
            s_ab.metadata()
                .get(FIELD_MIXED_METADATA_KEY)
                .map(String::as_str),
            Some("1")
        );
        let plain_s = Field::new("s", DataType::Utf8, true);
        let s_utf8 = merge_field_types("s", "i1", &kw_f, "i2", &plain_s).expect("dict+utf8");
        assert_eq!(s_utf8.data_type(), &DataType::Utf8);

        // Null is the identity element.
        let null_f = Field::new("v", DataType::Null, true);
        assert_eq!(
            merge_field_types("v", "i1", &null_f, "i2", &long_f).expect("null+l"),
            long_f
        );
        assert_eq!(
            merge_field_types("v", "i1", &long_f, "i2", &null_f).expect("l+null"),
            long_f
        );

        // Scalar family conflict: keyword + long -> Utf8 / keyword / mixed (never fails table).
        let kw_v = typed_field("v", keyword_dictionary_type(), "keyword");
        let kl_ab = merge_field_types("v", "logs-a", &kw_v, "logs-b", &long_f).expect("k+l");
        let kl_ba = merge_field_types("v", "logs-b", &long_f, "logs-a", &kw_v).expect("l+k");
        assert_eq!(kl_ab, kl_ba);
        assert_eq!(kl_ab.data_type(), &DataType::Utf8);
        assert_eq!(
            kl_ab
                .metadata()
                .get(FIELD_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("keyword")
        );
        assert_eq!(
            kl_ab
                .metadata()
                .get(FIELD_MIXED_METADATA_KEY)
                .map(String::as_str),
            Some("1")
        );

        // Three scalar types (long, keyword, double) in all 6 orders -> identical merged field.
        let triples = [
            (("a", &long_f), ("b", &kw_v), ("c", &double_f)),
            (("a", &long_f), ("c", &double_f), ("b", &kw_v)),
            (("b", &kw_v), ("a", &long_f), ("c", &double_f)),
            (("b", &kw_v), ("c", &double_f), ("a", &long_f)),
            (("c", &double_f), ("a", &long_f), ("b", &kw_v)),
            (("c", &double_f), ("b", &kw_v), ("a", &long_f)),
        ];
        for ((i1, f1), (i2, f2), (i3, f3)) in triples {
            let step = merge_field_types("v", i1, f1, i2, f2).expect("step");
            let full = merge_field_types("v", i1, &step, i3, f3).expect("full");
            assert_eq!(full, kl_ab);
        }

        // Structural conflict: geo_point + keyword stays in schema with conflict metadata.
        let geo_f = typed_field("v", DataType::Struct(geo_point_fields()), "geo_point");
        let g_ab = merge_field_types("v", "logs-a", &geo_f, "logs-b", &kw_v).expect("g+k");
        let g_ba = merge_field_types("v", "logs-b", &kw_v, "logs-a", &geo_f).expect("k+g");
        assert_eq!(g_ab, g_ba);
        assert_eq!(g_ab.data_type(), &DataType::Null);
        let reason = g_ab
            .metadata()
            .get(FIELD_CONFLICT_METADATA_KEY)
            .expect("conflict metadata");
        for needle in ["v", "geo_point", "keyword", "logs-a", "logs-b"] {
            assert!(reason.contains(needle), "missing [{needle}] in [{reason}]");
        }

        // Conflict absorbs Null and other types.
        assert_eq!(
            merge_field_types("v", "logs-a", &g_ab, "logs-c", &null_f).expect("conflict+null"),
            g_ab
        );
        assert_eq!(
            merge_field_types("v", "logs-c", &null_f, "logs-a", &g_ab).expect("null+conflict"),
            g_ab
        );

        // discover_merged_schema is order-independent.
        let schema1 = Arc::new(Schema::new(vec![long_f.clone(), kw_f.clone()]));
        let schema2 = Arc::new(Schema::new(vec![double_f.clone(), txt_f.clone()]));
        let m12 = discover_merged_schema(
            &[("logs-1", schema1.clone()), ("logs-2", schema2.clone())],
            false,
        )
        .expect("m12");
        let m21 = discover_merged_schema(&[("logs-2", schema2), ("logs-1", schema1)], false)
            .expect("m21");
        assert_eq!(m12, m21);
    }

    #[test]
    fn query_matches_schema_fails_closed_for_mixed_and_unknown_queries() {
        let long_f = typed_field("v", DataType::Int64, "long");
        let double_f = typed_field("v", DataType::Float64, "double");
        let merged = merge_field_types("v", "logs-1", &long_f, "logs-2", &double_f).expect("merge");
        let member_schema = Arc::new(Schema::new(vec![long_f]));
        let target_schema = Arc::new(Schema::new(vec![merged]));

        let term_q = Query::Term(TermQuery {
            doc_freq: None,
            field: "v".to_owned(),
            value: TermValue::Int(2),
            boost: 1.0,
        });
        assert!(!query_matches_schema(
            &term_q,
            &member_schema,
            &target_schema
        ));

        let same_schema = Arc::new(Schema::new(vec![typed_field("v", DataType::Int64, "long")]));
        assert!(query_matches_schema(&term_q, &same_schema, &same_schema));
        let other_q = Query::MatchNone(quorix_query::MatchNoneQuery);
        assert!(!query_matches_schema(&other_q, &same_schema, &same_schema));
    }
}
