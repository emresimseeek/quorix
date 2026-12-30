//! Zero-DOM `_search` / `_count` / `_msearch` request parsing and OpenSearch 3.10.1 response
//! formatting.
//!
//! Bodies are parsed with the arena SAX parser ([`parse_document_dedup`]) — never a
//! generic JSON DOM value — and the `query` object is handed to
//! [`quorix_query::parse_query_dsl_bytes`] for the streaming Query DSL parser.

use std::collections::BTreeMap;
use std::time::Duration;

use quorix_agg::{
    AggKind, AggTree, MetricAggSpec, PercentileMethod, PipelineAggSpec, TopHitsSpec,
    parse_aggs_bytes, write_aggregations_in_order,
};
use quorix_common::{CausedBy, FieldType, OpenSearchErrorEnvelope, QuorixError, QuorixResult};
use quorix_query::{
    GeoDistanceType, GeoDistanceUnit, GeoPoint, Query, SliceQuery, TotalHitsRelation,
    TrackTotalHits, parse_query_dsl_bytes,
};
use quorix_search::request::GeoDistanceSortSpec;
use quorix_search::{
    CountRequest, DocValueFieldSpec, PitReference, RescoreClause, RescoreMode, SearchRequest,
    SortField, SortMissing, SortMode, SortOrder, SortSpec, SortValue, SourceFilter,
};

use crate::engine::{DEFAULT_BOOL_MAX_CLAUSE_COUNT, EngineCountResult, EngineSearchResult};
use crate::json_out::{
    write_arena_value, write_bool, write_f32, write_i64, write_json_str, write_key, write_u64,
};
use crate::sax::{ArenaValue, DedupObject, DocArenaPool, parse_document_dedup};

/// Prefix of a `search_pipeline` value that carries an inline pipeline definition.
pub(crate) const INLINE_PIPELINE_MARK: &str = "\u{0}inline:";

/// Result of parsing a `_search` request.
#[derive(Debug, Clone)]
pub struct ParsedSearch {
    /// Coordinator request.
    pub request: SearchRequest,
    /// The request has a query of its own.
    pub has_query: bool,
    /// Part of the documents a scroll or point in time search reads (`slice`).
    pub slice: Option<SliceQuery>,
    /// `track_total_hits: false` — omit `hits.total` from the response.
    pub omit_total: bool,
    /// The request limits or disables total hit counting.
    pub limited_total: bool,
    /// Optional parsed aggregation tree (`aggs` / `aggregations`).
    pub aggs: Option<AggTree>,
    /// Optional `post_filter` applied to hits without filtering aggregations.
    pub post_filter: Option<Query>,
    /// Optional search pipeline ID override (`search_pipeline` URL param or body key).
    pub search_pipeline: Option<String>,
    /// Whether `verbose_pipeline=true` was requested.
    pub verbose_pipeline: bool,
    /// Whether `profile=true` was requested.
    pub profile: bool,
    /// Parsed top-level `highlight` configuration.
    pub highlight: Option<quorix_query::HighlightRequest>,
    /// Parsed top-level `collapse` configuration.
    pub collapse: Option<CollapseSpec>,
    /// Sort fields carrying an explicit `unmapped_type` override.
    pub unmapped_sort_fields: std::collections::BTreeSet<String>,
    /// The request names `timeout: -1`, which switches the default timeout off.
    pub timeout_off: bool,
    /// Whether `version: true` was requested.
    pub version: bool,
    /// Whether `seq_no_primary_term: true` was requested.
    pub seq_no_primary_term: bool,
    /// Per-index score boost multipliers (`indices_boost`).
    pub indices_boost: Vec<(String, f32)>,
    /// Entries of the `fields` option with their optional formats.
    pub(crate) fetch_fields: Vec<crate::fetch_fields::FieldAndFormat>,
    /// Optional `terminate_after` cap from body or URL parameter.
    pub terminate_after: Option<u64>,
    /// Parsed `suggest` section (body `suggest` plus the `suggest_*` URL parameters).
    pub suggest: Option<quorix_search::SuggestRequest>,
    /// `true` for a suggest-only request (a `suggest` section without `query` and `aggs`): no
    /// search runs and the response carries no hits, like OpenSearch.
    pub suggest_only: bool,
    /// The `range` clauses of the query, for the strict check of date bounds.
    pub(crate) range_checks: Vec<crate::range_strict::RangeCheck>,
    /// Parsed `ext.ltr_log.log_specs` entries.
    pub(crate) ltr_log_specs: Vec<crate::ltr_sltr::HttpLtrLogSpec>,
    /// Whether `ext.semantic_highlighting_batch: true` was specified on the search request.
    pub(crate) semantic_highlighting_batch: bool,
    /// Resolved `sltr` queries parsed for this request.
    pub(crate) sltr_queries: Vec<quorix_query::sltr::SltrQuery>,
    /// Matched document slots of any `percolate` clauses rewritten on this node.
    pub(crate) percolate: Option<std::sync::Arc<crate::percolate_body::PercolateMatches>>,
}

/// Top-level `collapse` clause.
#[derive(Debug, Clone)]
pub struct CollapseSpec {
    /// Collapse field name.
    pub field: String,
    /// Searches that expand every group, by the name they get in the response.
    pub inner_hits: Vec<(String, ParsedSearch)>,
    /// Optional concurrency cap for group expansion searches (`max_concurrent_group_searches`).
    pub max_concurrent_group_searches: Option<usize>,
}

/// Result of parsing a `_count` request.
#[derive(Debug, Clone)]
pub struct ParsedCount {
    /// Coordinator request.
    pub request: CountRequest,
    /// Optional `terminate_after` cap from body or URL parameter.
    pub terminate_after: Option<u64>,
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Parses an OpenSearch duration string (`"500ms"`, `"5s"`, `"1m"`, `"2h"`, `"1d"`, `"-1"`).
///
/// Returns `Ok(None)` for `-1` (no timeout).
pub fn parse_timeout(raw: &str) -> QuorixResult<Option<Duration>> {
    let s = raw.trim();
    if s == "-1" {
        return Ok(None);
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let value: f64 = num.parse().map_err(|_| {
        illegal(format!(
            "failed to parse setting [timeout] with value [{raw}]"
        ))
    })?;
    let secs = match unit {
        "nanos" => value / 1e9,
        "micros" => value / 1e6,
        "ms" => value / 1e3,
        "s" => value,
        "m" => value * 60.0,
        "h" => value * 3600.0,
        "d" => value * 86_400.0,
        "" if value == 0.0 => 0.0,
        _ => {
            return Err(illegal(format!(
                "failed to parse setting [timeout] with value [{raw}] as a time value: unit is missing or unrecognized"
            )));
        }
    };
    let secs = secs.max(0.0);
    let duration = Duration::try_from_secs_f64(secs).map_err(|_| {
        illegal(format!(
            "failed to parse setting [timeout] with value [{raw}] as a time value: value is out of range"
        ))
    })?;
    Ok(Some(duration))
}

fn parse_bool_param(name: &str, raw: &str) -> QuorixResult<bool> {
    match raw {
        "" | "true" => Ok(true),
        "false" => Ok(false),
        other => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
        ))),
    }
}

fn parse_usize_param(name: &str, raw: &str) -> QuorixResult<usize> {
    raw.parse::<usize>().map_err(|_| {
        illegal(format!(
            "Failed to parse int parameter [{name}] with value [{raw}]"
        ))
    })
}

fn parse_i64_param(name: &str, raw: &str) -> QuorixResult<i64> {
    raw.parse::<i64>().map_err(|_| {
        illegal(format!(
            "Failed to parse int parameter [{name}] with value [{raw}]"
        ))
    })
}

fn parse_non_negative_param(name: &str, raw: &str) -> QuorixResult<usize> {
    let n = parse_i64_param(name, raw)?;
    usize::try_from(n).map_err(|_| {
        illegal(format!(
            "[{name}] parameter cannot be negative, found [{n}]"
        ))
    })
}

/// Reads an integer option the way the request parsers of OpenSearch do: numbers lose their
/// fraction, and text holds any Java double.
fn int_value(value: &ArenaValue<'_>, name: &str) -> QuorixResult<i32> {
    let from_double = |number: f64, text: &str| {
        if number < f64::from(i32::MIN) || number > f64::from(i32::MAX) {
            return Err(illegal(format!(
                "Value [{text}] is out of range for an integer"
            )));
        }
        // Truncates; NaN is 0.
        Ok(number as i32)
    };
    let token = match value {
        ArenaValue::Str(text) => {
            let number = crate::fetch_fields::java_parse_double(text).map_err(parse_err)?;
            return from_double(number, text);
        }
        ArenaValue::Bool(b) => {
            let token = if *b { "VALUE_TRUE" } else { "VALUE_FALSE" };
            return Err(parse_err(format!(
                "Current token ({token}) not numeric, cannot use numeric value accessors"
            )));
        }
        ArenaValue::Null => "VALUE_NULL",
        ArenaValue::Array(_) => "START_ARRAY",
        ArenaValue::Object(_) => "START_OBJECT",
        other => {
            let Some(number) = other.as_number() else {
                return Err(parse_err(format!("[{name}] must be an integer")));
            };
            if let Some(exact) = number.as_i64().and_then(|v| i32::try_from(v).ok()) {
                return Ok(exact);
            }
            let raw = number.as_raw_str();
            return number
                .as_f64()
                .filter(|_| number.is_float())
                .and_then(|v| from_double(v, raw).ok())
                .ok_or_else(|| {
                    parse_err(format!(
                        "Numeric value ({raw}) out of range of `int` (-2147483648 - 2147483647)"
                    ))
                });
        }
    };
    Err(parse_err(format!("Unknown key for a {token} in [{name}].")))
}

fn non_negative_int(value: &ArenaValue<'_>, name: &str) -> QuorixResult<usize> {
    let number = int_value(value, name)?;
    usize::try_from(number).map_err(|_| {
        illegal(format!(
            "[{name}] parameter cannot be negative, found [{number}]"
        ))
    })
}

fn csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn string_list(value: &ArenaValue<'_>, name: &str) -> QuorixResult<Vec<String>> {
    match value {
        ArenaValue::Str(s) => Ok(vec![(*s).to_owned()]),
        ArenaValue::Array(items) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| parse_err(format!("[{name}] array must contain only strings")))
            })
            .collect(),
        _ => Err(parse_err(format!(
            "[{name}] must be a string or an array of strings"
        ))),
    }
}

fn parse_source_value(value: &ArenaValue<'_>) -> QuorixResult<SourceFilter> {
    match value {
        ArenaValue::Bool(true) => Ok(SourceFilter::All),
        ArenaValue::Bool(false) => Ok(SourceFilter::None),
        ArenaValue::Str(_) | ArenaValue::Array(_) => Ok(SourceFilter::Filtered {
            includes: string_list(value, "_source")?,
            excludes: Vec::new(),
        }),
        ArenaValue::Object(obj) => {
            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            for field in obj.iter() {
                match field.key {
                    "includes" | "include" => includes = string_list(&field.value, "includes")?,
                    "excludes" | "exclude" => excludes = string_list(&field.value, "excludes")?,
                    other => {
                        return Err(parse_err(format!(
                            "Unknown key for a _source object: [{other}]"
                        )));
                    }
                }
            }
            if let Some(both) = includes.iter().find(|inc| excludes.contains(inc)) {
                return Err(illegal(format!(
                    "The same entry [{both}] cannot be both included and excluded in _source."
                )));
            }
            Ok(SourceFilter::Filtered { includes, excludes })
        }
        _ => Err(parse_err(
            "[_source] must be a boolean, string, array or object",
        )),
    }
}

fn scalar_to_sort_value(
    value: &ArenaValue<'_>,
    spec: Option<&SortSpec>,
) -> QuorixResult<SortValue> {
    Ok(match value {
        ArenaValue::Null => SortValue::Missing,
        ArenaValue::Bool(b) => SortValue::Bool(*b),
        ArenaValue::Str(s) => SortValue::Keyword((*s).to_owned()),
        ArenaValue::Number(n) => match spec.map(|s| &s.field) {
            Some(SortField::Score) => SortValue::Score(n.as_f64().unwrap_or(0.0) as f32),
            Some(SortField::Doc) => SortValue::Doc(
                n.as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| illegal("search_after _doc value must be a u32"))?,
            ),
            Some(SortField::ShardDoc) => SortValue::ShardDoc(
                n.as_i64()
                    .ok_or_else(|| illegal("search_after _shard_doc value must be an i64"))?,
            ),
            _ => {
                if n.is_float() {
                    SortValue::F64(n.as_f64().ok_or_else(|| illegal("invalid number"))?)
                } else if let Some(v) = n.as_i64() {
                    SortValue::I64(v)
                } else if let Some(v) = n.as_u64() {
                    SortValue::U64(v)
                } else {
                    SortValue::F64(n.as_f64().ok_or_else(|| illegal("invalid number"))?)
                }
            }
        },
        _ => return Err(parse_err("sort values must be scalar")),
    })
}

fn parse_order(raw: &str) -> QuorixResult<SortOrder> {
    match raw.to_ascii_lowercase().as_str() {
        "asc" => Ok(SortOrder::Asc),
        "desc" => Ok(SortOrder::Desc),
        _ => Err(illegal(format!(
            "sort order must be [asc] or [desc], got [{raw}]"
        ))),
    }
}

fn spec_for_name(name: &str) -> SortSpec {
    match name {
        "_score" => SortSpec::score_desc(),
        "_doc" => SortSpec::doc_asc(),
        "_shard_doc" => SortSpec::shard_doc_asc(),
        other => SortSpec::field(other),
    }
}

fn arena_to_point_value<'a>(
    value: &'a ArenaValue<'a>,
) -> quorix_index::mapping::geo_point::PointValue<'a> {
    use quorix_index::mapping::geo_point::PointValue;
    match value {
        ArenaValue::Null => PointValue::Null,
        ArenaValue::Bool(b) => PointValue::Bool(*b),
        ArenaValue::Number(n) => PointValue::Number(n.as_f64().unwrap_or(f64::NAN)),
        ArenaValue::Str(s) => PointValue::Text(s),
        ArenaValue::Array(items) => {
            PointValue::Array(items.iter().map(arena_to_point_value).collect())
        }
        ArenaValue::Object(obj) => PointValue::Object(
            obj.iter()
                .map(|f| (f.key, arena_to_point_value(&f.value)))
                .collect(),
        ),
    }
}

fn arena_token_name(value: &ArenaValue<'_>) -> &'static str {
    match value {
        ArenaValue::Null => "VALUE_NULL",
        ArenaValue::Bool(true) => "VALUE_TRUE",
        ArenaValue::Bool(false) => "VALUE_FALSE",
        ArenaValue::Number(n) if n.is_float() => "VALUE_NUMBER_FLOAT",
        ArenaValue::Number(_) => "VALUE_NUMBER_INT",
        ArenaValue::Str(_) => "VALUE_STRING",
        ArenaValue::Array(_) => "START_ARRAY",
        ArenaValue::Object(_) => "START_OBJECT",
    }
}

fn arena_geo_point(value: &ArenaValue<'_>) -> QuorixResult<GeoPoint> {
    let pv = arena_to_point_value(value);
    quorix_index::mapping::geo_point::one_point(
        &pv,
        quorix_index::mapping::geo_point::PointRules::default(),
    )
    .map(|(lat, lon)| GeoPoint::new(lat, lon))
    .map_err(|cause| QuorixError::ParseException {
        reason: cause.reason,
        caused_by: cause.caused_by,
    })
}

fn geo_sort_option_col(body: &[u8], key: &str) -> Option<u32> {
    let text = std::str::from_utf8(body).ok()?;
    let geo_pos = text.find("\"_geo_distance\"")?;
    let needle = format!("\"{key}\"");
    let key_pos = geo_pos + text[geo_pos..].find(&needle)?;
    let after_key = key_pos + needle.len();
    let colon = after_key + text[after_key..].find(':')?;
    let mut i = colon + 1;
    let bytes = text.as_bytes();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let line_start = text[..i].rfind('\n').map_or(0, |p| p + 1);
    u32::try_from(i - line_start + 1).ok()
}

fn parse_sort_value(
    value: &ArenaValue<'_>,
    raw_body: &[u8],
    out: &mut Vec<SortSpec>,
    unmapped_sort_fields: &mut std::collections::BTreeSet<String>,
) -> QuorixResult<()> {
    match value {
        ArenaValue::Str(name) => out.push(spec_for_name(name)),
        ArenaValue::Object(obj) => {
            for field in obj.iter() {
                if field.key == "_script" {
                    let ArenaValue::Object(opts) = &field.value else {
                        return Err(parse_err("[_script] sort clause must be an object"));
                    };
                    let script_val = opts
                        .get("script")
                        .ok_or_else(|| parse_err("[_script] sort requires [script]"))?;
                    let script = parse_script_from_arena(script_val)?;
                    let sort_type = match opts.get("type").and_then(ArenaValue::as_str) {
                        Some("number") => quorix_search::ScriptSortType::Number,
                        Some("string") => quorix_search::ScriptSortType::String,
                        None => return Err(illegal("Required [type]")),
                        Some(other) => {
                            return Err(QuorixError::Parsing {
                                reason: format!(
                                    "{}invalid [_script] sort type [{other}] (expected [number] or [string])",
                                    crate::sax::parser::XCONTENT_PARSE_PREFIX
                                ),
                                line: None,
                                col: None,
                                caused_by: None,
                            });
                        }
                    };
                    let mut spec = SortSpec::new(SortField::Script(
                        quorix_search::ScriptSortSpec::new(script, sort_type),
                    ));
                    if let Some(order) = opts.get("order").and_then(ArenaValue::as_str) {
                        spec = spec.with_order(parse_order(order)?);
                    }
                    out.push(spec);
                    continue;
                }
                if field.key == "_geo_distance" {
                    let ArenaValue::Object(opts) = &field.value else {
                        return Err(parse_err("[_geo_distance] sort clause must be an object"));
                    };
                    let mut target_field: Option<String> = None;
                    let mut points: Vec<GeoPoint> = Vec::new();
                    let mut validation = quorix_query::GeoValidationMethod::Strict;
                    for opt in opts.iter() {
                        match opt.key {
                            "order" | "missing" | "mode" | "unit" | "distance_type"
                            | "ignore_unmapped" | "nested" | "nested_path" | "nested_filter" => {}
                            "validation_method" => {
                                let Some(s) = opt.value.as_str() else {
                                    return Err(parse_err("validation_method must be a string"));
                                };
                                validation = quorix_query::GeoValidationMethod::parse(s)?;
                            }
                            other => match &opt.value {
                                ArenaValue::Object(_) | ArenaValue::Str(_) => {
                                    if let Some(prev) = &target_field
                                        && prev != other
                                    {
                                        return Err(parse_err(format!(
                                            "Trying to reset fieldName to [{other}], already set to [{prev}]."
                                        )));
                                    }
                                    target_field = Some(other.to_owned());
                                    points.push(arena_geo_point(&opt.value)?);
                                }
                                ArenaValue::Array(items) => {
                                    if let Some(prev) = &target_field
                                        && prev != other
                                    {
                                        return Err(parse_err(format!(
                                            "Trying to reset fieldName to [{other}], already set to [{prev}]."
                                        )));
                                    }
                                    target_field = Some(other.to_owned());
                                    let mut idx = 0;
                                    while idx < items.len() {
                                        if let ArenaValue::Number(lon_n) = &items[idx] {
                                            let lon = lon_n.as_f64().unwrap_or(f64::NAN);
                                            let Some(next_val) = items.get(idx + 1) else {
                                                return Err(QuorixError::ParseException {
                                                        reason: "geo point parsing: expected second number but got [END_ARRAY] instead".to_owned(),
                                                        caused_by: None,
                                                    });
                                            };
                                            let ArenaValue::Number(lat_n) = next_val else {
                                                return Err(QuorixError::ParseException {
                                                    reason: format!(
                                                        "geo point parsing: expected second number but got [{}] instead",
                                                        arena_token_name(next_val)
                                                    ),
                                                    caused_by: None,
                                                });
                                            };
                                            let lat = lat_n.as_f64().unwrap_or(f64::NAN);
                                            points.push(GeoPoint::new(lat, lon));
                                            idx += 2;
                                        } else {
                                            points.push(arena_geo_point(&items[idx])?);
                                            idx += 1;
                                        }
                                    }
                                }
                                _ if target_field.as_deref() == Some(other) => {
                                    return Err(parse_err(format!(
                                        "Only geohashes of type string supported for field [{other}]"
                                    )));
                                }
                                _ if matches!(opt.value, ArenaValue::Null) => {}
                                _ => {
                                    return Err(QuorixError::Parsing {
                                        reason: format!(
                                            "[_geo_distance] does not support [{other}]"
                                        ),
                                        line: Some(1),
                                        col: geo_sort_option_col(raw_body, other),
                                        caused_by: None,
                                    });
                                }
                            },
                        }
                    }
                    let Some(target_field) = target_field else {
                        return Err(illegal("Geo distance sorting needs at least one point."));
                    };
                    if points.is_empty() {
                        return Err(illegal("Geo distance sorting needs at least one point."));
                    }
                    match validation {
                        quorix_query::GeoValidationMethod::Strict => {
                            let shown =
                                quorix_search::quorix_painless::stdlib_math::java_double_to_string;
                            for p in &points {
                                if !quorix_index::mapping::geo_point::is_valid_lat(p.lat) {
                                    return Err(QuorixError::ParseException {
                                        reason: format!(
                                            "illegal latitude value [{}] for [GeoDistanceSort] for field [{target_field}].",
                                            shown(p.lat)
                                        ),
                                        caused_by: None,
                                    });
                                }
                                if !quorix_index::mapping::geo_point::is_valid_lon(p.lon) {
                                    return Err(QuorixError::ParseException {
                                        reason: format!(
                                            "illegal longitude value [{}] for [GeoDistanceSort] for field [{target_field}].",
                                            shown(p.lon)
                                        ),
                                        caused_by: None,
                                    });
                                }
                            }
                        }
                        quorix_query::GeoValidationMethod::Coerce => {
                            for p in &mut points {
                                let (lat, lon) = quorix_index::mapping::geo_point::normalize_point(
                                    p.lat, p.lon, true, true,
                                );
                                *p = GeoPoint::new(lat, lon);
                            }
                        }
                        quorix_query::GeoValidationMethod::IgnoreMalformed => {}
                    }
                    let mut geo = GeoDistanceSortSpec::new(target_field.clone(), points[0]);
                    geo.points = points;
                    if let Some(unit) = opts.get("unit").and_then(ArenaValue::as_str) {
                        geo.unit = GeoDistanceUnit::parse(unit).map_err(|e| match e {
                            QuorixError::Parsing { reason, .. } => illegal(reason),
                            other => other,
                        })?;
                    }
                    if let Some(dt) = opts.get("distance_type").and_then(ArenaValue::as_str) {
                        geo.distance_type = GeoDistanceType::parse(dt)?;
                    }
                    if let Some(ignore) = opts.get("ignore_unmapped").and_then(ArenaValue::as_bool)
                    {
                        geo.ignore_unmapped = ignore;
                    }
                    let mut geo_spec = SortSpec::geo_distance(geo);
                    if let Some(order) = opts.get("order").and_then(ArenaValue::as_str) {
                        geo_spec = geo_spec.with_order(parse_order(order)?);
                    }
                    if let Some(mode) = opts.get("mode").and_then(ArenaValue::as_str) {
                        match mode.to_ascii_lowercase().as_str() {
                            "min" => geo_spec = geo_spec.with_mode(SortMode::Min),
                            "max" => geo_spec = geo_spec.with_mode(SortMode::Max),
                            "sum" => {
                                return Err(illegal(
                                    "sort_mode [sum] isn't supported for sorting by geo distance",
                                ));
                            }
                            "avg" => geo_spec = geo_spec.with_mode(SortMode::Avg),
                            "median" => geo_spec = geo_spec.with_mode(SortMode::Median),
                            _ => {}
                        }
                    } else if geo_spec.order == SortOrder::Desc {
                        geo_spec = geo_spec.with_mode(SortMode::Max);
                    }
                    out.push(geo_spec);
                    continue;
                }
                let mut spec = spec_for_name(field.key);
                match &field.value {
                    ArenaValue::Str(order) => spec = spec.with_order(parse_order(order)?),
                    ArenaValue::Object(opts) => {
                        check_sort_options(field.key, opts)?;
                        match opts.get("order") {
                            None => {}
                            Some(ArenaValue::Str(order)) => {
                                spec = spec.with_order(parse_order(order).map_err(|_| {
                                    field_error(
                                        "field_sort",
                                        "order",
                                        &format!(
                                            "No enum constant org.opensearch.search.sort.SortOrder.{}",
                                            order.to_ascii_uppercase()
                                        ),
                                    )
                                })?);
                            }
                            Some(_) => {
                                return Err(field_error(
                                    "field_sort",
                                    "order",
                                    "order doesn't support values of this type",
                                ));
                            }
                        }
                        if let Some(missing) = opts.get("missing") {
                            spec = spec.with_missing(match missing {
                                ArenaValue::Str("_first") => SortMissing::First,
                                ArenaValue::Str("_last") | ArenaValue::Null => SortMissing::Last,
                                other => SortMissing::Custom(scalar_to_sort_value(other, None)?),
                            });
                        }
                        if let Some(mode) = opts.get("mode").and_then(ArenaValue::as_str) {
                            spec = spec.with_mode(match mode.to_ascii_lowercase().as_str() {
                                "min" => SortMode::Min,
                                "max" => SortMode::Max,
                                "sum" => SortMode::Sum,
                                "avg" => SortMode::Avg,
                                "median" => SortMode::Median,
                                _ => {
                                    return Err(field_error(
                                        "field_sort",
                                        "mode",
                                        &format!("Unknown SortMode [{mode}]"),
                                    ));
                                }
                            });
                        }
                        if let Some(unmapped_type) = opts.get("unmapped_type") {
                            let ArenaValue::Str(type_name) = unmapped_type else {
                                return Err(parse_err("[unmapped_type] must be a string"));
                            };
                            if !field.key.starts_with('_') {
                                unmapped_sort_fields.insert(field.key.to_owned());
                                spec.unmapped_type = Some((*type_name).to_owned());
                            }
                        }
                        if let Some(numeric_type) = opts.get("numeric_type") {
                            let ArenaValue::Str(kind) = numeric_type else {
                                return Err(parse_err("[numeric_type] must be a string"));
                            };
                            let kind = kind.to_ascii_lowercase();
                            if !matches!(kind.as_str(), "long" | "double" | "date" | "date_nanos") {
                                return Err(parse_err(format!(
                                    "invalid value for [numeric_type], must be [long, double, date, date_nanos], got {kind}"
                                )));
                            }
                            spec.numeric_type = Some(kind);
                        }
                        if let Some(nested_val) = opts.get("nested") {
                            let ArenaValue::Object(nested_obj) = nested_val else {
                                return Err(parse_err("[sort.nested] must be an object"));
                            };
                            let path = nested_obj
                                .get("path")
                                .and_then(ArenaValue::as_str)
                                .ok_or_else(|| parse_err("[sort.nested] requires [path]"))?;
                            let mut nested_spec = quorix_search::NestedSortSpec::new(path);
                            if let Some(filter_val) = nested_obj.get("filter") {
                                let mut qbytes = Vec::new();
                                write_arena_value(&mut qbytes, filter_val);
                                let filter_query = parse_query_dsl_bytes(&qbytes)?;
                                nested_spec.filter = Some(filter_query);
                            }
                            if let Some(max_c) = nested_obj
                                .get("max_children")
                                .and_then(ArenaValue::as_number)
                                .and_then(|n| n.as_u64())
                                .and_then(|v| usize::try_from(v).ok())
                                && max_c > 0
                            {
                                nested_spec.max_children = Some(max_c);
                            }
                            spec = spec.with_nested(nested_spec);
                        } else if let Some(path) =
                            opts.get("nested_path").and_then(ArenaValue::as_str)
                        {
                            // The older spelling of `nested`.
                            let mut nested_spec = quorix_search::NestedSortSpec::new(path);
                            if let Some(filter_val) = opts.get("nested_filter") {
                                let mut qbytes = Vec::new();
                                write_arena_value(&mut qbytes, filter_val);
                                nested_spec.filter = Some(parse_query_dsl_bytes(&qbytes)?);
                            }
                            spec = spec.with_nested(nested_spec);
                        }
                    }
                    _ => return Err(parse_err("malformed sort clause")),
                }
                out.push(spec);
            }
        }
        _ => return Err(parse_err("malformed sort clause")),
    }
    Ok(())
}

/// Rejects unknown options of a field sort.
fn check_sort_options(field: &str, options: &DedupObject<'_>) -> QuorixResult<()> {
    const FIELD_OPTIONS: &[&str] = &[
        "order",
        "missing",
        "mode",
        "unmapped_type",
        "nested",
        "nested_path",
        "nested_filter",
        "numeric_type",
    ];
    let (name, known) = if field == "_score" {
        ("_score", &["order"][..])
    } else {
        ("field_sort", FIELD_OPTIONS)
    };
    match options.iter().find(|o| !known.contains(&o.key)) {
        Some(option) => Err(parse_err(format!(
            "[{name}] unknown field [{}]",
            option.key
        ))),
        None => Ok(()),
    }
}

/// The value of an option was rejected for `reason`.
fn field_error(object: &str, field: &str, reason: &str) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("[{object}] failed to parse field [{field}]"),
        line: None,
        col: None,
        caused_by: Some(Box::new(CausedBy::new(
            "illegal_argument_exception",
            reason,
        ))),
    }
}

/// Parses `slice`. Without `max` the slice is the whole result, which is `None`.
fn parse_slice_value(value: &ArenaValue<'_>) -> QuorixResult<Option<SliceQuery>> {
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[slice] must be an object"));
    };
    let mut field = "_id".to_owned();
    let (mut id, mut max) = (None, None);
    for entry in obj.iter() {
        let number = || {
            scalar_number(&entry.value)
                .filter(|n| n.abs() <= f64::from(i32::MAX))
                .map(|n| n.trunc() as i64)
                .ok_or_else(|| parse_err(format!("[slice] failed to parse field [{}]", entry.key)))
        };
        match entry.key {
            "field" => {
                entry
                    .value
                    .as_str()
                    .ok_or_else(|| parse_err("[slice] failed to parse field [field]"))?
                    .clone_into(&mut field);
            }
            "id" => id = Some(number()?),
            "max" => max = Some(number()?),
            other => return Err(parse_err(format!("[slice] unknown field [{other}]"))),
        }
    }
    let failed = |name: &str, reason: &str| field_error("slice", name, reason);
    let id = id.unwrap_or(-1);
    if id < 0 && obj.get("id").is_some() {
        return Err(failed("id", "id must be greater than or equal to 0"));
    }
    let Some(max) = max else {
        return Ok(None);
    };
    if max <= 1 {
        return Err(failed("max", "max must be greater than 1"));
    }
    if id >= max {
        return Err(failed("max", "max must be greater than id"));
    }
    Ok(Some(SliceQuery {
        field,
        id: u32::try_from(id).unwrap_or(u32::MAX),
        max: u32::try_from(max).unwrap_or(u32::MAX),
        shards: None,
        layout: None,
    }))
}

fn parse_collapse_value(
    value: &ArenaValue<'_>,
    max_clause_count: usize,
) -> QuorixResult<CollapseSpec> {
    let ArenaValue::Object(obj) = value else {
        let token = match value {
            ArenaValue::Str(_) => "VALUE_STRING",
            ArenaValue::Number(_) => "VALUE_NUMBER",
            ArenaValue::Bool(_) => "VALUE_BOOLEAN",
            ArenaValue::Null => "VALUE_NULL",
            _ => return Err(parse_err("[collapse] must be an object")),
        };
        return Err(parse_err(format!(
            "Unknown key for a {token} in [collapse]."
        )));
    };
    let mut field = None;
    let mut inner_hits = Vec::new();
    let mut max_concurrent_group_searches = None;
    for entry in obj.iter() {
        match (entry.key, &entry.value) {
            ("field", ArenaValue::Str("")) => {
                return Err(QuorixError::Parsing {
                    reason: "[collapse] failed to parse field [field]".to_owned(),
                    line: None,
                    col: None,
                    caused_by: Some(Box::new(quorix_common::CausedBy::new(
                        "illegal_argument_exception",
                        "field name is null or empty",
                    ))),
                });
            }
            ("field", ArenaValue::Str(name)) => field = Some((*name).to_owned()),
            ("inner_hits", ArenaValue::Array(items)) => {
                for item in items.iter() {
                    inner_hits.push(parse_group_hits(item, max_clause_count)?);
                }
            }
            ("inner_hits", item) => inner_hits.push(parse_group_hits(item, max_clause_count)?),
            ("max_concurrent_group_searches", ArenaValue::Number(num)) => {
                let raw = num.as_raw_str();
                let parsed = raw.parse::<i64>().map_err(|_| QuorixError::Parsing {
                    reason: "[collapse] failed to parse field [max_concurrent_group_searches]"
                        .to_owned(),
                    line: None,
                    col: None,
                    caused_by: Some(Box::new(quorix_common::CausedBy::new(
                        "illegal_argument_exception",
                        format!("For input string: \"{raw}\""),
                    ))),
                })?;
                if parsed <= 0 {
                    return Err(QuorixError::Parsing {
                        reason: "[collapse] failed to parse field [max_concurrent_group_searches]"
                            .to_owned(),
                        line: None,
                        col: None,
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            "maxConcurrentGroupRequests` must be positive",
                        ))),
                    });
                }
                max_concurrent_group_searches = Some(usize::try_from(parsed).unwrap_or(usize::MAX));
            }
            ("field" | "max_concurrent_group_searches", _) => {
                return Err(parse_err(format!(
                    "[collapse] {} doesn't support values of this type",
                    entry.key
                )));
            }
            (other, _) => {
                return Err(parse_err(format!("[collapse] unknown field [{other}]")));
            }
        }
    }
    Ok(CollapseSpec {
        field: field.ok_or_else(|| parse_err("[collapse] requires [field]"))?,
        inner_hits,
        max_concurrent_group_searches,
    })
}

/// Parses one `collapse.inner_hits` entry: the options of a search without a query.
fn parse_group_hits(
    value: &ArenaValue<'_>,
    max_clause_count: usize,
) -> QuorixResult<(String, ParsedSearch)> {
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[collapse.inner_hits] must be an object"));
    };
    let (name, parsed) =
        parse_hit_options(obj, max_clause_count).map_err(wrap_collapse_inner_hits_error)?;
    let name = name.ok_or_else(|| illegal("Field name cannot be null"))?;
    Ok((name, parsed))
}

/// A rejected `collapse.inner_hits` is reported as a failure of the field around the cause.
fn wrap_collapse_inner_hits_error(err: QuorixError) -> QuorixError {
    let x_content = |reason: &str| CausedBy::new("x_content_parse_exception", reason);
    let cause = match &err {
        QuorixError::Parsing { reason, .. } if reason == "Invalid token in the inner collapse" => {
            x_content("[inner_hits] failed to parse field [collapse]")
                .with_cause(CausedBy::new("parsing_exception", reason))
        }
        QuorixError::Parsing { reason, .. } if reason.starts_with("[inner_hits] ") => {
            x_content(reason)
        }
        QuorixError::IllegalArgument { reason }
            if reason.starts_with("[size] parameter cannot be negative")
                || reason.starts_with("[from] parameter cannot be negative") =>
        {
            let field = if reason.starts_with("[size]") {
                "size"
            } else {
                "from"
            };
            x_content(&format!("[inner_hits] failed to parse field [{field}]")).with_cause(
                CausedBy::new(
                    "illegal_argument_exception",
                    format!("illegal {field} value, at least 0 or higher"),
                ),
            )
        }
        other => {
            let inner = crate::server::err_to_http_envelope(other).error;
            CausedBy::new(inner.error_type, inner.reason)
        }
    };
    QuorixError::Parsing {
        reason: "[collapse] failed to parse field [inner_hits]".to_owned(),
        line: None,
        col: None,
        caused_by: Some(Box::new(cause)),
    }
}

/// Parses the `inner_hits` object of a `nested`, `has_child` or `has_parent` query with the
/// parser of the search body: sorting, `_source`, `fields`, `highlight` and the other options
/// mean the same as in a search.
pub(crate) fn parse_inner_hits_body(
    body: &str,
    max_clause_count: usize,
) -> QuorixResult<ParsedSearch> {
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(body.as_bytes(), &mut pool)?;
    parse_hit_options(&doc.root, max_clause_count).map(|(_, parsed)| parsed)
}

/// An inner collapse is `{"field": "<name>"}` and nothing else.
fn is_inner_collapse(value: &ArenaValue<'_>) -> bool {
    let ArenaValue::Object(obj) = value else {
        return false;
    };
    let mut entries = obj.iter();
    matches!(
        (entries.next(), entries.next()),
        (Some(entry), None) if entry.key == "field" && matches!(entry.value, ArenaValue::Str(_))
    )
}

/// The search options of an `inner_hits` object, with its optional `name`.
fn parse_hit_options(
    obj: &DedupObject<'_>,
    max_clause_count: usize,
) -> QuorixResult<(Option<String>, ParsedSearch)> {
    const OPTIONS: &[&str] = &[
        "from",
        "size",
        "explain",
        "version",
        "seq_no_primary_term",
        "track_scores",
        "stored_fields",
        "docvalue_fields",
        "fields",
        "script_fields",
        "sort",
        "_source",
        "highlight",
        "collapse",
    ];
    let mut name = None;
    let mut body = b"{".to_vec();
    for entry in obj.iter() {
        match entry.key {
            "name" => name = entry.value.as_str().map(str::to_owned),
            "ignore_unmapped" => {}
            "collapse" if !is_inner_collapse(&entry.value) => {
                return Err(parse_err("Invalid token in the inner collapse"));
            }
            option if OPTIONS.contains(&option) => {
                if body.len() > 1 {
                    body.push(b',');
                }
                write_key(&mut body, option);
                write_arena_value(&mut body, &entry.value);
            }
            other => return Err(parse_err(format!("[inner_hits] unknown field [{other}]"))),
        }
    }
    body.push(b'}');
    let mut parsed = parse_search_request_with_limit(&body, &BTreeMap::new(), max_clause_count)?;
    if obj.get("size").is_none() {
        parsed.request.size = 3;
    }
    Ok((name, parsed))
}

/// Parses `rescore`: one clause or an array of clauses that run one after the other.
fn parse_rescore_value(value: &ArenaValue<'_>) -> QuorixResult<Vec<RescoreClause>> {
    match value {
        ArenaValue::Array(items) => items.iter().map(parse_rescore_clause).collect(),
        other => Ok(vec![parse_rescore_clause(other)?]),
    }
}

fn parse_rescore_clause(value: &ArenaValue<'_>) -> QuorixResult<RescoreClause> {
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[rescore] must be an object or array"));
    };
    let mut window_size = 10_usize;
    let mut query: Option<&ArenaValue<'_>> = None;
    for entry in obj.iter() {
        match (entry.key, &entry.value) {
            ("window_size", value) => {
                window_size = scalar_number(value)
                    .and_then(|n| usize::try_from(n as i64).ok())
                    .ok_or_else(|| parse_err("[window_size] must be a non-negative integer"))?;
            }
            ("query", value) => query = Some(value),
            (other, ArenaValue::Object(_)) => {
                return Err(parse_err(format!("unknown field [{other}]")));
            }
            (other, _) => {
                return Err(parse_err(format!("rescore doesn't support [{other}]")));
            }
        }
    }
    let Some(query) = query else {
        return Err(parse_err("missing rescore type"));
    };
    let ArenaValue::Object(query_obj) = query else {
        return Err(parse_err("[rescore.query] must be an object"));
    };
    let mut rescore_query = None;
    let mut query_weight = 1.0_f32;
    let mut rescore_query_weight = 1.0_f32;
    let mut score_mode = RescoreMode::Total;
    for entry in query_obj.iter() {
        let weight = || {
            scalar_number(&entry.value)
                .map(|n| n as f32)
                .ok_or_else(|| parse_err(format!("[query] failed to parse field [{}]", entry.key)))
        };
        match entry.key {
            "rescore_query" => {
                let mut bytes = Vec::new();
                write_arena_value(&mut bytes, &entry.value);
                rescore_query = Some(parse_query_bytes_compat(&bytes)?);
            }
            "query_weight" => query_weight = weight()?,
            "rescore_query_weight" => rescore_query_weight = weight()?,
            "score_mode" => {
                let name = entry.value.as_str().unwrap_or_default();
                score_mode = match name.to_ascii_lowercase().as_str() {
                    "total" => RescoreMode::Total,
                    "multiply" => RescoreMode::Multiply,
                    "avg" => RescoreMode::Avg,
                    "max" => RescoreMode::Max,
                    "min" => RescoreMode::Min,
                    _ => {
                        return Err(field_error(
                            "query",
                            "score_mode",
                            &format!("illegal score_mode [{name}]"),
                        ));
                    }
                };
            }
            other => return Err(parse_err(format!("[query] unknown field [{other}]"))),
        }
    }
    Ok(RescoreClause {
        window_size,
        query: rescore_query
            .ok_or_else(|| parse_err("[rescore.query] requires [rescore_query]"))?,
        query_weight,
        rescore_query_weight,
        score_mode,
    })
}

/// Number of a JSON number or numeric string.
fn scalar_number(value: &ArenaValue<'_>) -> Option<f64> {
    match value {
        ArenaValue::Number(n) => n.as_f64(),
        ArenaValue::Str(s) => s.parse().ok(),
        _ => None,
    }
}

fn parse_url_sort(raw: &str) -> QuorixResult<Vec<SortSpec>> {
    let mut out = Vec::new();
    for part in csv(raw) {
        match part.split_once(':') {
            Some((name, order)) => out.push(spec_for_name(name).with_order(parse_order(order)?)),
            None => out.push(spec_for_name(&part)),
        }
    }
    Ok(out)
}

fn parse_script_from_arena(value: &ArenaValue<'_>) -> QuorixResult<quorix_query::ScriptSpec> {
    match value {
        ArenaValue::Str(src) => {
            let spec = quorix_query::ScriptSpec::painless(*src);
            spec.validate()?;
            Ok(spec)
        }
        ArenaValue::Object(obj) => {
            let mut spec = quorix_query::ScriptSpec::default();
            for entry in obj.iter() {
                match entry.key {
                    "source" | "inline" => {
                        let s = entry
                            .value
                            .as_str()
                            .ok_or_else(|| parse_err("script [source] must be a string"))?;
                        spec.source = s.to_owned();
                    }
                    "lang" => {
                        let s = entry
                            .value
                            .as_str()
                            .ok_or_else(|| parse_err("script [lang] must be a string"))?;
                        spec.lang = s.to_owned();
                    }
                    "params" => {
                        let ArenaValue::Object(params_obj) = &entry.value else {
                            return Err(parse_err("script [params] must be an object"));
                        };
                        for p in params_obj.iter() {
                            spec.params
                                .insert(p.key.to_owned(), arena_to_script_param(&p.value));
                        }
                    }
                    _ => {}
                }
            }
            spec.validate()?;
            Ok(spec)
        }
        _ => Err(parse_err("[script] must be a string or object")),
    }
}

fn arena_to_script_param(value: &ArenaValue<'_>) -> quorix_query::ScriptParam {
    match value {
        ArenaValue::Null => quorix_query::ScriptParam::Null,
        ArenaValue::Bool(b) => quorix_query::ScriptParam::Bool(*b),
        ArenaValue::Number(num) => {
            if let Some(i) = num.as_i64() {
                quorix_query::ScriptParam::Int(i)
            } else if let Some(f) = num.as_f64() {
                quorix_query::ScriptParam::Float(f)
            } else {
                quorix_query::ScriptParam::Null
            }
        }
        ArenaValue::Str(s) => quorix_query::ScriptParam::String((*s).to_owned()),
        ArenaValue::Array(items) => {
            let mut all_numeric = !items.is_empty();
            let mut floats = Vec::with_capacity(items.len());
            for item in items.iter() {
                match item {
                    ArenaValue::Number(n) => {
                        if let Some(f) = n.as_f64() {
                            floats.push(f as f32);
                        } else if let Some(i) = n.as_i64() {
                            floats.push(i as f32);
                        } else {
                            all_numeric = false;
                            break;
                        }
                    }
                    _ => {
                        all_numeric = false;
                        break;
                    }
                }
            }
            if all_numeric {
                quorix_query::ScriptParam::FloatArray(floats)
            } else {
                quorix_query::ScriptParam::Array(items.iter().map(arena_to_script_param).collect())
            }
        }
        ArenaValue::Object(obj) => {
            let mut map = std::collections::BTreeMap::new();
            for entry in obj.iter() {
                map.insert(entry.key.to_owned(), arena_to_script_param(&entry.value));
            }
            quorix_query::ScriptParam::Object(map)
        }
    }
}

fn docvalue_fields(value: &ArenaValue<'_>) -> QuorixResult<Vec<DocValueFieldSpec>> {
    let ArenaValue::Array(items) = value else {
        return Err(parse_err("[docvalue_fields] must be an array"));
    };
    let mut out = Vec::new();
    for item in items.iter() {
        match item {
            ArenaValue::Str(name) => out.push(DocValueFieldSpec::new(*name)),
            ArenaValue::Object(obj) => {
                let field = obj
                    .get("field")
                    .and_then(ArenaValue::as_str)
                    .ok_or_else(|| parse_err("[docvalue_fields] object requires [field]"))?;
                let mut spec = DocValueFieldSpec::new(field);
                if let Some(fmt) = obj.get("format").and_then(ArenaValue::as_str) {
                    spec = spec.with_format(fmt);
                }
                out.push(spec);
            }
            _ => {
                return Err(parse_err(
                    "[docvalue_fields] entries must be strings or objects",
                ));
            }
        }
    }
    Ok(out)
}

/// Parses the body `suggest` object: an optional global `text` plus one named suggester clause
/// per remaining key.
fn parse_suggest_value(value: &ArenaValue<'_>) -> QuorixResult<quorix_search::SuggestRequest> {
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[suggest] must be an object"));
    };
    let mut request = quorix_search::SuggestRequest::default();
    for entry in obj.iter() {
        match (entry.key, &entry.value) {
            ("text", ArenaValue::Str(text)) => request.text = Some((*text).to_owned()),
            ("text", _) => return Err(parse_err("[suggest] [text] must be a string")),
            (name, ArenaValue::Object(_)) => {
                let mut bytes = Vec::new();
                write_arena_value(&mut bytes, &entry.value);
                let mut json: serde_json::Value = serde_json::from_slice(&bytes)
                    .map_err(|e| parse_err(format!("[suggest] [{name}] is malformed: {e}")))?;
                let mut completion = None;
                let mut term = None;
                let phrase = match json.as_object_mut() {
                    Some(map) => {
                        for (key, value) in map.iter() {
                            let scalar = !value.is_object() && !value.is_null();
                            if scalar && !matches!(key.as_str(), "text" | "prefix" | "regex") {
                                return Err(parse_err(format!(
                                    "suggestion does not support [{key}]"
                                )));
                            }
                        }
                        completion = map
                            .remove("completion")
                            .map(|v| crate::suggest_parse::parse_completion_suggester(&v))
                            .transpose()?;
                        term = map
                            .remove("term")
                            .map(|v| crate::suggest_parse::parse_term_suggester(&v))
                            .transpose()?;
                        map.remove("phrase")
                            .map(|v| crate::suggest_parse::parse_phrase_suggester(&v))
                            .transpose()?
                    }
                    None => None,
                };
                let mut clause: quorix_search::SuggestClause = serde_json::from_value(json)
                    .map_err(|e| parse_err(format!("[suggest] [{name}] is malformed: {e}")))?;
                clause.phrase = phrase;
                clause.completion = completion;
                clause.term = term;
                if quorix_search::suggester_kind(&clause).is_none() {
                    return Err(illegal(format!(
                        "suggester [{name}] must specify one of [completion], [term], or [phrase]"
                    )));
                }
                request.suggest.insert(name.to_owned(), clause);
            }
            (name, _) => {
                return Err(parse_err(format!("[suggest] [{name}] must be an object")));
            }
        }
    }
    Ok(request)
}

/// Adds the term suggester implied by the `suggest_field` + `suggest_text` (or `q`) URL
/// parameters, named after the field like OpenSearch does.
fn add_url_term_suggester(
    params: &BTreeMap<String, String>,
    suggest: &mut Option<quorix_search::SuggestRequest>,
) -> QuorixResult<()> {
    let Some(field) = params.get("suggest_field") else {
        return Ok(());
    };
    let Some(text) = params.get("suggest_text").or_else(|| params.get("q")) else {
        return Ok(());
    };
    let mut term = serde_json::json!({ "field": field });
    if let Some(mode) = params.get("suggest_mode") {
        term["suggest_mode"] = serde_json::Value::String(mode.clone());
    }
    if let Some(size) = params.get("suggest_size") {
        term["size"] = serde_json::Value::from(parse_usize_param("suggest_size", size)?);
    }
    let clause = quorix_search::SuggestClause {
        text: Some(text.clone()),
        prefix: None,
        regex: None,
        completion: None,
        term: Some(crate::suggest_parse::parse_term_suggester(&term)?),
        phrase: None,
    };
    suggest
        .get_or_insert_with(Default::default)
        .suggest
        .insert(field.clone(), clause);
    Ok(())
}

const IGNORED_KEYS: &[&str] = &[
    "profile",
    "_name",
    "preference",
    "routing",
    "search_type",
    "request_cache",
    "batched_reduce_size",
    "stored_fields_none",
];

fn query_bytes_from_value(value: &ArenaValue<'_>) -> QuorixResult<Vec<u8>> {
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[query] must be an object"));
    };
    if obj.is_empty() {
        return Err(illegal("query malformed, empty clause found"));
    }
    let mut out = Vec::with_capacity(128);
    write_arena_value(&mut out, value);
    Ok(out)
}

pub(crate) fn query_from_q(params: &BTreeMap<String, String>) -> QuorixResult<Option<Vec<u8>>> {
    let Some(q) = params.get("q") else {
        return Ok(None);
    };
    let trimmed = q.trim();
    if trimmed == "*:*" || trimmed == "*" {
        return Ok(Some(b"{\"match_all\":{}}".to_vec()));
    }
    // The `q` URL parameter is a `query_string` query whose `df`, `default_operator`, `analyzer`,
    // `analyze_wildcard` and `lenient` parameters become the matching query options.
    let mut out = Vec::new();
    out.extend_from_slice(b"{\"query_string\":{\"query\":");
    write_json_str(&mut out, q);
    if let Some(df) = params.get("df") {
        out.extend_from_slice(b",\"default_field\":");
        write_json_str(&mut out, df);
    }
    if let Some(op) = params.get("default_operator") {
        out.extend_from_slice(b",\"default_operator\":");
        write_json_str(&mut out, &op.to_ascii_lowercase());
    }
    if let Some(analyzer) = params.get("analyzer") {
        out.extend_from_slice(b",\"analyzer\":");
        write_json_str(&mut out, analyzer);
    }
    for flag in ["analyze_wildcard", "lenient"] {
        if let Some(v) = params.get(flag) {
            let on = v.is_empty() || v == "true";
            out.extend_from_slice(format!(",\"{flag}\":{on}").as_bytes());
        }
    }
    out.extend_from_slice(b"}}");
    Ok(Some(out))
}

fn parse_track_total_hits(value: &ArenaValue<'_>) -> QuorixResult<(TrackTotalHits, bool)> {
    match value {
        ArenaValue::Bool(true) => Ok((TrackTotalHits::Accurate, false)),
        ArenaValue::Bool(false) => Ok((TrackTotalHits::Count(1), true)),
        ArenaValue::Number(n) => {
            Ok((
                match n.as_i64() {
                    Some(-1) => TrackTotalHits::Accurate,
                    Some(v) if v >= 0 => TrackTotalHits::Count(v as u64),
                    Some(v) => {
                        return Err(illegal(format!(
                            "[track_total_hits] parameter must be positive or equals to -1, got {v}"
                        )));
                    }
                    None => TrackTotalHits::Count(n.as_u64().ok_or_else(|| {
                        illegal("[track_total_hits] must be a non-negative integer")
                    })?),
                },
                false,
            ))
        }
        ArenaValue::Str(text) => parse_track_total_hits_param(text),
        _ => Err(parse_err("[track_total_hits] must be a boolean or integer")),
    }
}

fn parse_track_total_hits_param(raw: &str) -> QuorixResult<(TrackTotalHits, bool)> {
    match raw {
        "" | "true" => Ok((TrackTotalHits::Accurate, false)),
        "false" => Ok((TrackTotalHits::Count(1), true)),
        "-1" => Ok((TrackTotalHits::Accurate, false)),
        n => match n.parse::<i64>() {
            Ok(v) if v < 0 => Err(illegal(format!(
                "[track_total_hits] parameter must be positive or equals to -1, got {v}"
            ))),
            Ok(v) => Ok((TrackTotalHits::Count(v as u64), false)),
            Err(_) => Err(QuorixError::Parsing {
                reason: format!("__number_format: For input string: \"{n}\""),
                line: None,
                col: None,
                caused_by: None,
            }),
        },
    }
}

/// Parses a `_search` body plus URL parameters into a [`ParsedSearch`].
///
/// URL parameters (`q`, `df`, `from`, `size`, `sort`, `_source`, `_source_includes`,
/// `_source_excludes`, `track_total_hits`, `track_scores`, `explain`, `timeout`,
/// `terminate_after`, ...) take precedence over body values, matching OpenSearch.
pub fn parse_search_request(
    body: &[u8],
    params: &BTreeMap<String, String>,
) -> QuorixResult<ParsedSearch> {
    parse_search_request_with_limit(body, params, DEFAULT_BOOL_MAX_CLAUSE_COUNT)
}

/// Parses a `_search` body plus URL parameters enforcing a live
/// `indices.query.bool.max_clause_count` limit.
pub fn parse_search_request_with_limit(
    body: &[u8],
    params: &BTreeMap<String, String>,
    max_clause_count: usize,
) -> QuorixResult<ParsedSearch> {
    let mut pool = DocArenaPool::new();
    let mut request = SearchRequest::new(
        "_search",
        quorix_query::parse_query_dsl("{\"match_all\":{}}")?,
    );
    let mut omit_total = false;

    let trimmed = body.trim_ascii();
    let mut query_bytes: Option<Vec<u8>> = None;
    let mut aggs_bytes: Option<Vec<u8>> = None;
    let mut post_filter_bytes: Option<Vec<u8>> = None;
    let mut search_after_value: Option<Vec<u8>> = None;
    let mut search_pipeline: Option<String> = None;
    let mut profile = false;
    let mut highlight: Option<quorix_query::HighlightRequest> = None;
    let mut collapse: Option<CollapseSpec> = None;
    let mut unmapped_sort_fields: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut source_explicit = false;
    let mut version = false;
    let mut seq_no_primary_term = false;
    let mut indices_boost: Vec<(String, f32)> = Vec::new();
    let mut fetch_fields: Vec<crate::fetch_fields::FieldAndFormat> = Vec::new();
    let mut terminate_after: Option<u64> = None;
    let mut ltr_log_specs: Vec<crate::ltr_sltr::HttpLtrLogSpec> = Vec::new();
    let mut semantic_highlighting_batch = false;
    let mut rerank_ext_json: Option<String> = None;
    let mut suggest: Option<quorix_search::SuggestRequest> = None;
    let mut total_in_body = false;
    let mut timeout_in_body = false;
    let mut slice = None;
    if !trimmed.is_empty() {
        let doc = crate::sax::parser::parse_document_strict(trimmed, &mut pool)?;
        source_explicit = doc.root.get("_source").is_some();
        timeout_in_body = doc.root.get("timeout").is_some();
        total_in_body = doc.root.get("track_total_hits").is_some();
        apply_body(
            &doc.root,
            trimmed,
            &mut request,
            &mut omit_total,
            &mut query_bytes,
            &mut aggs_bytes,
            &mut post_filter_bytes,
            &mut search_after_value,
            &mut search_pipeline,
            &mut profile,
            &mut unmapped_sort_fields,
            &mut version,
            &mut seq_no_primary_term,
            &mut indices_boost,
            &mut fetch_fields,
            &mut terminate_after,
            &mut ltr_log_specs,
            &mut semantic_highlighting_batch,
            &mut rerank_ext_json,
        )?;
        // `search_after` needs final `sort` specs; reparse its slot with the resolved sort.
        if let Some(ArenaValue::Array(items)) = doc.root.get("search_after") {
            let specs = request.sort.clone();
            if specs.is_empty() {
                return Err(illegal("Sort must contain at least one field."));
            }
            let mut cursor = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                cursor.push(scalar_to_sort_value(item, specs.get(i))?);
            }
            request.search_after = Some(cursor);
        }
        if let Some(value) = doc.root.get("pit") {
            let ArenaValue::Object(obj) = value else {
                return Err(parse_err("[pit] must be an object"));
            };
            let mut id = None;
            let mut keep_alive = None;
            for field in obj.iter() {
                let slot = match field.key {
                    "id" => &mut id,
                    "keep_alive" => &mut keep_alive,
                    other => {
                        return Err(parse_err(format!(
                            "{}[pit] unknown field [{other}]",
                            crate::sax::parser::XCONTENT_PARSE_PREFIX
                        )));
                    }
                };
                *slot = Some(field.value.as_str().map(str::to_owned).ok_or_else(|| {
                    parse_err(format!(
                        "{}[pit] {} doesn't support values of this type",
                        crate::sax::parser::XCONTENT_PARSE_PREFIX,
                        field.key
                    ))
                })?);
            }
            let id = id.ok_or_else(|| illegal("point int time id is not provided"))?;
            request.pit = Some(PitReference { id, keep_alive });
        }
        if let Some(value) = doc.root.get("highlight") {
            let mut bytes = Vec::new();
            crate::json_out::write_arena_value(&mut bytes, value);
            highlight = Some(quorix_query::parse_highlight_request_bytes(&bytes)?);
        }
        if let Some(value) = doc.root.get("collapse") {
            collapse = Some(parse_collapse_value(value, max_clause_count)?);
        }
        if let Some(value) = doc.root.get("rescore") {
            request.rescore = parse_rescore_value(value)?;
        }
        if let Some(value) = doc.root.get("slice") {
            slice = parse_slice_value(value)?;
        }
        if let Some(value) = doc.root.get("suggest") {
            suggest = Some(parse_suggest_value(value)?);
        }
    }
    add_url_term_suggester(params, &mut suggest)?;

    if let Some(q) = query_from_q(params)? {
        query_bytes = Some(q);
    }
    let suggest_only = suggest.is_some() && query_bytes.is_none() && aggs_bytes.is_none();
    let has_query = query_bytes.is_some();
    let mut range_checks = Vec::new();
    if let Some(bytes) = query_bytes {
        validate_bool_clause_limit_bytes(&bytes, max_clause_count)?;
        range_checks = crate::range_strict::collect(&bytes);
        request.query = parse_query_bytes_compat(&bytes)?;
    }
    let aggs = match aggs_bytes {
        Some(bytes) => {
            range_checks.extend(crate::range_strict::collect_aggs(&bytes));
            Some(parse_aggs_bytes(&bytes)?)
        }
        None => None,
    };
    let post_filter = match post_filter_bytes {
        Some(bytes) => {
            validate_bool_clause_limit_bytes(&bytes, max_clause_count)?;
            Some(parse_query_dsl_bytes(&bytes)?)
        }
        None => None,
    };

    apply_params(params, &mut request, &mut omit_total)?;
    // The best score first is what a search does without a sort: its hits show no sort values.
    if let [only] = request.sort.as_slice()
        && only.field == SortField::Score
        && only.order == SortOrder::Desc
    {
        request.sort.clear();
        if request.search_after.is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "Sort must contain at least one field.".to_owned(),
            });
        }
    }
    match params.get("search_type").map(String::as_str) {
        None | Some("query_then_fetch") => {}
        Some("dfs_query_then_fetch") => request.dfs_statistics = true,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("No search type for [{other}]"),
            });
        }
    }
    if params.contains_key("_source")
        || params.contains_key("_source_includes")
        || params.contains_key("_source_include")
        || params.contains_key("_source_excludes")
        || params.contains_key("_source_exclude")
    {
        source_explicit = true;
    }
    // OpenSearch defaults `_source` off whenever `script_fields` are requested without an
    // explicit `_source` filter in the body or URL parameters.
    if !request.script_fields.is_empty() && !source_explicit {
        request.source_filter = SourceFilter::None;
    }
    if let Some(sp) = params.get("search_pipeline") {
        search_pipeline = Some(sp.clone());
    }
    let verbose_pipeline = match params.get("verbose_pipeline") {
        Some(v) => parse_bool_param("verbose_pipeline", v)?,
        None => false,
    };
    if let Some(v) = params.get("profile") {
        profile = parse_bool_param("profile", v)?;
    }
    if let Some(v) = params.get("version") {
        version = parse_bool_param("version", v)?;
    }
    if let Some(v) = params.get("seq_no_primary_term") {
        seq_no_primary_term = parse_bool_param("seq_no_primary_term", v)?;
    }
    if let Some(v) = params.get("terminate_after") {
        terminate_after = Some(parse_usize_param("terminate_after", v)? as u64);
    }
    if let Some(v) = params.get("rest_total_hits_as_int")
        && parse_bool_param("rest_total_hits_as_int", v)?
        && !omit_total
        && let TrackTotalHits::Count(n) = request.track_total_hits
    {
        if total_in_body || params.contains_key("track_total_hits") {
            return Err(illegal(format!(
                "[rest_total_hits_as_int] cannot be used if the tracking of total hits is not accurate, got {n}"
            )));
        }
        request.track_total_hits = TrackTotalHits::Accurate;
    }
    let limited_total = (total_in_body || params.contains_key("track_total_hits"))
        && request.track_total_hits != TrackTotalHits::Accurate;
    if has_query {
        crate::inner_hits_check::check(&request.query, max_clause_count)?;
    }
    if let Some(ext_json) = rerank_ext_json {
        request.pipeline_source.rerank_ext_json = Some(ext_json);
        request.pipeline_source.search_source_json =
            Some(String::from_utf8_lossy(trimmed).into_owned());
    }
    let timeout_off =
        request.timeout.is_none() && (timeout_in_body || params.contains_key("timeout"));
    Ok(ParsedSearch {
        request,
        timeout_off,
        has_query,
        slice,
        omit_total,
        limited_total,
        aggs,
        post_filter,
        search_pipeline,
        verbose_pipeline,
        profile,
        highlight,
        collapse,
        unmapped_sort_fields,
        version,
        seq_no_primary_term,
        indices_boost,
        fetch_fields,
        terminate_after,
        suggest,
        suggest_only,
        range_checks,
        ltr_log_specs,
        semantic_highlighting_batch,
        sltr_queries: quorix_query::sltr::parsed(),
        percolate: None,
    })
}

/// Returns the raw byte slice of a unique top-level JSON object field value, left-padded with
/// spaces (preserving newlines) so downstream parser errors keep the request's `line`/`col`.
fn raw_object_field_value_padded(body: &[u8], target_key: &str) -> Option<Vec<u8>> {
    fn skip_ws(body: &[u8], mut i: usize) -> usize {
        while i < body.len() && body[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    }
    fn skip_string(body: &[u8], mut i: usize) -> Option<usize> {
        if body.get(i) != Some(&b'"') {
            return None;
        }
        i += 1;
        while i < body.len() {
            match body[i] {
                b'\\' => i = i.checked_add(2)?,
                b'"' => return Some(i + 1),
                _ => i += 1,
            }
        }
        None
    }
    fn skip_value(body: &[u8], i: usize) -> Option<usize> {
        let i = skip_ws(body, i);
        match *body.get(i)? {
            b'"' => skip_string(body, i),
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut pos = i;
                while pos < body.len() {
                    match body[pos] {
                        b'"' => pos = skip_string(body, pos)?,
                        b'{' | b'[' => {
                            depth += 1;
                            pos += 1;
                        }
                        b'}' | b']' => {
                            depth -= 1;
                            pos += 1;
                            if depth == 0 {
                                return Some(pos);
                            }
                        }
                        _ => pos += 1,
                    }
                }
                None
            }
            _ => {
                let mut pos = i;
                while pos < body.len()
                    && !matches!(body[pos], b',' | b'}' | b']')
                    && !body[pos].is_ascii_whitespace()
                {
                    pos += 1;
                }
                (pos > i).then_some(pos)
            }
        }
    }

    let mut i = skip_ws(body, 0);
    if body.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(body, i + 1);
    let mut found: Option<(usize, usize)> = None;
    while i < body.len() && body[i] != b'}' {
        let key_start = i + 1;
        let key_end_quote = skip_string(body, i)?;
        let key = std::str::from_utf8(body.get(key_start..key_end_quote - 1)?).ok()?;
        i = skip_ws(body, key_end_quote);
        if body.get(i) != Some(&b':') {
            return None;
        }
        let val_start = skip_ws(body, i + 1);
        let val_end = skip_value(body, val_start)?;
        if key == target_key {
            if found.is_some() {
                return None;
            }
            found = Some((val_start, val_end));
        }
        i = skip_ws(body, val_end);
        if body.get(i) == Some(&b',') {
            i = skip_ws(body, i + 1);
        }
    }
    let (val_start, val_end) = found?;
    let mut padded = Vec::with_capacity(val_end);
    for &b in &body[..val_start] {
        padded.push(if b == b'\n' { b'\n' } else { b' ' });
    }
    padded.extend_from_slice(&body[val_start..val_end]);
    Some(padded)
}

#[allow(clippy::too_many_arguments)]
fn apply_body(
    root: &DedupObject<'_>,
    raw_body: &[u8],
    request: &mut SearchRequest,
    omit_total: &mut bool,
    query_bytes: &mut Option<Vec<u8>>,
    aggs_bytes: &mut Option<Vec<u8>>,
    post_filter_bytes: &mut Option<Vec<u8>>,
    _search_after: &mut Option<Vec<u8>>,
    search_pipeline: &mut Option<String>,
    profile: &mut bool,
    unmapped_sort_fields: &mut std::collections::BTreeSet<String>,
    version: &mut bool,
    seq_no_primary_term: &mut bool,
    indices_boost: &mut Vec<(String, f32)>,
    fetch_fields: &mut Vec<crate::fetch_fields::FieldAndFormat>,
    terminate_after: &mut Option<u64>,
    ltr_log_specs: &mut Vec<crate::ltr_sltr::HttpLtrLogSpec>,
    semantic_highlighting_batch: &mut bool,
    rerank_ext_json: &mut Option<String>,
) -> QuorixResult<()> {
    for field in root.iter() {
        let key = field.key;
        let value = &field.value;
        match key {
            "query" => {
                *query_bytes = Some(query_bytes_from_value(value)?);
            }
            "aggs" | "aggregations" => {
                let ArenaValue::Object(obj) = value else {
                    return Err(parse_err(format!("[{key}] must be an object")));
                };
                if obj.is_empty() {
                    continue;
                }
                if let Some(padded) = raw_object_field_value_padded(raw_body, key) {
                    *aggs_bytes = Some(padded);
                } else {
                    let mut buf = Vec::with_capacity(128);
                    write_arena_value(&mut buf, value);
                    *aggs_bytes = Some(buf);
                }
            }
            "post_filter" => {
                *post_filter_bytes = Some(query_bytes_from_value(value)?);
            }
            "from" => {
                request.from = non_negative_int(value, "from")?;
            }
            "size" => {
                request.size = non_negative_int(value, "size")?;
            }
            "sort" => {
                let mut specs = Vec::new();
                match value {
                    ArenaValue::Array(items) => {
                        for item in items.iter() {
                            parse_sort_value(item, raw_body, &mut specs, unmapped_sort_fields)?;
                        }
                    }
                    other => parse_sort_value(other, raw_body, &mut specs, unmapped_sort_fields)?,
                }
                request.sort = specs;
            }
            "search_after" => {}
            "min_score" => {
                if let Some(s) = value.as_str() {
                    let parsed = s.trim().parse::<f32>().map_err(|_| {
                        parse_err(format!("__number_format: For input string: \"{s}\""))
                    })?;
                    request.min_score = Some(parsed);
                } else {
                    request.min_score = Some(
                        value
                            .as_number()
                            .and_then(|n| n.as_f64())
                            .ok_or_else(|| parse_err("[min_score] must be a number"))?
                            as f32,
                    );
                }
            }
            "track_total_hits" => {
                let (tth, omit) = parse_track_total_hits(value)?;
                request.track_total_hits = tth;
                *omit_total = omit;
            }
            "track_scores" => {
                request.track_scores = value
                    .as_bool()
                    .ok_or_else(|| parse_err("[track_scores] must be a boolean"))?;
            }
            "_source" => {
                request.source_filter = parse_source_value(value)?;
                request.source_requested = true;
            }
            "stored_fields" => request.stored_fields = Some(string_list(value, "stored_fields")?),
            "docvalue_fields" => request.docvalue_fields = docvalue_fields(value)?,
            "stats" => {
                let ArenaValue::Array(items) = value else {
                    return Err(parse_err("[stats] must be an array of strings"));
                };
                for item in items.iter() {
                    if !matches!(item, ArenaValue::Str(_)) {
                        return Err(parse_err("[stats] must be an array of strings"));
                    }
                }
            }
            "ext" => {
                let ArenaValue::Object(obj) = value else {
                    return Err(parse_err("[ext] must be an object"));
                };
                for entry in obj.iter() {
                    if entry.key == "ltr_log" {
                        *ltr_log_specs = crate::ltr_sltr::parse_ltr_log_ext(&entry.value)?;
                    } else if entry.key == "semantic_highlighting_batch" {
                        *semantic_highlighting_batch = match &entry.value {
                            ArenaValue::Bool(b) => *b,
                            ArenaValue::Str(s) => s.eq_ignore_ascii_case("true"),
                            other => {
                                return Err(parse_err(format!(
                                    "ext.semantic_highlighting_batch must be a boolean, got token [{}]",
                                    match other {
                                        ArenaValue::Object(_) => "START_OBJECT",
                                        ArenaValue::Array(_) => "START_ARRAY",
                                        ArenaValue::Number(_) => "VALUE_NUMBER_INT",
                                        ArenaValue::Null => "VALUE_NULL",
                                        _ => "UNKNOWN",
                                    }
                                )));
                            }
                        };
                    } else if entry.key == "rerank" {
                        let ArenaValue::Object(_) = entry.value else {
                            return Err(parse_err("[rerank] must be an object"));
                        };
                        let mut buf = Vec::with_capacity(64);
                        write_arena_value(&mut buf, &entry.value);
                        *rerank_ext_json = Some(String::from_utf8_lossy(&buf).into_owned());
                    } else {
                        return Err(parse_err(format!(
                            "Unknown search_ext_builder name [{}]",
                            entry.key
                        )));
                    }
                }
            }
            "terminate_after" => {
                let n = match value {
                    ArenaValue::Number(num) => num
                        .as_i64()
                        .or_else(|| num.as_f64().map(|f| f as i64))
                        .ok_or_else(|| parse_err("[terminate_after] must be an integer"))?,
                    ArenaValue::Str(s) => {
                        s.parse::<i64>().map_err(|_| QuorixError::IllegalArgument {
                            reason: format!("For input string: \"{s}\""),
                        })?
                    }
                    _ => return Err(parse_err("[terminate_after] must be an integer")),
                };
                *terminate_after = Some(if n < 0 { 0 } else { n as u64 });
            }
            "fields" => {
                let ArenaValue::Array(items) = value else {
                    return Err(parse_err("[fields] must be an array"));
                };
                for item in items.iter() {
                    match item {
                        ArenaValue::Str(s) => {
                            request.fields.push((*s).to_owned());
                            fetch_fields.push(crate::fetch_fields::FieldAndFormat {
                                field: (*s).to_owned(),
                                format: None,
                            });
                        }
                        ArenaValue::Object(obj) => {
                            if obj.get("field").is_none() {
                                return Err(illegal("Required [field]"));
                            }
                            for entry in obj.iter() {
                                if !matches!(entry.key, "field" | "format") {
                                    return Err(parse_err(format!(
                                        "[fields] unknown field [{}]",
                                        entry.key
                                    )));
                                }
                            }
                            if let Some(ArenaValue::Str(field)) = obj.get("field") {
                                request.fields.push((*field).to_owned());
                                fetch_fields.push(crate::fetch_fields::FieldAndFormat {
                                    field: (*field).to_owned(),
                                    format: match obj.get("format") {
                                        Some(ArenaValue::Str(fmt)) => Some((*fmt).to_owned()),
                                        _ => None,
                                    },
                                });
                            }
                        }
                        ArenaValue::Number(_) | ArenaValue::Bool(_) => {}
                        _ => return Err(parse_err("[fields] entries must be strings or objects")),
                    }
                }
            }
            "derived" => {
                let ArenaValue::Object(obj) = value else {
                    return Err(parse_err("[derived] must be an object"));
                };
                for entry in obj.iter() {
                    let ArenaValue::Object(spec_obj) = &entry.value else {
                        return Err(parse_err("[derived] entry must be an object"));
                    };
                    let type_str = spec_obj
                        .get("type")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| parse_err("[derived] entry requires [type]"))?;
                    let field_type = quorix_index::DerivedFieldType::parse(type_str)?;
                    let script_val = spec_obj
                        .get("script")
                        .ok_or_else(|| parse_err("[derived] entry requires [script]"))?;
                    let script_spec = parse_script_from_arena(script_val)?;
                    let mut def =
                        quorix_index::DerivedFieldSpec::new(field_type, script_spec.source);
                    def.script.lang = script_spec.lang;
                    if let Some(ArenaValue::Str(pf)) = spec_obj.get("prefilter_field") {
                        def.prefilter_field = Some((*pf).to_owned());
                    }
                    if let Some(ArenaValue::Str(fmt)) = spec_obj.get("format") {
                        def.format = Some((*fmt).to_owned());
                    }
                    if let Some(ArenaValue::Bool(ign)) = spec_obj.get("ignore_malformed") {
                        def.ignore_malformed = *ign;
                    }
                    if let Some(ArenaValue::Object(props)) = spec_obj.get("properties") {
                        for prop in props.iter() {
                            let ty = prop.value.as_str().ok_or_else(|| {
                                parse_err("[properties] values can only be strings")
                            })?;
                            def.properties.insert(prop.key.to_owned(), ty.to_owned());
                        }
                    }
                    def.validate(entry.key)?;
                    request.derived.insert(entry.key.to_owned(), def);
                }
            }
            "script_fields" => {
                let ArenaValue::Object(obj) = value else {
                    return Err(parse_err("[script_fields] must be an object"));
                };
                for entry in obj.iter() {
                    let ArenaValue::Object(spec_obj) = &entry.value else {
                        return Err(parse_err("[script_fields] entry must be an object"));
                    };
                    let script_val = spec_obj
                        .get("script")
                        .ok_or_else(|| parse_err("[script_fields] entry requires [script]"))?;
                    request
                        .script_fields
                        .insert(entry.key.to_owned(), parse_script_from_arena(script_val)?);
                }
            }
            "explain" => {
                request.explain = value
                    .as_bool()
                    .ok_or_else(|| illegal("[explain] must be a boolean"))?;
            }
            "timeout" => {
                let raw = value
                    .as_str()
                    .ok_or_else(|| parse_err("[timeout] must be a duration string"))?;
                request.timeout = parse_timeout(raw)?;
            }
            "search_pipeline" => {
                if let ArenaValue::Object(_) = value {
                    let mut buf = Vec::with_capacity(128);
                    write_arena_value(&mut buf, value);
                    let json = String::from_utf8(buf)
                        .map_err(|_| parse_err("[search_pipeline] must be valid UTF-8"))?;
                    quorix_search::SearchPipelineDefinition::parse(
                        "_ad_hoc_pipeline",
                        json.as_bytes(),
                    )?;
                    *search_pipeline = Some(format!("{INLINE_PIPELINE_MARK}{json}"));
                } else {
                    let raw = value.as_str().ok_or_else(|| {
                        parse_err("[search_pipeline] must be a string or an object")
                    })?;
                    *search_pipeline = Some(raw.to_owned());
                }
            }
            "profile" => {
                *profile = value
                    .as_bool()
                    .ok_or_else(|| illegal("[profile] must be a boolean"))?;
            }
            "version" => {
                *version = value
                    .as_bool()
                    .ok_or_else(|| parse_err("[version] must be a boolean"))?;
            }
            "seq_no_primary_term" => {
                *seq_no_primary_term = value
                    .as_bool()
                    .ok_or_else(|| parse_err("[seq_no_primary_term] must be a boolean"))?;
            }
            "indices_boost" => match value {
                ArenaValue::Array(items) => {
                    for item in items.iter() {
                        let ArenaValue::Object(obj) = item else {
                            return Err(parse_err("[indices_boost] entries must be objects"));
                        };
                        for entry in obj.iter() {
                            let boost = entry
                                .value
                                .as_number()
                                .and_then(|n| n.as_f64())
                                .ok_or_else(|| {
                                    parse_err("[indices_boost] boost value must be a number")
                                })?;
                            indices_boost.push((entry.key.to_owned(), boost as f32));
                        }
                    }
                }
                ArenaValue::Object(obj) => {
                    for entry in obj.iter() {
                        let boost = entry
                            .value
                            .as_number()
                            .and_then(|n| n.as_f64())
                            .ok_or_else(|| {
                                parse_err("[indices_boost] boost value must be a number")
                            })?;
                        indices_boost.push((entry.key.to_owned(), boost as f32));
                    }
                }
                _ => {
                    return Err(parse_err("[indices_boost] must be an array or object"));
                }
            },
            "highlight" | "collapse" | "rescore" | "pit" | "slice" | "suggest" => {}
            "runtime_mappings" => {
                return Err(parse_err(
                    "Unknown key for a START_OBJECT in [runtime_mappings].",
                ));
            }
            k if IGNORED_KEYS.contains(&k) => {}
            other => {
                return Err(parse_err(format!(
                    "Unknown key for a {} in [{other}].",
                    match value {
                        ArenaValue::Object(_) => "START_OBJECT",
                        ArenaValue::Array(_) => "START_ARRAY",
                        ArenaValue::Str(_) => "VALUE_STRING",
                        ArenaValue::Number(_) => "VALUE_NUMBER",
                        ArenaValue::Bool(_) => "VALUE_BOOLEAN",
                        ArenaValue::Null => "VALUE_NULL",
                    }
                )));
            }
        }
    }
    Ok(())
}

fn apply_params(
    params: &BTreeMap<String, String>,
    request: &mut SearchRequest,
    omit_total: &mut bool,
) -> QuorixResult<()> {
    if let Some(v) = params.get("from") {
        request.from = parse_non_negative_param("from", v)?;
    }
    if let Some(v) = params.get("size") {
        request.size = parse_non_negative_param("size", v)?;
    }
    if let Some(v) = params.get("batched_reduce_size") {
        let n = parse_i64_param("batched_reduce_size", v)?;
        if n < 2 {
            return Err(illegal("batchedReduceSize must be >= 2"));
        }
    }
    if let Some(v) = params.get("pre_filter_shard_size") {
        let n = parse_i64_param("pre_filter_shard_size", v)?;
        if n < 1 {
            return Err(illegal("preFilterShardSize must be >= 1"));
        }
    }
    if let Some(v) = params.get("sort") {
        request.sort = parse_url_sort(v)?;
    }
    if let Some(v) = params.get("track_total_hits") {
        let (tth, omit) = parse_track_total_hits_param(v)?;
        request.track_total_hits = tth;
        *omit_total = omit;
    }
    if let Some(v) = params.get("track_scores") {
        request.track_scores = parse_bool_param("track_scores", v)?;
    }
    if let Some(v) = params.get("explain") {
        request.explain = parse_bool_param("explain", v)?;
    }
    if let Some(v) = params.get("timeout") {
        request.timeout = parse_timeout(v)?;
    }
    if params.contains_key("_source")
        || params.contains_key("_source_includes")
        || params.contains_key("_source_include")
        || params.contains_key("_source_excludes")
        || params.contains_key("_source_exclude")
    {
        request.source_filter = source_filter_from_params(params, SourceFilter::All);
        request.source_requested = true;
        if let SourceFilter::Filtered { includes, excludes } = &request.source_filter
            && let Some(both) = includes.iter().find(|inc| excludes.contains(inc))
        {
            return Err(illegal(format!(
                "The same entry [{both}] cannot be both included and excluded in _source."
            )));
        }
    }
    if let Some(v) = params.get("stored_fields") {
        request.stored_fields = Some(csv(v));
    }
    if let Some(v) = params.get("docvalue_fields") {
        request.docvalue_fields = csv(v).into_iter().map(DocValueFieldSpec::new).collect();
    }
    Ok(())
}

/// Derives a [`SourceFilter`] from `_source`, `_source_includes`, and `_source_excludes` URL
/// parameters, falling back to `default` when none are present.
#[must_use]
pub fn source_filter_from_params(
    params: &BTreeMap<String, String>,
    default: SourceFilter,
) -> SourceFilter {
    let mut filter = match params.get("_source").map(String::as_str) {
        None => default,
        Some("" | "true") => SourceFilter::All,
        Some("false") => SourceFilter::None,
        Some(list) => SourceFilter::Filtered {
            includes: csv(list),
            excludes: Vec::new(),
        },
    };
    let inc = params
        .get("_source_includes")
        .or_else(|| params.get("_source_include"));
    let exc = params
        .get("_source_excludes")
        .or_else(|| params.get("_source_exclude"));
    if inc.is_some() || exc.is_some() {
        let (mut includes, mut excludes) = match std::mem::take(&mut filter) {
            SourceFilter::Filtered { includes, excludes } => (includes, excludes),
            _ => (Vec::new(), Vec::new()),
        };
        if let Some(v) = inc {
            includes = csv(v);
        }
        if let Some(v) = exc {
            excludes = csv(v);
        }
        filter = SourceFilter::Filtered { includes, excludes };
    }
    filter
}

/// Parses a `_count` body plus URL parameters.
pub fn parse_count_request(
    body: &[u8],
    params: &BTreeMap<String, String>,
) -> QuorixResult<ParsedCount> {
    parse_count_request_with_limit(body, params, DEFAULT_BOOL_MAX_CLAUSE_COUNT)
}

/// Parses a `_count` body plus URL parameters enforcing a live
/// `indices.query.bool.max_clause_count` limit.
pub fn parse_count_request_with_limit(
    body: &[u8],
    params: &BTreeMap<String, String>,
    max_clause_count: usize,
) -> QuorixResult<ParsedCount> {
    let mut pool = DocArenaPool::new();
    let mut query_bytes: Option<Vec<u8>> = None;
    let mut timeout = None;
    let mut terminate_after: Option<u64> = None;
    let trimmed = body.trim_ascii();
    if !trimmed.is_empty() {
        let doc = crate::sax::parser::parse_document_strict(trimmed, &mut pool)?;
        for field in doc.root.iter() {
            match field.key {
                "query" => {
                    query_bytes = Some(query_bytes_from_value(&field.value)?);
                }
                "terminate_after" => {
                    let n = non_negative_int(&field.value, "terminate_after")?;
                    terminate_after = Some(n as u64);
                }
                other => {
                    return Err(parse_err(format!("request does not support [{other}]")));
                }
            }
        }
    }
    if let Some(q) = query_from_q(params)? {
        query_bytes = Some(q);
    }
    if let Some(v) = params.get("timeout") {
        timeout = parse_timeout(v)?;
    }
    if let Some(v) = params.get("terminate_after") {
        terminate_after = Some(parse_usize_param("terminate_after", v)? as u64);
    }
    let query = match query_bytes {
        Some(bytes) => {
            validate_bool_clause_limit_bytes(&bytes, max_clause_count)?;
            parse_query_dsl_bytes(&bytes)?
        }
        None => quorix_query::parse_query_dsl("{\"match_all\":{}}")?,
    };
    let mut request = CountRequest::new(query);
    request.timeout = timeout;
    Ok(ParsedCount {
        request,
        terminate_after,
    })
}

/// Validates that every `bool` query in canonical JSON query bytes has at most
/// `max_clause_count` combined `must` / `filter` / `should` / `must_not` clauses.
pub fn validate_bool_clause_limit_bytes(
    query_bytes: &[u8],
    max_clause_count: usize,
) -> QuorixResult<()> {
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(query_bytes, &mut pool)?;
    validate_bool_clause_limit_object(&doc.root, max_clause_count)
}

fn validate_bool_clause_limit_object(
    obj: &DedupObject<'_>,
    max_clause_count: usize,
) -> QuorixResult<()> {
    for field in obj.iter() {
        if field.key == "bool"
            && let ArenaValue::Object(bool_obj) = &field.value
        {
            let mut clause_count = 0usize;
            for clause_field in bool_obj.iter() {
                if matches!(clause_field.key, "must" | "filter" | "should" | "must_not") {
                    clause_count = clause_count.saturating_add(match &clause_field.value {
                        ArenaValue::Array(items) => items.len(),
                        ArenaValue::Object(_) => 1,
                        _ => 0,
                    });
                }
            }
            if clause_count > max_clause_count {
                return Err(illegal(format!(
                    "too_many_clauses: maxClauseCount is set to {max_clause_count}; \
                     [bool] query has {clause_count} clauses. \
                     Increase [indices.query.bool.max_clause_count] to allow more than {max_clause_count} clauses"
                )));
            }
        }
        validate_bool_clause_limit_value(&field.value, max_clause_count)?;
    }
    Ok(())
}

fn validate_bool_clause_limit_value(
    value: &ArenaValue<'_>,
    max_clause_count: usize,
) -> QuorixResult<()> {
    match value {
        ArenaValue::Object(obj) => validate_bool_clause_limit_object(obj, max_clause_count),
        ArenaValue::Array(items) => {
            for item in items {
                validate_bool_clause_limit_value(item, max_clause_count)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// _msearch
// ---------------------------------------------------------------------------------------------

/// One `_msearch` header + body pair.
#[derive(Debug, Clone)]
pub struct MsearchItem {
    /// Index expression from the header (`index`), or `None` to use the URL default.
    pub index: Option<String>,
    /// Header-level URL parameter overrides (`ignore_unavailable`, `allow_no_indices`, ...).
    pub params: BTreeMap<String, String>,
    /// Raw search body line (may be `{}`).
    pub body: Vec<u8>,
}

/// Keys that the header of a search in `_msearch` may have, beside the index.
const MSEARCH_HEADER_KEYS: &[(&str, &str)] = &[
    ("search_type", "searchType"),
    ("ccs_minimize_roundtrips", "ccsMinimizeRoundtrips"),
    ("request_cache", "requestCache"),
    ("preference", "preference"),
    ("routing", "routing"),
    (
        "allow_partial_search_results",
        "allow_partial_search_results",
    ),
    ("expand_wildcards", "expandWildcards"),
    ("ignore_unavailable", "ignoreUnavailable"),
    ("allow_no_indices", "allowNoIndices"),
    ("ignore_throttled", "ignoreThrottled"),
    ("cancel_after_time_interval", "cancelAfterTimeInterval"),
    ("phase_took", "phase_took"),
];

/// Splits an `_msearch` NDJSON payload into header/body pairs. An empty first line is skipped,
/// any other empty line is a header without keys, and a header after the last search is dropped.
pub fn parse_msearch_items(payload: &[u8]) -> QuorixResult<Vec<MsearchItem>> {
    let mut rest = payload;
    let mut next_line = || -> QuorixResult<Option<&[u8]>> {
        if rest.is_empty() {
            return Ok(None);
        }
        let end = rest
            .iter()
            .position(|b| *b == b'\n')
            .ok_or_else(|| illegal("The msearch request must be terminated by a newline [\n]"))?;
        let line = &rest[..end];
        rest = &rest[end + 1..];
        Ok(Some(line))
    };
    let mut items = Vec::new();
    let mut pool = DocArenaPool::new();
    let mut first = true;
    while let Some(header_line) = next_line()? {
        if std::mem::take(&mut first) && header_line.is_empty() {
            continue;
        }
        let mut index: Option<String> = None;
        let mut params = BTreeMap::new();
        if !header_line.trim_ascii().is_empty() {
            let header = parse_document_dedup(header_line, &mut pool)?;
            for field in header.root.iter() {
                if matches!(field.key, "index" | "indices") {
                    index = Some(string_list(&field.value, "index")?.join(","));
                    continue;
                }
                let Some((name, _)) = MSEARCH_HEADER_KEYS
                    .iter()
                    .find(|(name, other)| field.key == *name || field.key == *other)
                else {
                    return Err(illegal(format!(
                        "key [{}] is not supported in the metadata section",
                        field.key
                    )));
                };
                let value = match &field.value {
                    ArenaValue::Str(s) => (*s).to_owned(),
                    ArenaValue::Bool(b) => b.to_string(),
                    ArenaValue::Number(n) => n.as_raw_str().to_owned(),
                    ArenaValue::Array(_) => string_list(&field.value, name)?.join(","),
                    _ => continue,
                };
                params.insert((*name).to_owned(), value);
            }
        }
        let Some(body) = next_line()? else {
            break;
        };
        if body.trim_ascii().is_empty() {
            return Err(QuorixError::Parsing {
                reason: "Expected [START_OBJECT] but found [null]".to_owned(),
                line: Some(1),
                col: Some(0),
                caused_by: None,
            });
        }
        items.push(MsearchItem {
            index,
            params,
            body: body.to_vec(),
        });
    }
    Ok(items)
}

// ---------------------------------------------------------------------------------------------
// Compatibility query rewrites & stored script resolution
// ---------------------------------------------------------------------------------------------

fn decode_base64_standard(input: &str) -> Option<Vec<u8>> {
    let bytes = input.trim().as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let val = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    for (chunk_idx, chunk) in bytes.chunks(4).enumerate() {
        let last = chunk_idx == bytes.len() / 4 - 1;
        let c0 = val(chunk[0])?;
        let c1 = val(chunk[1])?;
        if chunk[2] == b'=' && chunk[3] == b'=' {
            if !last {
                return None;
            }
            out.push((c0 << 2) | (c1 >> 4));
        } else {
            let c2 = val(chunk[2])?;
            if chunk[3] == b'=' {
                if !last {
                    return None;
                }
                out.push((c0 << 2) | (c1 >> 4));
                out.push((c1 << 4) | (c2 >> 2));
            } else {
                let c3 = val(chunk[3])?;
                out.push((c0 << 2) | (c1 >> 4));
                out.push((c1 << 4) | (c2 >> 2));
                out.push((c2 << 6) | c3);
            }
        }
    }
    Some(out)
}

fn rewrite_compat_query_value(value: &serde_json::Value) -> Option<serde_json::Value> {
    let obj = value.as_object()?;
    if obj.len() == 1
        && let Some(wrapper) = obj.get("wrapper")
    {
        let encoded = wrapper.get("query").and_then(serde_json::Value::as_str)?;
        let decoded = decode_base64_standard(encoded)?;
        let inner: serde_json::Value = serde_json::from_slice(&decoded).ok()?;
        return Some(rewrite_compat_query_value(&inner).unwrap_or(inner));
    }
    // Recursively rewrite child queries inside compound clauses.
    let mut out = serde_json::Map::new();
    for (k, v) in obj {
        let rewritten = match v {
            serde_json::Value::Array(items) => serde_json::Value::Array(
                items
                    .iter()
                    .map(|item| rewrite_compat_query_value(item).unwrap_or_else(|| item.clone()))
                    .collect(),
            ),
            serde_json::Value::Object(_) => {
                rewrite_compat_query_value(v).unwrap_or_else(|| v.clone())
            }
            other => other.clone(),
        };
        out.insert(k.clone(), rewritten);
    }
    Some(serde_json::Value::Object(out))
}

fn parse_query_bytes_compat(bytes: &[u8]) -> QuorixResult<Query> {
    match parse_query_dsl_bytes(bytes) {
        Ok(query) => Ok(query),
        Err(original) => {
            if let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes)
                && let Some(rewritten) = rewrite_compat_query_value(&value)
                && rewritten != value
                && let Ok(serialized) = serde_json::to_vec(&rewritten)
                && let Ok(query) = parse_query_dsl_bytes(&serialized)
            {
                return Ok(query);
            }
            Err(original)
        }
    }
}

/// Whether the text can name a stored script; keeps other requests from being parsed twice.
fn names_a_stored_script(body: &[u8]) -> bool {
    body.windows(4).any(|w| w == b"\"id\"") && body.windows(7).any(|w| w == b"script\"")
}

/// Rewrites stored-script references in `body` using `engine`, failing if a referenced script
/// was kept raw because this version cannot read it.
pub(crate) fn rewrite_stored_scripts(
    engine: &crate::engine::SingleNodeEngine,
    body: &[u8],
) -> QuorixResult<Option<Vec<u8>>> {
    let err_slot = std::cell::RefCell::new(None);
    let rewritten =
        rewrite_stored_scripts_in_body(body, &|id| match engine.try_get_stored_script(id) {
            Ok(record) => record.map(|r| (r.lang, r.source)),
            Err(err) => {
                err_slot.borrow_mut().get_or_insert(err);
                None
            }
        })?;
    if let Some(err) = err_slot.into_inner() {
        return Err(err);
    }
    Ok(rewritten)
}

/// Rewrites stored-script `{"id": "...", "params": {...}}` objects in a search request body
/// into inline `{"source": "...", "lang": "...", "params": {...}}` specs so the query/script
/// engines can compile them.
pub fn rewrite_stored_scripts_in_body<F>(body: &[u8], lookup: &F) -> QuorixResult<Option<Vec<u8>>>
where
    F: Fn(&str) -> Option<(String, String)>,
{
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    if !names_a_stored_script(body) {
        return Ok(None);
    }
    let mut value: serde_json::Value =
        serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse JSON: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut changed = false;
    rewrite_script_objects(&mut value, lookup, &mut changed);
    if !changed {
        return Ok(None);
    }
    serde_json::to_vec(&value)
        .map(Some)
        .map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize rewritten search body: {err}"),
            caused_by: None,
        })
}

/// Id of a stored script that the request names and nobody has stored: after
/// [`rewrite_stored_scripts_in_body`] every script object that was found has lost its `id`.
pub(crate) fn missing_stored_script(body: &[u8]) -> Option<String> {
    fn find(value: &serde_json::Value) -> Option<String> {
        match value {
            serde_json::Value::Object(map) => map.iter().find_map(|(key, value)| {
                let script = matches!(
                    key.as_str(),
                    "script"
                        | "minimum_should_match_script"
                        | "init_script"
                        | "map_script"
                        | "combine_script"
                        | "reduce_script"
                ) && value.as_object().is_some_and(|script| {
                    script
                        .keys()
                        .all(|k| matches!(k.as_str(), "id" | "lang" | "params" | "options"))
                });
                match value.get("id").and_then(serde_json::Value::as_str) {
                    Some(id) if script => Some(id.to_owned()),
                    _ => find(value),
                }
            }),
            serde_json::Value::Array(items) => items.iter().find_map(find),
            _ => None,
        }
    }
    if !names_a_stored_script(body) {
        return None;
    }
    find(&serde_json::from_slice(body).ok()?)
}

fn rewrite_script_objects<F>(value: &mut serde_json::Value, lookup: &F, changed: &mut bool)
where
    F: Fn(&str) -> Option<(String, String)>,
{
    match value {
        serde_json::Value::Object(map) => {
            for key in [
                "script",
                "minimum_should_match_script",
                "init_script",
                "map_script",
                "combine_script",
                "reduce_script",
            ] {
                if let Some(serde_json::Value::Object(script_obj)) = map.get_mut(key)
                    && let Some(id) = script_obj
                        .get("id")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                    && let Some((lang, source)) = lookup(&id)
                {
                    script_obj.remove("id");
                    script_obj
                        .entry("source".to_owned())
                        .or_insert(serde_json::Value::String(source));
                    script_obj
                        .entry("lang".to_owned())
                        .or_insert(serde_json::Value::String(lang));
                    *changed = true;
                }
            }
            for v in map.values_mut() {
                rewrite_script_objects(v, lookup, changed);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                rewrite_script_objects(item, lookup, changed);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------------------------
// Response formatting
// ---------------------------------------------------------------------------------------------

pub(crate) fn write_shards(
    out: &mut Vec<u8>,
    total: u32,
    skipped: u32,
    failures: &[quorix_common::ShardSearchFailure],
) {
    write_shards_without(out, total, skipped, failures, 0);
}

/// [`write_shards`] when `unavailable` shards of `total` neither ran nor failed.
fn write_shards_without(
    out: &mut Vec<u8>,
    total: u32,
    skipped: u32,
    failures: &[quorix_common::ShardSearchFailure],
    unavailable: u32,
) {
    let failed = u32::try_from(failures.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(b"\"_shards\":{\"total\":");
    write_u64(out, u64::from(total));
    out.extend_from_slice(b",\"successful\":");
    let successful = total.saturating_sub(failed).saturating_sub(unavailable);
    write_u64(out, u64::from(successful));
    out.extend_from_slice(b",\"skipped\":");
    write_u64(out, u64::from(skipped));
    out.extend_from_slice(b",\"failed\":");
    write_u64(out, u64::from(failed));
    if !failures.is_empty() {
        let grouped: Vec<quorix_common::FailedShard> =
            quorix_common::group_shard_failures(failures)
                .into_iter()
                .map(quorix_common::ShardSearchFailure::failed_shard)
                .collect();
        out.extend_from_slice(b",\"failures\":");
        write_fragment(out, &grouped);
    }
    out.push(b'}');
}

fn write_fragment<T: serde::Serialize>(out: &mut Vec<u8>, value: &T) {
    if serde_json::to_writer(&mut *out, value).is_err() {
        out.extend_from_slice(b"null");
    }
}

/// Returns the OpenSearch typed-keys prefix for an aggregation kind (e.g. `sterms`, `avg`,
/// `date_histogram`, `tdigest_percentiles`).
fn agg_typed_keys_prefix(kind: &AggKind) -> &'static str {
    match kind {
        AggKind::Metric(metric) => match metric {
            MetricAggSpec::Percentiles(spec) => match &spec.method {
                PercentileMethod::TDigest { .. } => "tdigest_percentiles",
                PercentileMethod::Hdr { .. } => "hdr_percentiles",
            },
            MetricAggSpec::PercentileRanks(spec) => match &spec.method {
                PercentileMethod::TDigest { .. } => "tdigest_percentile_ranks",
                PercentileMethod::Hdr { .. } => "hdr_percentile_ranks",
            },
            other => other.type_name(),
        },
        AggKind::Terms(_) => "sterms",
        AggKind::MultiTerms(_) => "multi_terms",
        AggKind::RareTerms(_) => "rare_terms",
        AggKind::SignificantTerms(_) => "sigsterms",
        // OpenSearch names both by the result they share.
        AggKind::SignificantText(_) => "sigsterms",
        AggKind::AdjacencyMatrix(_) => "adjacency_matrix",
        AggKind::Histogram(_) => "histogram",
        AggKind::DateHistogram(_) => "date_histogram",
        AggKind::AutoDateHistogram(_) => "auto_date_histogram",
        AggKind::Range(_) => "range",
        AggKind::DateRange(_) => "date_range",
        AggKind::IpRange(_) => "ip_range",
        AggKind::Composite(_) => "composite",
        AggKind::Filter(_) => "filter",
        AggKind::Filters(_) => "filters",
        AggKind::Missing(_) => "missing",
        AggKind::Global(_) => "global",
        AggKind::Sampler(_) | AggKind::DiversifiedSampler(_) => "sampler",
        AggKind::GeoDistance(_) => "geo_distance",
        AggKind::GeohashGrid(_) => "geohash_grid",
        AggKind::GeotileGrid(_) => "geotile_grid",
        AggKind::GeohexGrid(_) => "geohex_grid",
        AggKind::Pipeline(pipe) => match pipe {
            PipelineAggSpec::MinBucket(_) | PipelineAggSpec::MaxBucket(_) => "bucket_metric_value",
            PipelineAggSpec::AvgBucket(_)
            | PipelineAggSpec::SumBucket(_)
            | PipelineAggSpec::CumulativeSum(_)
            | PipelineAggSpec::SerialDiff(_)
            | PipelineAggSpec::MovingFn(_)
            | PipelineAggSpec::BucketScript(_) => "simple_value",
            other => other.type_name(),
        },
        AggKind::Nested(_) => "nested",
        AggKind::ReverseNested(_) => "reverse_nested",
        AggKind::Children(_) => "children",
        AggKind::Parent(_) => "parent",
        AggKind::ScriptedMetric(_) => "scripted_metric",
    }
}

/// Kind of the keys a terms-like aggregation produces, which picks its typed-keys prefix.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TermsKeys {
    Unmapped,
    String,
    Long,
    Double,
    UnsignedLong,
}

fn terms_keys_of(field_type: Option<FieldType>, result: &serde_json::Value) -> TermsKeys {
    match field_type {
        Some(FieldType::UnsignedLong) => TermsKeys::UnsignedLong,
        Some(
            FieldType::Float | FieldType::Double | FieldType::HalfFloat | FieldType::ScaledFloat,
        ) => TermsKeys::Double,
        Some(
            FieldType::Byte
            | FieldType::Short
            | FieldType::Integer
            | FieldType::Long
            | FieldType::Date
            | FieldType::DateNanos
            | FieldType::Boolean
            | FieldType::TokenCount,
        ) => TermsKeys::Long,
        Some(_) => TermsKeys::String,
        None => match result
            .get("buckets")
            .and_then(serde_json::Value::as_array)
            .and_then(|buckets| buckets.first())
            .and_then(|bucket| bucket.get("key"))
        {
            Some(serde_json::Value::String(_)) => TermsKeys::String,
            Some(serde_json::Value::Number(n)) if n.is_f64() => TermsKeys::Double,
            Some(serde_json::Value::Number(_) | serde_json::Value::Bool(_)) => TermsKeys::Long,
            _ => TermsKeys::Unmapped,
        },
    }
}

fn typed_prefix(
    kind: &AggKind,
    result: &serde_json::Value,
    field_type: &dyn Fn(&str) -> Option<FieldType>,
) -> &'static str {
    let (field, names): (&str, [&'static str; 5]) = match kind {
        AggKind::Terms(spec) => (
            &spec.field,
            ["umterms", "sterms", "lterms", "dterms", "ulterms"],
        ),
        AggKind::RareTerms(spec) => (
            &spec.field,
            [
                "umrareterms",
                "srareterms",
                "lrareterms",
                "lrareterms",
                "lrareterms",
            ],
        ),
        AggKind::SignificantTerms(spec) => (
            &spec.field,
            [
                "umsigterms",
                "sigsterms",
                "siglterms",
                "siglterms",
                "siglterms",
            ],
        ),
        _ => return agg_typed_keys_prefix(kind),
    };
    let ft = if field.is_empty() {
        None
    } else {
        field_type(field)
    };
    match terms_keys_of(ft, result) {
        // An aggregation on an unmapped field is typed like one on a string field.
        TermsKeys::Unmapped | TermsKeys::String => names[1],
        TermsKeys::Long => names[2],
        TermsKeys::Double => names[3],
        TermsKeys::UnsignedLong => names[4],
    }
}

fn rename_agg_object(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    tree: &AggTree,
    field_type: &dyn Fn(&str) -> Option<FieldType>,
) {
    let old = std::mem::take(obj);
    for (name, mut value) in old {
        let (new_name, sub_tree) = match tree.get(&name) {
            Some(spec) => (
                format!("{}#{}", typed_prefix(&spec.kind, &value, field_type), name),
                Some(&spec.sub_aggs),
            ),
            None => (name, None),
        };
        if let Some(sub_tree) = sub_tree
            && !sub_tree.is_empty()
            && let serde_json::Value::Object(inner) = &mut value
        {
            if inner.contains_key("buckets") {
                if let Some(buckets) = inner.get_mut("buckets") {
                    match buckets {
                        serde_json::Value::Array(items) => {
                            for item in items {
                                if let serde_json::Value::Object(bucket) = item {
                                    rename_agg_object(bucket, sub_tree, field_type);
                                }
                            }
                        }
                        serde_json::Value::Object(map) => {
                            for bucket in map.values_mut() {
                                if let serde_json::Value::Object(bucket) = bucket {
                                    rename_agg_object(bucket, sub_tree, field_type);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                rename_agg_object(inner, sub_tree, field_type);
            }
        }
        obj.insert(new_name, value);
    }
}

fn inject_top_hits_index_in_object(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    tree: &AggTree,
    default_index: &str,
) {
    for (name, value) in obj.iter_mut() {
        let Some(spec) = tree.get(name) else {
            continue;
        };
        if let AggKind::Metric(MetricAggSpec::TopHits(top)) = &spec.kind {
            let none = top
                .stored_fields
                .as_deref()
                .is_some_and(|f| matches!(f, [only] if only == "_none_"));
            if let Some(hits) = value
                .get_mut("hits")
                .and_then(|h| h.get_mut("hits"))
                .and_then(serde_json::Value::as_array_mut)
            {
                for hit in hits {
                    if let serde_json::Value::Object(hit_obj) = hit {
                        // A nested document has no sequence number of its own.
                        let nested = hit_obj.contains_key("_nested");
                        if nested {
                            hit_obj.remove("_seq_no");
                            hit_obj.remove("_primary_term");
                        }
                        if none {
                            // A nested hit keeps the id of its root document.
                            if !nested {
                                hit_obj.remove("_id");
                                hit_obj.remove("_routing");
                            }
                            hit_obj.remove("_source");
                        }
                        hit_obj
                            .entry("_index".to_owned())
                            .or_insert_with(|| serde_json::Value::String(default_index.to_owned()));
                    }
                }
            }
            continue;
        }
        if spec.sub_aggs.is_empty() {
            continue;
        }
        if let serde_json::Value::Object(inner) = value {
            if let Some(buckets) = inner.get_mut("buckets") {
                match buckets {
                    serde_json::Value::Array(items) => {
                        for item in items {
                            if let serde_json::Value::Object(bucket) = item {
                                inject_top_hits_index_in_object(
                                    bucket,
                                    &spec.sub_aggs,
                                    default_index,
                                );
                            }
                        }
                    }
                    serde_json::Value::Object(map) => {
                        for bucket in map.values_mut() {
                            if let serde_json::Value::Object(bucket) = bucket {
                                inject_top_hits_index_in_object(
                                    bucket,
                                    &spec.sub_aggs,
                                    default_index,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                inject_top_hits_index_in_object(inner, &spec.sub_aggs, default_index);
            }
        }
    }
}

/// Calls `visit` with the value of every `top_hits` aggregation of `obj`, once per bucket.
/// `path` names the aggregation by the names of its ancestors, like `by_tag>top`.
fn visit_top_hits(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    tree: &AggTree,
    path: &str,
    visit: &mut dyn FnMut(&str, &TopHitsSpec, &mut serde_json::Value),
) {
    for (name, value) in obj.iter_mut() {
        let Some(spec) = tree.get(name) else {
            continue;
        };
        let here = if path.is_empty() {
            name.clone()
        } else {
            format!("{path}>{name}")
        };
        if let AggKind::Metric(MetricAggSpec::TopHits(top)) = &spec.kind {
            visit(&here, top, value);
            continue;
        }
        if spec.sub_aggs.is_empty() {
            continue;
        }
        let serde_json::Value::Object(inner) = value else {
            continue;
        };
        match inner.get_mut("buckets") {
            Some(serde_json::Value::Array(items)) => {
                for bucket in items
                    .iter_mut()
                    .filter_map(serde_json::Value::as_object_mut)
                {
                    visit_top_hits(bucket, &spec.sub_aggs, &here, visit);
                }
            }
            Some(serde_json::Value::Object(map)) => {
                for bucket in map
                    .values_mut()
                    .filter_map(serde_json::Value::as_object_mut)
                {
                    visit_top_hits(bucket, &spec.sub_aggs, &here, visit);
                }
            }
            Some(_) => {}
            None => visit_top_hits(inner, &spec.sub_aggs, &here, visit),
        }
    }
}

/// Names one hit: its index, its document id and, for a nested hit, its `_nested` place.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TopHitKey {
    /// Index of the document; empty when the hit does not name one.
    pub index: String,
    /// `_id` of the document, or of the root of a nested document.
    pub id: String,
    /// `_nested` of a nested hit, as JSON text.
    pub nested: Option<String>,
}

pub(crate) fn top_hit_key(hit: &serde_json::Map<String, serde_json::Value>) -> Option<TopHitKey> {
    let text = |name: &str| hit.get(name).and_then(serde_json::Value::as_str);
    Some(TopHitKey {
        index: text("_index").unwrap_or_default().to_owned(),
        id: text("_id")?.to_owned(),
        nested: hit.get("_nested").map(ToString::to_string),
    })
}

/// Hit data the search layer computed for one `top_hits` aggregation, by [`TopHitKey`].
pub type TopHitsExtras =
    std::collections::HashMap<TopHitKey, serde_json::Map<String, serde_json::Value>>;

/// Looks up the extras of the hits of one `top_hits` aggregation.
pub type TopHitsResolver<'a> =
    dyn FnMut(&str, &TopHitsSpec, &[TopHitKey]) -> QuorixResult<TopHitsExtras> + 'a;

/// Adds what only the search layer can compute (highlights, explanations, script fields,
/// formatted fields, versions) to the hits of every `top_hits` aggregation. `resolve` gets the
/// aggregation path, its options and the keys of all its hits. `inner_hits` tells that the query
/// has inner hits, which every top hit shows.
pub fn enrich_top_hits_in_aggregations(
    json: &str,
    tree: &AggTree,
    inner_hits: bool,
    resolve: &mut TopHitsResolver<'_>,
) -> QuorixResult<String> {
    if !has_top_hits(tree) {
        return Ok(json.to_owned());
    }
    let mut value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse aggregations JSON for top_hits: {err}"),
            caused_by: None,
        })?;
    let serde_json::Value::Object(obj) = &mut value else {
        return Ok(json.to_owned());
    };
    let mut wanted: std::collections::BTreeMap<String, (TopHitsSpec, Vec<TopHitKey>)> =
        std::collections::BTreeMap::new();
    visit_top_hits(obj, tree, "", &mut |path, spec, agg| {
        if !inner_hits && !spec.needs_search_layer() {
            return;
        }
        let Some(hits) = agg
            .get("hits")
            .and_then(|h| h.get("hits"))
            .and_then(serde_json::Value::as_array)
        else {
            return;
        };
        let entry = wanted
            .entry(path.to_owned())
            .or_insert_with(|| (spec.clone(), Vec::new()));
        entry.1.extend(
            hits.iter()
                .filter_map(serde_json::Value::as_object)
                .filter_map(top_hit_key),
        );
    });
    if wanted.is_empty() {
        return Ok(json.to_owned());
    }
    let mut extras: std::collections::BTreeMap<String, TopHitsExtras> =
        std::collections::BTreeMap::new();
    for (path, (spec, keys)) in &wanted {
        extras.insert(path.clone(), resolve(path, spec, keys)?);
    }
    visit_top_hits(obj, tree, "", &mut |path, spec, agg| {
        let Some(found) = extras.get(path) else {
            return;
        };
        let Some(hits) = agg
            .get_mut("hits")
            .and_then(|h| h.get_mut("hits"))
            .and_then(serde_json::Value::as_array_mut)
        else {
            return;
        };
        for hit in hits.iter_mut().filter_map(serde_json::Value::as_object_mut) {
            let Some(extra) = top_hit_key(hit).and_then(|key| found.get(&key)) else {
                continue;
            };
            // A nested hit only takes its fields from the search layer.
            if !hit.contains_key("_nested") {
                if !spec.version {
                    hit.remove("_version");
                }
                if !spec.seq_no_primary_term {
                    hit.remove("_seq_no");
                    hit.remove("_primary_term");
                }
            }
            for (key, item) in extra {
                if key == "fields"
                    && let (Some(serde_json::Value::Object(have)), serde_json::Value::Object(add)) =
                        (hit.get_mut("fields"), item)
                {
                    for (k, v) in add {
                        have.insert(k.clone(), v.clone());
                    }
                    continue;
                }
                hit.insert(key.clone(), item.clone());
            }
        }
    });
    write_aggregations_in_order(json, &value, tree).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize top_hits aggregations JSON: {err}"),
        caused_by: None,
    })
}

/// Ensures every sub-hit emitted by a `top_hits` aggregation carries `"_index"`.
pub fn inject_top_hits_index_in_aggregations(
    json: &str,
    tree: &AggTree,
    default_index: &str,
) -> QuorixResult<String> {
    // Reading the text again sorts every object, also keyed buckets in the order of the request.
    if !has_top_hits(tree) {
        return Ok(json.to_owned());
    }
    let mut value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse aggregations JSON for top_hits _index: {err}"),
            caused_by: None,
        })?;
    if let serde_json::Value::Object(obj) = &mut value {
        inject_top_hits_index_in_object(obj, tree, default_index);
    }
    write_aggregations_in_order(json, &value, tree).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize top_hits aggregations JSON: {err}"),
        caused_by: None,
    })
}

fn has_top_hits(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        matches!(spec.kind, AggKind::Metric(MetricAggSpec::TopHits(_)))
            || has_top_hits(&spec.sub_aggs)
    })
}

/// Rewrites an `aggregations` JSON object with OpenSearch `?typed_keys` `<type>#<name>` keys.
pub fn apply_typed_keys_to_aggregations(
    json: &str,
    tree: &AggTree,
    field_type: &dyn Fn(&str) -> Option<FieldType>,
) -> QuorixResult<String> {
    let mut value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse aggregations JSON for typed_keys: {err}"),
            caused_by: None,
        })?;
    if let serde_json::Value::Object(obj) = &mut value {
        rename_agg_object(obj, tree, field_type);
    }
    write_aggregations_in_order(json, &value, tree).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize typed_keys aggregations JSON: {err}"),
        caused_by: None,
    })
}

/// Key of the object that stands for a piece of JSON that is written as it is.
pub(crate) const RAW_JSON_KEY: &str = "\u{0}raw";

/// Wraps rendered JSON so that `write_hits` writes it byte for byte: a `Value` would sort the
/// keys and change the numbers.
pub(crate) fn raw_json(bytes: Vec<u8>) -> QuorixResult<serde_json::Value> {
    let text = String::from_utf8(bytes).map_err(|err| QuorixError::Internal {
        reason: format!("failed to render inner hits: {err}"),
        caused_by: None,
    })?;
    Ok(serde_json::json!({ RAW_JSON_KEY: text }))
}

/// Writes the extra members of a hit; pieces made by [`raw_json`] are written as they are.
fn write_extra(out: &mut Vec<u8>, value: &serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::String(raw)) = map.get(RAW_JSON_KEY) {
                out.extend_from_slice(raw.as_bytes());
                return;
            }
            out.push(b'{');
            for (i, (key, member)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_key(out, key);
                write_extra(out, member);
            }
            out.push(b'}');
        }
        serde_json::Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_extra(out, item);
            }
            out.push(b']');
        }
        other => write_fragment(out, other),
    }
}

/// Writes the named extra members of a hit, each with the comma before it.
fn write_named_extras(
    out: &mut Vec<u8>,
    extras: Option<&serde_json::Map<String, serde_json::Value>>,
    names: &[&str],
) {
    let Some(extras) = extras else { return };
    for name in names {
        if let Some(value) = extras.get(*name) {
            out.push(b',');
            write_key(out, name);
            write_extra(out, value);
        }
    }
}

/// Extra members of a hit that stand between `_id` and `_score`, in the order of a response.
const EXTRAS_BEFORE_SCORE: [&str; 4] = ["_nested", "_version", "_seq_no", "_primary_term"];
/// Extra members that stand between `_score` and `_source`.
const EXTRAS_BEFORE_SOURCE: [&str; 2] = ["_ignored", "_routing"];
/// Extra members that name the shard; they open the hit.
const EXTRAS_OF_SHARD: [&str; 2] = ["_shard", "_node"];

/// Writes the `hits` object up to the opening bracket of the hits.
pub(crate) fn write_hits_head(
    out: &mut Vec<u8>,
    total: Option<quorix_query::TotalHits>,
    max_score: Option<f32>,
    shards_total: u32,
) {
    out.push(b'{');
    if let Some(total) = total {
        out.extend_from_slice(b"\"total\":{\"value\":");
        write_u64(out, total.value);
        out.extend_from_slice(b",\"relation\":\"");
        out.extend_from_slice(match total.relation {
            TotalHitsRelation::Eq => b"eq",
            TotalHitsRelation::Gte => b"gte",
        });
        out.extend_from_slice(b"\"},");
    }
    out.extend_from_slice(b"\"max_score\":");
    match max_score {
        Some(s) => write_f32(out, s),
        None if shards_total == 0 => out.extend_from_slice(b"0.0"),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"hits\":[");
}

/// Writes hit `i` of a result.
pub(crate) fn write_hit(out: &mut Vec<u8>, result: &EngineSearchResult, i: usize) {
    let Some(hit) = result.response.hits.get(i) else {
        return;
    };
    let extras = result.hit_extras.get(i).and_then(Option::as_ref);
    out.push(b'{');
    if let Some(extras) = extras {
        for name in EXTRAS_OF_SHARD {
            if let Some(value) = extras.get(name) {
                write_key(out, name);
                write_extra(out, value);
                out.push(b',');
            }
        }
    }
    out.extend_from_slice(b"\"_index\":");
    write_json_str(
        out,
        result
            .hit_indices
            .get(i)
            .map_or(hit.index.as_str(), String::as_str),
    );
    if !result.omit_hit_id {
        out.extend_from_slice(b",\"_id\":");
        write_json_str(out, &hit.id);
    }
    write_named_extras(out, extras, &EXTRAS_BEFORE_SCORE);
    out.extend_from_slice(b",\"_score\":");
    match hit.score {
        Some(s) => write_f32(out, s),
        None => out.extend_from_slice(b"null"),
    }
    write_named_extras(out, extras, &EXTRAS_BEFORE_SOURCE);
    if let Some(source) = &hit.source {
        out.extend_from_slice(b",\"_source\":");
        out.extend_from_slice(source);
    }
    if !hit.fields.is_empty() {
        out.extend_from_slice(b",\"fields\":");
        write_fragment(out, &hit.fields);
    }
    write_named_extras(out, extras, &["highlight"]);
    if !hit.sort.is_empty() {
        out.extend_from_slice(b",\"sort\":");
        write_fragment(out, &hit.sort);
    }
    write_named_extras(out, extras, &["matched_queries"]);
    if let Some(explanation) = &hit.explanation {
        out.extend_from_slice(b",\"_explanation\":");
        write_fragment(out, explanation);
    }
    for (key, value) in extras.into_iter().flatten() {
        let written = EXTRAS_OF_SHARD
            .iter()
            .chain(&EXTRAS_BEFORE_SCORE)
            .chain(&EXTRAS_BEFORE_SOURCE)
            .chain(&["highlight", "matched_queries"])
            .any(|name| name == key);
        if !written {
            out.push(b',');
            write_key(out, key);
            write_extra(out, value);
        }
    }
    out.push(b'}');
}

/// Writes the `hits` object of a search response.
pub(crate) fn write_hits(out: &mut Vec<u8>, result: &EngineSearchResult, omit_total: bool) {
    let resp = &result.response;
    write_hits_head(
        out,
        (!omit_total).then_some(resp.total_hits),
        resp.max_score,
        result.shards_total,
    );
    for i in 0..resp.hits.len() {
        if i > 0 {
            out.push(b',');
        }
        write_hit(out, result, i);
    }
    out.extend_from_slice(b"]}");
}

/// Serializes a `_search` response body (without the trailing `}` when `status` is requested).
/// `cursor` is the key and the id of the context that the next page is read from.
pub fn write_search_response(
    out: &mut Vec<u8>,
    result: &EngineSearchResult,
    omit_total: bool,
    status: Option<u16>,
    cursor: Option<(&str, &str)>,
) {
    let resp = &result.response;
    out.push(b'{');
    if let Some((key, id)) = cursor {
        write_key(out, key);
        write_json_str(out, id);
        out.push(b',');
    }
    out.extend_from_slice(b"\"took\":");
    write_u64(out, resp.took_ms);
    out.extend_from_slice(b",\"timed_out\":");
    write_bool(out, resp.timed_out);
    if let Some(terminated_early) = result.terminated_early {
        out.extend_from_slice(b",\"terminated_early\":");
        write_bool(out, terminated_early);
    }
    if result.num_reduce_phases != 1 {
        out.extend_from_slice(b",\"num_reduce_phases\":");
        write_u64(out, u64::from(result.num_reduce_phases));
    }
    out.push(b',');
    write_shards_without(
        out,
        result.shards_total,
        result.shards_skipped,
        &result.failures,
        result.shards_unavailable,
    );
    out.extend_from_slice(b",\"hits\":");
    write_hits(out, result, omit_total);
    if let Some(ref aggs_json) = result.aggregations_json {
        out.extend_from_slice(b",\"aggregations\":");
        out.extend_from_slice(aggs_json.as_bytes());
    }
    if let Some(ref suggest_json) = result.suggest_json {
        out.extend_from_slice(b",\"suggest\":");
        out.extend_from_slice(suggest_json.as_bytes());
    }
    if let Some(profile) = &result.profile {
        out.extend_from_slice(b",\"profile\":");
        out.extend_from_slice(profile.to_string().as_bytes());
    }
    if result.pipeline_telemetry.is_some() || resp.rag_answer.is_some() {
        out.extend_from_slice(b",\"ext\":{");
        let mut need_comma = false;
        if let Some(ref telemetry) = result.pipeline_telemetry {
            let mut inner = Vec::new();
            crate::search_pipeline_handler::write_pipeline_telemetry(&mut inner, telemetry);
            // Strip outer `{` and `}` so multiple `ext` keys merge cleanly.
            if inner.len() >= 2 && inner[0] == b'{' && inner[inner.len() - 1] == b'}' {
                out.extend_from_slice(&inner[1..inner.len() - 1]);
                need_comma = true;
            }
        }
        if let Some(ref answer) = resp.rag_answer {
            if need_comma {
                out.push(b',');
            }
            out.extend_from_slice(b"\"retrieval_augmented_generation\":{\"answer\":");
            write_json_str(out, answer);
            out.push(b'}');
        }
        out.push(b'}');
    }
    if let Some(status) = status {
        out.extend_from_slice(b",\"status\":");
        write_u64(out, u64::from(status));
    }
    out.push(b'}');
}

/// Serializes a `_count` response body. `unassigned` shards are counted and did not answer.
pub fn write_count_response(out: &mut Vec<u8>, result: &EngineCountResult, unassigned: u32) {
    out.extend_from_slice(b"{\"count\":");
    write_u64(out, result.response.count);
    if result.terminated_early {
        out.extend_from_slice(b",\"terminated_early\":true");
    }
    out.push(b',');
    let total = result.shards_total.saturating_add(unassigned);
    write_shards_without(out, total, 0, &result.failures, unassigned);
    out.push(b'}');
}

/// Serializes a per-search `_msearch` error item: `{"error":{...},"status":N}`.
pub fn write_msearch_error(out: &mut Vec<u8>, err: &QuorixError, error_trace: bool) {
    let envelope: OpenSearchErrorEnvelope = crate::server::err_to_http_envelope(err);
    out.extend_from_slice(b"{\"error\":");
    if error_trace && let Ok(mut error) = serde_json::to_value(&envelope.error) {
        add_stack_traces(&mut error);
        out.extend_from_slice(error.to_string().as_bytes());
    } else {
        write_fragment(out, &envelope.error);
    }
    out.extend_from_slice(b",\"status\":");
    write_u64(out, u64::from(envelope.status));
    out.push(b'}');
}

/// Adds a `stack_trace` to an error object and to each of its root causes: the exception class
/// and message, as a node without a JVM can honestly give them.
fn add_stack_traces(error: &mut serde_json::Value) {
    fn trace(entry: &serde_json::Value) -> Option<String> {
        let kind = entry.get("type")?.as_str()?;
        let reason = entry.get("reason").and_then(|r| r.as_str()).unwrap_or("");
        let class: String = kind
            .split('_')
            .map(|word| {
                let mut chars = word.chars();
                chars.next().map_or_else(String::new, |first| {
                    first.to_uppercase().collect::<String>() + chars.as_str()
                })
            })
            .collect();
        let subject = ["index", "resource.id"]
            .iter()
            .find_map(|key| entry.get(*key).and_then(|v| v.as_str()))
            .map(|name| format!("[{name}] "))
            .unwrap_or_default();
        Some(format!("{subject}{class}[{reason}]"))
    }
    if let Some(text) = trace(error) {
        error["stack_trace"] = serde_json::Value::String(text);
    }
    if let Some(causes) = error.get_mut("root_cause").and_then(|c| c.as_array_mut()) {
        for cause in causes {
            if let Some(text) = trace(cause) {
                cause["stack_trace"] = serde_json::Value::String(text);
            }
        }
    }
}

/// Writes a signed integer (re-exported helper for handlers).
pub fn write_signed(out: &mut Vec<u8>, v: i64) {
    write_i64(out, v);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_params() -> BTreeMap<String, String> {
        BTreeMap::new()
    }

    #[test]
    fn a_sort_by_the_best_score_is_no_sort() {
        let parse = |body: &str| parse_search_request(body.as_bytes(), &BTreeMap::new());
        for body in [r#"{"sort": ["_score"]}"#, r#"{"sort": {"_score": "desc"}}"#] {
            assert!(parse(body).expect("sort").request.sort.is_empty(), "{body}");
        }
        for (body, clauses) in [
            (r#"{"sort": [{"_score": "asc"}]}"#, 1),
            (r#"{"sort": ["_score", "_doc"]}"#, 2),
        ] {
            let sort = parse(body).expect("sort").request.sort;
            assert_eq!(sort.len(), clauses, "{body}");
        }
        assert!(parse(r#"{"sort": ["_score"], "search_after": [1.0]}"#).is_err());
    }

    #[test]
    fn empty_body_defaults_to_match_all() {
        let parsed = parse_search_request(b"", &no_params()).expect("parse");
        assert_eq!(parsed.request.from, 0);
        assert_eq!(parsed.request.size, 10);
        assert!(parsed.request.sort.is_empty());
    }

    #[test]
    fn parses_sort_shapes_and_source_variants() {
        let body = br#"{
            "query": {"match": {"title": "hello"}},
            "from": 2, "size": 5,
            "sort": ["price", {"rating": "desc"}, {"ts": {"order": "asc", "missing": "_first", "mode": "min"}}, "_score", "_doc"],
            "search_after": [1, 2, 3, 0.5, 7],
            "min_score": 0.5,
            "track_total_hits": 100,
            "track_scores": true,
            "_source": {"includes": ["a.*"], "excludes": ["a.secret"]},
            "explain": true,
            "timeout": "500ms"
        }"#;
        let parsed = parse_search_request(body, &no_params()).expect("parse");
        let r = &parsed.request;
        assert_eq!((r.from, r.size), (2, 5));
        assert_eq!(r.sort.len(), 5);
        assert_eq!(r.sort[1].order, SortOrder::Desc);
        assert_eq!(r.sort[2].missing, SortMissing::First);
        assert_eq!(r.sort[3].field, SortField::Score);
        assert!(r.track_scores && r.explain);
        assert_eq!(r.track_total_hits, TrackTotalHits::Count(100));
        assert_eq!(r.timeout, Some(Duration::from_millis(500)));
        assert!(matches!(r.source_filter, SourceFilter::Filtered { .. }));
        let after = r.search_after.as_ref().expect("search_after");
        assert!(matches!(after[3], SortValue::Score(_)));
        assert!(matches!(after[4], SortValue::Doc(7)));
    }

    #[test]
    fn url_params_override_body_and_support_q() {
        let mut params = BTreeMap::new();
        params.insert("size".to_owned(), "3".to_owned());
        params.insert("q".to_owned(), "title:rust".to_owned());
        params.insert("_source_includes".to_owned(), "title,tags".to_owned());
        params.insert("sort".to_owned(), "price:desc".to_owned());
        let parsed = parse_search_request(br#"{"size": 50}"#, &params).expect("parse");
        assert_eq!(parsed.request.size, 3);
        assert_eq!(parsed.request.sort[0].order, SortOrder::Desc);
        assert!(matches!(
            parsed.request.source_filter,
            SourceFilter::Filtered { ref includes, .. } if includes.len() == 2
        ));
    }

    #[test]
    fn parses_suggest_section_with_global_text_and_collate_template() {
        let body = br#"{
            "suggest": {
                "text": "quikc fox",
                "a": {"term": {"field": "t", "size": 3}},
                "b": {"text": "quikc fox", "phrase": {"field": "t",
                    "collate": {"query": {"source": {"match": {"{{field_name}}": "{{suggestion}}"}}},
                                "params": {"field_name": "t"}, "prune": true}}},
                "c": {"prefix": "qu", "completion": {"field": "c"}}
            }
        }"#;
        let parsed = parse_search_request(body, &no_params()).expect("parse");
        assert!(parsed.suggest_only);
        let suggest = parsed.suggest.expect("suggest");
        assert_eq!(suggest.text.as_deref(), Some("quikc fox"));
        assert_eq!(suggest.suggest.len(), 3);
        let collate = suggest.suggest["b"]
            .phrase
            .as_ref()
            .and_then(|p| p.collate.as_ref())
            .expect("collate");
        assert!(collate.prune);
        assert_eq!(
            collate.params.get("field_name").map(String::as_str),
            Some("t")
        );
        assert!(collate.query.contains("{{suggestion}}"));
    }

    #[test]
    fn suggest_with_query_is_not_suggest_only_and_rejects_clause_without_suggester() {
        let with_query =
            br#"{"query": {"match_all": {}}, "suggest": {"a": {"text": "x", "term": {"field": "t"}}}}"#;
        let parsed = parse_search_request(with_query, &no_params()).expect("parse");
        assert!(parsed.suggest.is_some() && !parsed.suggest_only);
        assert!(
            parse_search_request(br#"{"suggest": {"a": {"text": "x"}}}"#, &no_params()).is_err()
        );
    }

    #[test]
    fn suggest_url_parameters_build_a_term_suggester_named_after_the_field() {
        let mut params = BTreeMap::new();
        params.insert("suggest_field".to_owned(), "title".to_owned());
        params.insert("suggest_text".to_owned(), "serach".to_owned());
        params.insert("suggest_size".to_owned(), "2".to_owned());
        params.insert("suggest_mode".to_owned(), "always".to_owned());
        let parsed = parse_search_request(b"", &params).expect("parse");
        let clause = &parsed.suggest.expect("suggest").suggest["title"];
        assert_eq!(clause.text.as_deref(), Some("serach"));
        let term = clause.term.as_ref().expect("term");
        assert_eq!(term.size, 2);
        assert_eq!(term.suggest_mode, quorix_search::SuggestMode::Always);
    }

    #[test]
    fn rejects_unknown_and_unsupported_keys() {
        assert!(parse_search_request(br#"{"bogus": 1}"#, &no_params()).is_err());
        assert!(parse_search_request(br#"{"knn": {}}"#, &no_params()).is_err());
    }

    #[test]
    fn parses_aggs_aggregations_and_post_filter() {
        let body = br#"{
            "size": 0,
            "aggs": {"avg_price": {"avg": {"field": "price"}}},
            "post_filter": {"term": {"category": "books"}}
        }"#;
        let parsed = parse_search_request(body, &no_params()).expect("parse aggs");
        assert!(parsed.aggs.is_some());
        assert!(parsed.post_filter.is_some());

        let body2 = br#"{
            "aggregations": {"by_cat": {"terms": {"field": "category"}}}
        }"#;
        let parsed2 = parse_search_request(body2, &no_params()).expect("parse aggregations");
        assert!(parsed2.aggs.is_some());
        assert!(parsed2.post_filter.is_none());
    }

    #[test]
    fn track_total_hits_false_omits_total() {
        let parsed =
            parse_search_request(br#"{"track_total_hits": false}"#, &no_params()).expect("parse");
        assert!(parsed.omit_total);
    }

    #[test]
    fn timeout_units_parse() {
        assert_eq!(
            parse_timeout("5s").expect("s"),
            Some(Duration::from_secs(5))
        );
        assert_eq!(
            parse_timeout("1m").expect("m"),
            Some(Duration::from_secs(60))
        );
        assert_eq!(parse_timeout("-1").expect("none"), None);
        assert!(parse_timeout("5parsecs").is_err());
        assert!(parse_timeout("106752d").is_ok());
        assert!(parse_timeout("999999999999999999999d").is_err());
    }

    #[test]
    fn msearch_pairs_split_with_defaults() {
        let payload = b"{\"index\":\"a\"}\n{\"query\":{\"match_all\":{}}}\n{}\n{}\n";
        let items = parse_msearch_items(payload).expect("items");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].index.as_deref(), Some("a"));
        assert_eq!(items[1].index, None);
    }

    #[test]
    fn msearch_lines_pair_like_in_opensearch() {
        let count =
            |payload: &str| parse_msearch_items(payload.as_bytes()).map(|items| items.len());
        // An empty first line is skipped, a later one is a header without keys.
        assert_eq!(count("\n{}\n").ok(), Some(0));
        assert_eq!(count("\n\n{}\n").ok(), Some(1));
        // A header without a search is dropped.
        assert_eq!(count("{}\n{}\n{}\n").ok(), Some(1));
        for (payload, reason) in [
            ("{}\n{}", "must be terminated by a newline"),
            ("{}\n\n", "Expected [START_OBJECT] but found [null]"),
            ("{\"foo\":1}\n{}\n", "key [foo] is not supported"),
        ] {
            let error = count(payload).expect_err(payload).to_string();
            assert!(error.contains(reason), "{payload:?}: {error}");
        }
        let items = parse_msearch_items(b"{\"ignoreUnavailable\":true}\n{}\n").expect("items");
        assert_eq!(items[0].params["ignore_unavailable"], "true");
    }

    #[test]
    fn hit_members_follow_opensearch_order() {
        let mut extras = serde_json::Map::new();
        extras.insert("_shard".to_owned(), serde_json::json!("[idx][0]"));
        extras.insert("_node".to_owned(), serde_json::json!("n1"));
        extras.insert("_version".to_owned(), serde_json::json!(2));
        extras.insert("_routing".to_owned(), serde_json::json!("r1"));
        extras.insert(
            "highlight".to_owned(),
            serde_json::json!({"t": ["<b>x</b>"]}),
        );
        extras.insert("matched_queries".to_owned(), serde_json::json!(["q1"]));

        let result = EngineSearchResult {
            response: quorix_search::SearchResponse {
                took_ms: 1,
                timed_out: false,
                total_hits: quorix_query::TotalHits {
                    value: 1,
                    relation: TotalHitsRelation::Eq,
                },
                max_score: Some(1.0),
                hits: vec![quorix_search::SearchHitDocument {
                    index: "idx".to_owned(),
                    id: "1".to_owned(),
                    score: Some(1.0),
                    segment_index: 0,
                    doc_id: 0,
                    source: Some(br#"{"t":"x"}"#.as_slice().into()),
                    full_source: None,
                    sort: vec![quorix_search::SortValue::I64(1)],
                    fields: std::collections::BTreeMap::from([(
                        "k".to_owned(),
                        vec![quorix_search::FieldValue::Keyword("v".to_owned())],
                    )]),
                    explanation: Some(quorix_search::ScoreExplanation::new(
                        1.0,
                        "match",
                        Vec::new(),
                    )),
                }],
                rag_answer: None,
            },
            hit_indices: Vec::new(),
            shards_total: 1,
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: vec![Some(extras)],
            resolved_unit_queries: Vec::new(),
            terminated_early: None,
            omit_hit_id: false,
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        };

        let mut out = Vec::new();
        write_hits(&mut out, &result, false);
        let text = String::from_utf8(out).expect("utf8");
        let order = [
            "\"_shard\":",
            "\"_node\":",
            "\"_index\":",
            "\"_id\":",
            "\"_version\":",
            "\"_score\":",
            "\"_routing\":",
            "\"_source\":",
            "\"fields\":",
            "\"highlight\":",
            "\"sort\":",
            "\"matched_queries\":",
            "\"_explanation\":",
        ];
        let positions: Vec<usize> = order
            .iter()
            .map(|k| {
                text.find(k)
                    .unwrap_or_else(|| panic!("missing {k} in {text}"))
            })
            .collect();
        for pair in positions.windows(2) {
            assert!(pair[0] < pair[1], "out of order in {text}");
        }
    }

    #[test]
    fn geo_distance_sort_ignores_null_options() {
        for body in [
            r#"{"sort":[{"_geo_distance":{"g":[0,0],"unit":null}}]}"#,
            r#"{"sort":[{"_geo_distance":{"g":[0,0],"order":null,"mode":null,"bogus":null}}]}"#,
        ] {
            assert!(
                parse_search_request(body.as_bytes(), &no_params()).is_ok(),
                "expected null options to be accepted: {body}"
            );
        }
        assert!(
            parse_search_request(
                br#"{"sort":[{"_geo_distance":{"g":[0,0],"bogus":1}}]}"#,
                &no_params()
            )
            .is_err()
        );
        assert!(
            parse_search_request(br#"{"sort":[{"_geo_distance":{"g":null}}]}"#, &no_params())
                .is_err()
        );
    }
}
