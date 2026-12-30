//! The `fields` search option: patterns are matched against the mapping of each index and the
//! values are read from `_source`, parsed and formatted by the type of every mapped field.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use quorix_common::{
    FieldMapping, FieldType, IndexMapping, QuorixError, QuorixResult, SecurityContext,
};
use quorix_index::mapping::geo_point::{PointRules, PointValue, read_points};
use quorix_search::FieldValue;
use serde_json::{Map, Number, Value};

use crate::engine::{EngineSearchResult, SearchScope};

const DEFAULT_DATE_FORMAT: &str = "strict_date_optional_time||epoch_millis";
const DEFAULT_DATE_NANOS_FORMAT: &str = "strict_date_optional_time_nanos||epoch_millis";

/// One entry of the `fields` array: a field name or pattern and an optional format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldAndFormat {
    pub field: String,
    pub format: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Num {
    Byte,
    Short,
    Integer,
    Long,
    Unsigned,
    Half,
    Float,
    Double,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeKind {
    Integer,
    Float,
    Long,
    Double,
    Date,
    Ip,
}

enum Plan {
    Keyword {
        ignore_above: Option<usize>,
        normalizer: Option<String>,
    },
    Text,
    Number {
        kind: Num,
        coerce: bool,
        null_value: Option<Value>,
    },
    Scaled {
        factor: f64,
        null_value: Option<f64>,
    },
    Bool,
    Date {
        nanos: bool,
        parse: String,
        output: Option<String>,
    },
    Ip,
    Range {
        kind: RangeKind,
        coerce: bool,
        parse: String,
        output: Option<String>,
    },
    GeoPoint {
        format: String,
    },
    XyPoint,
    GeoShape {
        format: String,
    },
    Identity,
    ConstantKeyword,
    Completion,
    RankFeature,
    DocValues,
}

struct Context {
    name: String,
    paths: Vec<(String, Option<quorix_index::ValueMask>)>,
    null_value: Option<Value>,
    plan: Plan,
    masked: bool,
}

/// The fields of one index that a request asks for, ready to read values from documents.
pub(crate) struct FieldsFetcher {
    contexts: Vec<Context>,
}

struct MappedFields<'a> {
    leaves: BTreeMap<&'a str, &'a FieldMapping>,
    aliases: BTreeMap<&'a str, &'a str>,
    copied: HashMap<&'a str, BTreeSet<&'a str>>,
}

fn collect<'a>(
    prefix: &str,
    fields: &'a BTreeMap<String, FieldMapping>,
    paths: &mut Vec<(String, &'a FieldMapping)>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        collect(&path, &field.sub_fields, paths);
        paths.push((path, field));
    }
}

impl FieldsFetcher {
    /// Matches `requests` against `mapping`. Fields that `rules` hides are never matched, and
    /// names listed in `skip` (fields of the request itself, such as `derived`) are left to the
    /// code that computes them.
    pub(crate) fn build(
        mapping: &IndexMapping,
        requests: &[FieldAndFormat],
        skip: &BTreeSet<&str>,
        rules: &crate::field_rules::FieldRules<'_>,
    ) -> QuorixResult<Self> {
        let mut all = Vec::new();
        collect("", &mapping.fields, &mut all);
        let mut mapped = MappedFields {
            leaves: BTreeMap::new(),
            aliases: BTreeMap::new(),
            copied: HashMap::new(),
        };
        for (path, field) in &all {
            match field.field_type {
                FieldType::Object | FieldType::Nested => {}
                FieldType::Alias => {
                    if let Some(target) = field.alias_path.as_deref() {
                        mapped.aliases.insert(path.as_str(), target);
                    }
                }
                _ => {
                    mapped.leaves.insert(path.as_str(), field);
                }
            }
            for target in &field.copy_to {
                mapped
                    .copied
                    .entry(target.as_str())
                    .or_insert_with(|| BTreeSet::from([target.as_str()]))
                    .insert(path.as_str());
            }
        }
        let mut contexts = Vec::new();
        for request in requests {
            let names = mapped
                .leaves
                .keys()
                .chain(mapped.aliases.keys())
                .filter(|name| simple_match(&request.field, name));
            for &name in names {
                let concrete = mapped.aliases.get(name).copied().unwrap_or(name);
                let Some(field) = mapped.leaves.get(concrete).copied() else {
                    continue;
                };
                if field.field_type == FieldType::Derived
                    || skip.contains(name)
                    || !rules.is_field_and_target_allowed(name, concrete)
                {
                    continue;
                }
                // An alias whose masking rule differs from its target behaves as hidden.
                if name != concrete
                    && rules.masking_rule_for(name) != rules.masking_rule_for(concrete)
                {
                    continue;
                }
                let raw_paths = mapped.source_paths(concrete);
                let masked = !rules.is_field_and_target_unmasked(name, concrete);
                let effective_rule = rules
                    .masking_rule_for(name)
                    .or_else(|| rules.masking_rule_for(concrete));
                let effective_mask = effective_rule
                    .and_then(|rule| quorix_search::source_filter::doc_value_mask(&rule.algorithm));
                let paths: Vec<(String, Option<quorix_index::ValueMask>)> = raw_paths
                    .into_iter()
                    .map(|p| {
                        let mask = if rules.masking_rule_for(&p) != effective_rule {
                            effective_mask.clone()
                        } else {
                            None
                        };
                        (p, mask)
                    })
                    .collect();
                let plan = plan_for(concrete, field, request.format.as_deref())?;
                contexts.push(Context {
                    name: name.to_owned(),
                    paths,
                    null_value: null_value_of(field),
                    plan,
                    masked,
                });
            }
        }
        Ok(Self { contexts })
    }

    /// Values of one document. `ignored` holds the fields whose value was ignored at index time;
    /// `doc_values` reads the doc values of a field for the types that have no source reader.
    pub(crate) fn fetch(
        &self,
        source: &Value,
        ignored: &HashSet<String>,
        doc_values: &mut dyn FnMut(&str) -> Vec<FieldValue>,
    ) -> QuorixResult<BTreeMap<String, Vec<FieldValue>>> {
        let mut out = BTreeMap::new();
        for ctx in &self.contexts {
            if ignored.contains(&ctx.name) {
                continue;
            }
            let values = match ctx.fetch(source, doc_values) {
                Ok(values) => values,
                // A masked value is text of the mask, not of the field type.
                Err(_) if ctx.masked => Vec::new(),
                Err(reason) => return Err(QuorixError::IllegalArgument { reason }),
            };
            if !values.is_empty() {
                out.insert(ctx.name.clone(), values);
            }
        }
        Ok(out)
    }
}

impl MappedFields<'_> {
    /// Paths in `_source` that hold the values of the concrete field `name`: the parent field
    /// for a multi-field, plus every field that is copied into it.
    fn source_paths(&self, name: &str) -> Vec<String> {
        let mut resolved = name;
        if let Some(dot) = name.rfind('.')
            && dot > 0
            && self.leaves.contains_key(&name[..dot])
        {
            resolved = &name[..dot];
        }
        match self.copied.get(resolved) {
            Some(sources) => sources.iter().map(|s| (*s).to_owned()).collect(),
            None => vec![resolved.to_owned()],
        }
    }
}

fn null_value_of(field: &FieldMapping) -> Option<Value> {
    field.null_value.clone().map(Value::String)
}

fn no_format(format: Option<&str>, name: &str, ty: &str, short: bool) -> QuorixResult<()> {
    match format {
        None => Ok(()),
        Some(_) if short => Err(QuorixError::IllegalArgument {
            reason: format!("Field [{name}] doesn't support formats."),
        }),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: format!("Field [{name}] of type [{ty}] doesn't support formats."),
        }),
    }
}

fn plan_for(name: &str, field: &FieldMapping, format: Option<&str>) -> QuorixResult<Plan> {
    if matches!(
        field.field_type,
        FieldType::Date | FieldType::DateNanos | FieldType::DateRange
    ) && let Some(fmt) = format
    {
        quorix_index::mapping::date_format_check::validate_date_format(fmt)
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
    }
    let ty = field.field_type.as_str();
    let coerce = field.coerce.unwrap_or(true);
    let number = |kind: Num| -> QuorixResult<Plan> {
        no_format(format, name, ty, false)?;
        Ok(Plan::Number {
            kind,
            coerce,
            null_value: null_value_of(field),
        })
    };
    let range = |kind: RangeKind| -> Plan {
        let mapped = quorix_index::field_date_format(field);
        Plan::Range {
            kind,
            coerce,
            parse: mapped.unwrap_or(DEFAULT_DATE_FORMAT).to_owned(),
            output: format.or(mapped).map(str::to_owned),
        }
    };
    Ok(match field.field_type {
        FieldType::Keyword | FieldType::Wildcard | FieldType::FlatObject => {
            no_format(format, name, ty, false)?;
            Plan::Keyword {
                ignore_above: field.ignore_above.map(|v| v as usize),
                normalizer: quorix_index::field_normalizer_filters(field).map(str::to_owned),
            }
        }
        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
            no_format(format, name, ty, true)?;
            Plan::Text
        }
        FieldType::Version => {
            no_format(format, name, ty, false)?;
            Plan::Text
        }
        FieldType::ConstantKeyword => {
            no_format(format, name, ty, false)?;
            Plan::ConstantKeyword
        }
        FieldType::Completion => {
            no_format(format, name, ty, false)?;
            Plan::Completion
        }
        FieldType::Byte => number(Num::Byte)?,
        FieldType::Short => number(Num::Short)?,
        FieldType::Integer => number(Num::Integer)?,
        FieldType::Long => number(Num::Long)?,
        FieldType::UnsignedLong => number(Num::Unsigned)?,
        FieldType::HalfFloat => number(Num::Half)?,
        FieldType::Float => number(Num::Float)?,
        FieldType::Double => number(Num::Double)?,
        FieldType::ScaledFloat => {
            no_format(format, name, ty, false)?;
            Plan::Scaled {
                factor: field.scaling_factor.unwrap_or(1.0),
                null_value: field
                    .null_value
                    .as_deref()
                    .and_then(|v| java_parse_double(v).ok()),
            }
        }
        FieldType::Boolean => {
            no_format(format, name, ty, false)?;
            Plan::Bool
        }
        FieldType::Date | FieldType::DateNanos => {
            let nanos = field.field_type == FieldType::DateNanos;
            let mapped = quorix_index::field_date_format(field);
            let default = if nanos {
                DEFAULT_DATE_NANOS_FORMAT
            } else {
                DEFAULT_DATE_FORMAT
            };
            Plan::Date {
                nanos,
                parse: mapped.unwrap_or(default).to_owned(),
                output: format.or(mapped).map(str::to_owned),
            }
        }
        FieldType::Ip => {
            no_format(format, name, ty, false)?;
            Plan::Ip
        }
        FieldType::IntegerRange => range(RangeKind::Integer),
        FieldType::FloatRange => range(RangeKind::Float),
        FieldType::LongRange => range(RangeKind::Long),
        FieldType::DoubleRange => range(RangeKind::Double),
        FieldType::DateRange => range(RangeKind::Date),
        FieldType::IpRange => range(RangeKind::Ip),
        FieldType::GeoPoint => Plan::GeoPoint {
            format: format.unwrap_or("geojson").to_owned(),
        },
        FieldType::XyPoint => Plan::XyPoint,
        FieldType::GeoShape | FieldType::XyShape => Plan::GeoShape {
            format: format.unwrap_or("geojson").to_owned(),
        },
        FieldType::RankFeature => {
            no_format(format, name, ty, false)?;
            Plan::RankFeature
        }
        FieldType::TokenCount => Plan::DocValues,
        FieldType::Binary
        | FieldType::Join
        | FieldType::Percolator
        | FieldType::RankFeatures
        | FieldType::KnnVector
        | FieldType::SparseVector => {
            no_format(format, name, ty, true)?;
            Plan::Identity
        }
        FieldType::Object
        | FieldType::Nested
        | FieldType::Alias
        | FieldType::Derived
        | FieldType::Semantic => Plan::Identity,
    })
}

impl Context {
    fn fetch(
        &self,
        source: &Value,
        doc_values: &mut dyn FnMut(&str) -> Vec<FieldValue>,
    ) -> Result<Vec<FieldValue>, String> {
        match &self.plan {
            Plan::DocValues => Ok(doc_values(&self.name)),
            Plan::GeoPoint { format } => self.fetch_array(source, |v| geo_points(v, format)),
            Plan::XyPoint => self.fetch_array(source, xy_points),
            Plan::Completion => self.fetch_array(source, |v| match v {
                Value::Array(items) => Ok(items.iter().filter_map(plain).collect()),
                other => Ok(plain(other).into_iter().collect()),
            }),
            plan => self.fetch_flat(source, |v| plan.parse(v)),
        }
    }

    /// Reader of the types that parse one value at a time; arrays are unwrapped first.
    fn fetch_flat(
        &self,
        source: &Value,
        mut parse: impl FnMut(&Value) -> Result<Option<FieldValue>, String>,
    ) -> Result<Vec<FieldValue>, String> {
        let mut values = Vec::new();
        for (path, mask_fn) in &self.paths {
            let Some(found) = extract_value(source, path, self.null_value.as_ref()) else {
                return Ok(Vec::new());
            };
            let mut queue = VecDeque::from([found]);
            while let Some(value) = queue.pop_front() {
                if let Value::Array(items) = value {
                    queue.extend(items);
                } else if let Some(parsed) = parse(&value)? {
                    if let Some(mask_fn) = mask_fn {
                        if let Some(masked) = mask_field_value(mask_fn, parsed) {
                            values.push(masked);
                        }
                    } else {
                        values.push(parsed);
                    }
                }
            }
        }
        Ok(values)
    }

    /// Reader of the types that parse a whole array themselves.
    fn fetch_array(
        &self,
        source: &Value,
        mut parse: impl FnMut(&Value) -> Result<Vec<FieldValue>, String>,
    ) -> Result<Vec<FieldValue>, String> {
        let mut values = Vec::new();
        for (path, mask_fn) in &self.paths {
            let Some(found) = extract_value(source, path, self.null_value.as_ref()) else {
                return Ok(Vec::new());
            };
            for parsed in parse(&found)? {
                if let Some(mask_fn) = mask_fn {
                    if let Some(masked) = mask_field_value(mask_fn, parsed) {
                        values.push(masked);
                    }
                } else {
                    values.push(parsed);
                }
            }
        }
        Ok(values)
    }
}

impl Plan {
    fn parse(&self, value: &Value) -> Result<Option<FieldValue>, String> {
        Ok(match self {
            Self::Keyword {
                ignore_above,
                normalizer,
            } => {
                let text = java_to_string(value);
                if ignore_above.is_some_and(|max| text.encode_utf16().count() > max) {
                    return Ok(None);
                }
                Some(FieldValue::Keyword(match normalizer {
                    Some(filters) => {
                        quorix_index::apply_normalizer_filters(filters, text.into()).into_owned()
                    }
                    None => text,
                }))
            }
            Self::Text => Some(FieldValue::Keyword(java_to_string(value))),
            Self::Identity => plain(value),
            Self::ConstantKeyword => Some(FieldValue::Array(vec![FieldValue::Keyword(
                java_to_string(value),
            )])),
            Self::Number {
                kind,
                coerce,
                null_value,
            } => {
                if value.as_str() == Some("") {
                    return null_value
                        .as_ref()
                        .map(|v| parse_number(*kind, v, *coerce))
                        .transpose();
                }
                Some(parse_number(*kind, value, *coerce)?)
            }
            Self::Scaled { factor, null_value } => {
                let number = if value.as_str() == Some("") {
                    match null_value {
                        Some(v) => *v,
                        None => return Ok(None),
                    }
                } else {
                    object_to_double(value)?
                };
                Some(FieldValue::F64(java_round(number * factor) / factor))
            }
            Self::Bool => Some(FieldValue::Bool(match value {
                Value::Bool(b) => *b,
                other => match java_to_string(other).as_str() {
                    "" | "false" => false,
                    "true" => true,
                    text => {
                        return Err(format!(
                            "Failed to parse value [{text}] as only [true] or [false] are allowed."
                        ));
                    }
                },
            })),
            Self::Date {
                nanos,
                parse,
                output,
            } => Some(FieldValue::Keyword(date_text(
                value,
                *nanos,
                parse,
                output.as_deref(),
            )?)),
            Self::Ip => Some(FieldValue::Keyword(ip_text(&java_to_string(value))?)),
            Self::Range {
                kind,
                coerce,
                parse,
                output,
            } => range_value(value, *kind, *coerce, parse, output.as_deref())?,
            Self::GeoShape { format } => geo_shape(value, format)?,
            Self::RankFeature => {
                let float = match value {
                    Value::Number(n) => n.as_f64().unwrap_or(0.0),
                    other => java_parse_double(&java_to_string(other))?,
                };
                Some(FieldValue::F64(shortest_f32(float)))
            }
            Self::GeoPoint { .. } | Self::XyPoint | Self::Completion | Self::DocValues => None,
        })
    }
}

// ---- patterns ----

pub(crate) fn simple_match(pattern: &str, text: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == text,
        Some((head, rest)) => {
            let Some(mut tail) = text.strip_prefix(head) else {
                return false;
            };
            let mut parts = rest.split('*').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    return tail.ends_with(part);
                }
                match tail.find(part) {
                    Some(at) => tail = &tail[at + part.len()..],
                    None => return false,
                }
            }
            true
        }
    }
}

// ---- source access ----

/// Value at `path` of a source document: keys may contain dots, arrays of objects are
/// collected, a `null` leaf becomes `null_value`, and a missing path is `None`.
fn extract_value(source: &Value, path: &str, null_value: Option<&Value>) -> Option<Value> {
    let parts: Vec<&str> = path.split('.').collect();
    extract_at(&parts, 0, source, null_value)
}

fn extract_at(
    parts: &[&str],
    index: usize,
    current: &Value,
    null_value: Option<&Value>,
) -> Option<Value> {
    if let Value::Array(items) = current {
        return Some(Value::Array(
            items
                .iter()
                .filter_map(|item| extract_at(parts, index, item, null_value))
                .collect(),
        ));
    }
    if index == parts.len() {
        return if current.is_null() {
            null_value.cloned()
        } else {
            Some(current.clone())
        };
    }
    let Value::Object(map) = current else {
        return None;
    };
    let mut key = parts[index].to_owned();
    let mut next = index + 1;
    let mut found = map.get(&key);
    while found.is_none_or(Value::is_null) && next != parts.len() {
        key.push('.');
        key.push_str(parts[next]);
        found = map.get(&key);
        next += 1;
    }
    if !map.contains_key(&key) {
        return None;
    }
    extract_at(parts, next, found.unwrap_or(&Value::Null), null_value)
}

// ---- Java text forms ----

fn java_hash(text: &str) -> i32 {
    text.encode_utf16().fold(0_i32, |hash, unit| {
        hash.wrapping_mul(31).wrapping_add(i32::from(unit))
    })
}

/// Entries of `map` in the order a Java `HashMap` of the same keys iterates them.
fn java_order(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut entries: Vec<_> = map.iter().collect();
    let mut capacity = 16_usize;
    while entries.len() * 4 > capacity * 3 {
        capacity *= 2;
    }
    entries.sort_by_key(|(key, _)| {
        let hash = java_hash(key) as u32;
        ((hash ^ (hash >> 16)) as usize) & (capacity - 1)
    });
    entries
}

fn number_text(number: &Number) -> String {
    if let Some(v) = number.as_i64() {
        v.to_string()
    } else if let Some(v) = number.as_u64() {
        v.to_string()
    } else {
        quorix_search::quorix_painless::stdlib_math::java_double_to_string(
            number.as_f64().unwrap_or(0.0),
        )
    }
}

/// Java `toString()` of a value parsed from `_source`.
fn java_to_string(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => number_text(n),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(java_to_string).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = java_order(map)
                .into_iter()
                .map(|(k, v)| format!("{k}={}", java_to_string(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// A source value as it is returned: numbers, text, booleans, lists and objects.
pub(crate) fn plain(value: &Value) -> Option<FieldValue> {
    Some(match value {
        Value::Null => return None,
        Value::Bool(b) => FieldValue::Bool(*b),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(v), _) => FieldValue::I64(v),
            (None, Some(v)) => FieldValue::U64(v),
            _ => FieldValue::F64(n.as_f64().unwrap_or(0.0)),
        },
        Value::String(s) => FieldValue::Keyword(s.clone()),
        Value::Array(items) => FieldValue::Array(items.iter().filter_map(plain).collect()),
        Value::Object(map) => FieldValue::Map(
            java_order(map)
                .into_iter()
                .filter_map(|(k, v)| plain(v).map(|v| (k.clone(), v)))
                .collect(),
        ),
    })
}

// ---- numbers ----

pub(crate) fn java_parse_double(text: &str) -> Result<f64, String> {
    let trimmed = text.trim();
    let bad = || {
        if trimmed.is_empty() {
            "empty String".to_owned()
        } else {
            format!("For input string: \"{text}\"")
        }
    };
    let body = trimmed.trim_start_matches(['+', '-']);
    let body = body.strip_suffix(['f', 'F', 'd', 'D']).unwrap_or(body);
    let named = body.chars().all(|c| c.is_ascii_alphabetic());
    if named && !matches!(body, "NaN" | "Infinity") {
        return Err(bad());
    }
    let unsigned = trimmed
        .strip_suffix(['f', 'F', 'd', 'D'])
        .unwrap_or(trimmed);
    if unsigned.contains(['x', 'X']) {
        return Err(bad());
    }
    unsigned.parse::<f64>().map_err(|_| bad())
}

fn object_to_double(value: &Value) -> Result<f64, String> {
    match value {
        Value::Number(n) => Ok(n.as_f64().unwrap_or(0.0)),
        other => java_parse_double(&java_to_string(other)),
    }
}

pub(crate) fn shortest_f32(value: f64) -> f64 {
    format!("{}", value as f32).parse().unwrap_or(value)
}

fn java_round(value: f64) -> f64 {
    let floor = value.floor();
    if value - floor >= 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

fn parse_number(kind: Num, value: &Value, coerce: bool) -> Result<FieldValue, String> {
    let range_error = |what: &str| {
        format!(
            "Value [{}] is out of range for {what}",
            java_to_string(value)
        )
    };
    let integral = |lo: f64, hi: f64, what: &str| -> Result<f64, String> {
        let d = object_to_double(value)?;
        if d < lo || d > hi {
            return Err(range_error(what));
        }
        if !coerce && d % 1.0 != 0.0 {
            return Err(format!(
                "Value [{}] has a decimal part",
                java_to_string(value)
            ));
        }
        Ok(d)
    };
    let as_int = |d: f64| match value {
        Value::Number(n) => n.as_i64().unwrap_or(d as i64),
        _ => d as i64,
    };
    Ok(match kind {
        Num::Byte => FieldValue::I64(as_int(integral(-128.0, 127.0, "a byte")?)),
        Num::Short => FieldValue::I64(as_int(integral(-32768.0, 32767.0, "a short")?)),
        Num::Integer => FieldValue::I64(as_int(integral(
            f64::from(i32::MIN),
            f64::from(i32::MAX),
            "an integer",
        )?)),
        Num::Long => {
            if let Value::Number(n) = value
                && let Some(v) = n.as_i64()
            {
                return Ok(FieldValue::I64(v));
            }
            let d = integral(i64::MIN as f64, i64::MAX as f64, "a long")?;
            let text = java_to_string(value);
            FieldValue::I64(text.trim().parse::<i64>().unwrap_or(d as i64))
        }
        Num::Unsigned => {
            let text = java_to_string(value);
            if let Ok(v) = text.trim().parse::<u64>() {
                return Ok(FieldValue::U64(v));
            }
            let d = object_to_double(value)?;
            if d < 0.0 {
                return Err(range_error("an unsigned long"));
            }
            // The decimal text keeps all 64 bits that a double would round away.
            let (whole, fraction) = match quorix_common::decimal::truncated_decimal(text.trim()) {
                Some((whole, fraction)) => (whole, fraction),
                None => {
                    if d >= 18_446_744_073_709_551_616.0 {
                        return Err(range_error("an unsigned long"));
                    }
                    (i128::from(d as u64), d % 1.0 != 0.0)
                }
            };
            let Ok(whole) = u64::try_from(whole) else {
                return Err(range_error("an unsigned long"));
            };
            if !coerce && fraction {
                return Err(format!("Value [{text}] has a decimal part"));
            }
            FieldValue::U64(whole)
        }
        Num::Half | Num::Float => {
            let d = match value {
                Value::Number(n) => n.as_f64().unwrap_or(0.0),
                other => java_parse_double(&java_to_string(other))?,
            };
            let f = d as f32;
            if !f.is_finite() {
                let name = if kind == Num::Half {
                    "half_float"
                } else {
                    "float"
                };
                return Err(format!(
                    "[{name}] supports only finite values, but got [{}]",
                    quorix_search::quorix_painless::stdlib_math::java_float_to_string(f)
                ));
            }
            FieldValue::F64(shortest_f32(d))
        }
        Num::Double => {
            let d = object_to_double(value)?;
            if !d.is_finite() {
                return Err(format!(
                    "[double] supports only finite values, but got [{}]",
                    quorix_search::quorix_painless::stdlib_math::java_double_to_string(d)
                ));
            }
            FieldValue::F64(d)
        }
    })
}

// ---- dates ----

fn civil_text(ns: i128, fraction_digits: usize) -> String {
    const NS_PER_DAY: i128 = 86_400_000_000_000;
    let days = ns.div_euclid(NS_PER_DAY);
    let rem = ns.rem_euclid(NS_PER_DAY);
    let (year, month, day) = quorix_index::civil_from_days(days as i64);
    let secs = rem / 1_000_000_000;
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let nanos = rem % 1_000_000_000;
    let sign = if year < 0 { "-" } else { "" };
    let mut fraction = format!("{nanos:09}");
    if fraction_digits >= 3 {
        let keep = fraction.trim_end_matches('0').len().max(fraction_digits);
        fraction.truncate(keep.min(9));
    } else {
        fraction.truncate(3);
    }
    format!(
        "{sign}{:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}.{fraction}Z",
        year.unsigned_abs()
    )
}

fn date_text(
    value: &Value,
    nanos: bool,
    parse: &str,
    output: Option<&str>,
) -> Result<String, String> {
    let text = java_to_string(value);
    let Some((ns, _)) = quorix_index::parse_date_format_bounds(&text, parse) else {
        return Err(format!(
            "failed to parse date field [{text}] with format [{parse}]"
        ));
    };
    // `date` has millisecond resolution.
    let ns = if nanos {
        ns
    } else {
        ns.div_euclid(1_000_000) * 1_000_000
    };
    let first = output.map(|f| f.split("||").next().unwrap_or(f).trim());
    if let Some(format) = output
        && let Some(formatted) = quorix_index::format_epoch_nanos_at_offset(ns, 0, format)
    {
        return Ok(formatted);
    }
    let digits = match first {
        Some(f) if f.contains("nanos") => 3,
        _ => 0,
    };
    Ok(civil_text(ns, digits))
}

// ---- ip ----

fn ip_text(text: &str) -> Result<String, String> {
    let address: std::net::IpAddr = text
        .parse()
        .map_err(|_| format!("'{text}' is not an IP string literal."))?;
    Ok(match address {
        std::net::IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map_or_else(|| v6.to_string(), |v4| v4.to_string()),
        v4 => v4.to_string(),
    })
}

// ---- ranges ----

fn range_value(
    value: &Value,
    kind: RangeKind,
    coerce: bool,
    parse: &str,
    output: Option<&str>,
) -> Result<Option<FieldValue>, String> {
    let Value::Object(map) = value else {
        if kind == RangeKind::Ip {
            let text = java_to_string(value);
            let (address, prefix) = text
                .split_once('/')
                .ok_or_else(|| format!("Expected [ip/prefix] but was [{text}]"))?;
            return Ok(Some(FieldValue::Keyword(format!(
                "{}/{prefix}",
                ip_text(address)?
            ))));
        }
        return Ok(None);
    };
    let mut entries = Vec::with_capacity(map.len());
    for (key, bound) in java_order(map) {
        let parsed = match kind {
            RangeKind::Integer => parse_number(Num::Integer, bound, coerce)?,
            RangeKind::Long => parse_number(Num::Long, bound, coerce)?,
            RangeKind::Float => parse_number(Num::Float, bound, coerce)?,
            RangeKind::Double => parse_number(Num::Double, bound, coerce)?,
            RangeKind::Date => FieldValue::Keyword(date_text(bound, false, parse, output)?),
            RangeKind::Ip => FieldValue::Keyword(ip_text(&java_to_string(bound))?),
        };
        entries.push((key.clone(), parsed));
    }
    Ok(Some(FieldValue::Map(entries)))
}

// ---- geometry ----

fn coordinate(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn point_value(value: &Value) -> PointValue<'_> {
    match value {
        Value::Null => PointValue::Null,
        Value::Bool(value) => PointValue::Bool(*value),
        Value::Number(number) => PointValue::Number(number.as_f64().unwrap_or(f64::INFINITY)),
        Value::String(text) => PointValue::Text(text),
        Value::Array(items) => PointValue::Array(items.iter().map(point_value).collect()),
        Value::Object(entries) => PointValue::Object(
            entries
                .iter()
                .map(|(key, value)| (key.as_str(), point_value(value)))
                .collect(),
        ),
    }
}

fn geo_points(value: &Value, format: &str) -> Result<Vec<FieldValue>, String> {
    // What a document of an older version holds is read like it was then.
    let rules = PointRules {
        ignore_z: true,
        ignore_malformed: true,
        lenient: true,
    };
    let points = read_points("geo_point", &point_value(value), rules).points;
    let mut out = Vec::with_capacity(points.len());
    for (lat, lon) in points {
        out.push(match format {
            "geojson" => FieldValue::GeoPoint { lat, lon },
            "wkt" => FieldValue::Keyword(format!("POINT ({})", wkt_pair(lon, lat))),
            other => return Err(format!("Unrecognized geometry format [{other}].")),
        });
    }
    Ok(out)
}

fn xy_points(value: &Value) -> Result<Vec<FieldValue>, String> {
    let point = |v: &Value| -> Option<FieldValue> {
        match v {
            Value::Object(map) => Some(FieldValue::XyPoint {
                x: coordinate(map.get("x")?)?,
                y: coordinate(map.get("y")?)?,
            }),
            Value::Array(items) if items.len() >= 2 => Some(FieldValue::XyPoint {
                x: coordinate(&items[0])?,
                y: coordinate(&items[1])?,
            }),
            Value::String(text) => {
                let (x, y) = text.split_once(',')?;
                Some(FieldValue::XyPoint {
                    x: x.trim().parse().ok()?,
                    y: y.trim().parse().ok()?,
                })
            }
            _ => None,
        }
    };
    Ok(match value {
        Value::Array(items) if items.first().is_some_and(Value::is_number) => {
            point(value).into_iter().collect()
        }
        Value::Array(items) => items.iter().filter_map(point).collect(),
        other => point(other).into_iter().collect(),
    })
}

fn wkt_number(value: f64) -> String {
    quorix_search::quorix_painless::stdlib_math::java_double_to_string(value)
}

fn wkt_pair(x: f64, y: f64) -> String {
    format!("{} {}", wkt_number(x), wkt_number(y))
}

const GEOJSON_TYPES: [&str; 6] = [
    "Point",
    "LineString",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
];

fn canonical_type(name: &str) -> Option<&'static str> {
    GEOJSON_TYPES
        .iter()
        .find(|t| t.eq_ignore_ascii_case(name))
        .copied()
}

fn coordinates_value(value: &Value) -> Option<FieldValue> {
    Some(match value {
        Value::Number(n) => FieldValue::F64(n.as_f64()?),
        Value::Array(items) => {
            FieldValue::Array(items.iter().map(coordinates_value).collect::<Option<_>>()?)
        }
        _ => return None,
    })
}

fn wkt_coordinates(value: &Value, depth: usize) -> Option<String> {
    let items = value.as_array()?;
    if depth == 0 {
        return Some(wkt_pair(items.first()?.as_f64()?, items.get(1)?.as_f64()?));
    }
    let parts: Option<Vec<String>> = items
        .iter()
        .map(|item| {
            let inner = wkt_coordinates(item, depth - 1)?;
            Some(if depth == 1 {
                inner
            } else {
                format!("({inner})")
            })
        })
        .collect();
    Some(parts?.join(", "))
}

/// GeoJSON form of a WKT string, for the simple shape kinds.
fn wkt_to_geojson(text: &str) -> Option<Value> {
    use quorix_index::Geometry;
    let pair = |c: &quorix_index::Coord2D| Value::from(vec![c.x, c.y]);
    let line = |cs: &[quorix_index::Coord2D]| Value::Array(cs.iter().map(pair).collect());
    let polygon = |p: &quorix_index::Polygon| {
        Value::Array(
            std::iter::once(line(&p.exterior))
                .chain(p.holes.iter().map(|h| line(h)))
                .collect(),
        )
    };
    let (kind, coordinates) = match quorix_index::parse_wkt(text).ok()? {
        Geometry::Point(c) => ("Point", pair(&c)),
        Geometry::MultiPoint(cs) => ("MultiPoint", line(&cs)),
        Geometry::LineString(cs) => ("LineString", line(&cs)),
        Geometry::MultiLineString(ls) => (
            "MultiLineString",
            Value::Array(ls.iter().map(|l| line(l)).collect()),
        ),
        Geometry::Polygon(p) => ("Polygon", polygon(&p)),
        Geometry::MultiPolygon(ps) => (
            "MultiPolygon",
            Value::Array(ps.iter().map(polygon).collect()),
        ),
        _ => return None,
    };
    let mut map = Map::new();
    map.insert("type".to_owned(), Value::from(kind));
    map.insert("coordinates".to_owned(), coordinates);
    Some(Value::Object(map))
}

fn geo_shape(value: &Value, format: &str) -> Result<Option<FieldValue>, String> {
    if !matches!(format, "geojson" | "wkt") {
        return Err(format!("Unrecognized geometry format [{format}]."));
    }
    if let Value::String(text) = value
        && let Some(converted) = wkt_to_geojson(text)
    {
        return geo_shape(&converted, format);
    }
    let Value::Object(map) = value else {
        return Ok(Some(FieldValue::Keyword(java_to_string(value))));
    };
    let kind = map
        .get("type")
        .and_then(Value::as_str)
        .and_then(canonical_type);
    let (Some(kind), Some(coordinates)) = (kind, map.get("coordinates")) else {
        return Ok(plain(value));
    };
    if format == "wkt" {
        let depth = match kind {
            "Point" => 0,
            "LineString" | "MultiPoint" => 1,
            "Polygon" | "MultiLineString" => 2,
            _ => 3,
        };
        let Some(body) = wkt_coordinates(coordinates, depth) else {
            return Ok(None);
        };
        let upper = kind.to_ascii_uppercase();
        return Ok(Some(FieldValue::Keyword(format!("{upper} ({body})"))));
    }
    let Some(coordinates) = coordinates_value(coordinates) else {
        return Ok(None);
    };
    Ok(Some(FieldValue::Map(
        java_order(map)
            .into_iter()
            .filter_map(|(key, _)| match key.as_str() {
                "type" => Some((key.clone(), FieldValue::Keyword(kind.to_owned()))),
                "coordinates" => Some((key.clone(), coordinates.clone())),
                _ => None,
            })
            .collect(),
    )))
}

// ---- search hits ----

/// Adds the `fields` values to every hit of `result`.
pub(crate) fn populate(
    scope: &SearchScope,
    requests: &[FieldAndFormat],
    skip: &BTreeSet<&str>,
    result: &mut EngineSearchResult,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let mut fetchers: HashMap<usize, FieldsFetcher> = HashMap::new();
    for (pos, hit) in result.response.hits.iter_mut().enumerate() {
        let Some(&index) = scope.snapshot.owners.get(hit.segment_index) else {
            continue;
        };
        let Some(shard) = scope.snapshot.shards.get(index) else {
            continue;
        };
        let fetcher = match fetchers.entry(index) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let mapping = shard.unscoped_mapping.load();
                if !mapping.source_enabled {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Unable to retrieve the requested [fields] since _source is disabled in the mappings for index [{}]",
                            scope.indices.get(index).map_or("", String::as_str)
                        ),
                    });
                }
                let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, index);
                entry.insert(FieldsFetcher::build(&mapping, requests, skip, &rules)?)
            }
        };
        let source: Value = hit
            .full_source
            .as_deref()
            .or(hit.source.as_deref())
            .and_then(|bytes| serde_json::from_slice(bytes).ok())
            .unwrap_or(Value::Null);
        let ignored: HashSet<String> = result
            .hit_extras
            .get(pos)
            .and_then(Option::as_ref)
            .and_then(|extras| extras.get("_ignored"))
            .and_then(Value::as_array)
            .map(|names| {
                names
                    .iter()
                    .filter_map(|n| n.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let segment = scope.snapshot.segments.get(hit.segment_index);
        let doc_id = hit.doc_id;
        let mut read_doc_values = |field: &str| -> Vec<FieldValue> {
            let mut found = BTreeMap::new();
            if let Some(segment) = segment {
                let spec = [quorix_search::DocValueFieldSpec::new(field)];
                let _ = quorix_search::extract_docvalue_fields(
                    segment.as_ref(),
                    doc_id,
                    &spec,
                    sec,
                    &mut found,
                );
            }
            found.remove(field).unwrap_or_default()
        };
        let values = fetcher.fetch(&source, &ignored, &mut read_doc_values)?;
        hit.fields.extend(values);
    }
    Ok(())
}

/// Masks a fetched field value using `mask_fn` when the alias or multi-field carries a different
/// masking rule from its `_source` path.
fn mask_field_value(mask_fn: &quorix_index::ValueMask, value: FieldValue) -> Option<FieldValue> {
    match value {
        FieldValue::Keyword(s) => Some(FieldValue::Keyword(
            String::from_utf8_lossy(&mask_fn(s.as_bytes())).into_owned(),
        )),
        FieldValue::I64(i) => Some(FieldValue::Keyword(
            String::from_utf8_lossy(&mask_fn(i.to_string().as_bytes())).into_owned(),
        )),
        FieldValue::U64(u) => Some(FieldValue::Keyword(
            String::from_utf8_lossy(&mask_fn(u.to_string().as_bytes())).into_owned(),
        )),
        FieldValue::F64(f) => Some(FieldValue::Keyword(
            String::from_utf8_lossy(&mask_fn(f.to_string().as_bytes())).into_owned(),
        )),
        FieldValue::Bool(b) => Some(FieldValue::Keyword(
            String::from_utf8_lossy(&mask_fn(b.to_string().as_bytes())).into_owned(),
        )),
        FieldValue::Array(items) => {
            let masked: Vec<FieldValue> = items
                .into_iter()
                .filter_map(|item| mask_field_value(mask_fn, item))
                .collect();
            (!masked.is_empty()).then_some(FieldValue::Array(masked))
        }
        FieldValue::GeoPoint { lat, lon } => {
            let text = format!("{lat},{lon}");
            Some(FieldValue::Keyword(
                String::from_utf8_lossy(&mask_fn(text.as_bytes())).into_owned(),
            ))
        }
        FieldValue::XyPoint { x, y } => {
            let text = format!("{x},{y}");
            Some(FieldValue::Keyword(
                String::from_utf8_lossy(&mask_fn(text.as_bytes())).into_owned(),
            ))
        }
        FieldValue::Map(entries) => {
            let map: Map<String, Value> = entries
                .into_iter()
                .filter_map(|(k, v)| serde_json::to_value(v).ok().map(|jv| (k, jv)))
                .collect();
            let text = serde_json::to_string(&Value::Object(map)).ok()?;
            Some(FieldValue::Keyword(
                String::from_utf8_lossy(&mask_fn(text.as_bytes())).into_owned(),
            ))
        }
        FieldValue::Object(entries) => {
            let text = serde_json::to_string(&entries).ok()?;
            Some(FieldValue::Keyword(
                String::from_utf8_lossy(&mask_fn(text.as_bytes())).into_owned(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{FlsPolicy, Principal, Tenant};
    use serde_json::json;

    fn field(name: &str, ty: FieldType) -> FieldMapping {
        FieldMapping::new(name, ty)
    }

    fn with_sub(mut parent: FieldMapping, children: Vec<FieldMapping>) -> FieldMapping {
        for child in children {
            parent.sub_fields.insert(child.name.clone(), child);
        }
        parent
    }

    fn mapping(fields: Vec<FieldMapping>) -> IndexMapping {
        let mut mapping = IndexMapping::new();
        for f in fields {
            mapping.fields.insert(f.name.clone(), f);
        }
        mapping
    }

    fn sec() -> SecurityContext {
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
    }

    fn request(field: &str, format: Option<&str>) -> Vec<FieldAndFormat> {
        vec![FieldAndFormat {
            field: field.to_owned(),
            format: format.map(str::to_owned),
        }]
    }

    fn fetch(
        mapping: &IndexMapping,
        requests: &[FieldAndFormat],
        source: &Value,
        sec: &SecurityContext,
    ) -> QuorixResult<BTreeMap<String, Vec<FieldValue>>> {
        let rules = crate::field_rules::FieldRules::from_resolved(sec);
        let fetcher = FieldsFetcher::build(mapping, requests, &BTreeSet::new(), &rules)?;
        fetcher.fetch(source, &HashSet::new(), &mut |_| Vec::new())
    }

    fn keyword(text: &str) -> FieldValue {
        FieldValue::Keyword(text.to_owned())
    }

    #[test]
    fn patterns_match_mapped_fields_not_source_paths() {
        let mut alias = field("al", FieldType::Alias);
        alias.alias_path = Some("n.v".to_owned());
        let mapping = mapping(vec![
            with_sub(
                field("n", FieldType::Nested),
                vec![
                    field("a", FieldType::Integer),
                    field("v", FieldType::Keyword),
                ],
            ),
            field("ir", FieldType::IntegerRange),
            with_sub(
                field("t", FieldType::Text),
                vec![field("raw", FieldType::Keyword)],
            ),
            alias,
        ]);
        let source = json!({"n": [{"a": 1, "v": "x"}], "ir": {"gte": 1, "lt": 5}, "t": "Hello"});

        let nested = fetch(&mapping, &request("n.*", None), &source, &sec()).expect("nested");
        assert_eq!(nested.keys().collect::<Vec<_>>(), ["n.a", "n.v"]);
        assert_eq!(nested["n.a"], [FieldValue::I64(1)]);

        let all = fetch(&mapping, &request("*", None), &source, &sec()).expect("all");
        assert_eq!(
            all.keys().map(String::as_str).collect::<Vec<_>>(),
            ["al", "ir", "n.a", "n.v", "t", "t.raw"]
        );
        assert_eq!(all["al"], [keyword("x")]);
        assert_eq!(all["t.raw"], [keyword("Hello")]);
        // A range is one value; its bounds follow the iteration order of a Java `HashMap`.
        assert_eq!(
            all["ir"],
            [FieldValue::Map(vec![
                ("lt".to_owned(), FieldValue::I64(5)),
                ("gte".to_owned(), FieldValue::I64(1)),
            ])]
        );
    }

    #[test]
    fn keyword_values_follow_ignore_above_normalizer_and_null_value() {
        let mut k = field("k", FieldType::Keyword);
        k.ignore_above = Some(3);
        k.null_value = Some("NIL".to_owned());
        k.meta = Some(BTreeMap::from([(
            quorix_index::mapping::schema::FIELD_META_NORMALIZER_FILTERS.to_owned(),
            "lowercase".to_owned(),
        )]));
        let mapping = mapping(vec![k]);
        let source = json!({"k": ["AB", "TOO LONG", null]});
        let got = fetch(&mapping, &request("k", None), &source, &sec()).expect("fetch");
        assert_eq!(got["k"], [keyword("ab"), keyword("nil")]);
    }

    #[test]
    fn formats_and_unparsable_values() {
        let mapping = mapping(vec![
            field("k", FieldType::Keyword),
            field("d", FieldType::Date),
            field("b", FieldType::Boolean),
        ]);
        let err = fetch(&mapping, &request("k", Some("x")), &json!({}), &sec())
            .expect_err("format on keyword");
        assert!(
            err.to_string()
                .ends_with("Field [k] of type [keyword] doesn't support formats."),
            "{err}"
        );

        let source = json!({"d": "2021-03-04T05:06:07Z", "b": ""});
        let got =
            fetch(&mapping, &request("d", Some("yyyy/MM/dd")), &source, &sec()).expect("date");
        assert_eq!(got["d"], [keyword("2021/03/04")]);
        let got = fetch(&mapping, &request("d", None), &source, &sec()).expect("date");
        assert_eq!(got["d"], [keyword("2021-03-04T05:06:07.000Z")]);
        let got = fetch(&mapping, &request("b", None), &source, &sec()).expect("bool");
        assert_eq!(got["b"], [FieldValue::Bool(false)]);

        let err = fetch(&mapping, &request("b", None), &json!({"b": "yes"}), &sec())
            .expect_err("bad boolean");
        assert!(
            err.to_string()
                .ends_with("Failed to parse value [yes] as only [true] or [false] are allowed."),
            "{err}"
        );
    }

    #[test]
    fn hidden_fields_are_not_matched() {
        let mapping = mapping(vec![
            field("open", FieldType::Keyword),
            field("secret", FieldType::Keyword),
        ]);
        let sec = sec().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
        let source = json!({"open": "a", "secret": "b"});
        let got = fetch(&mapping, &request("*", None), &source, &sec).expect("fetch");
        assert_eq!(got.keys().collect::<Vec<_>>(), ["open"]);
    }

    #[test]
    fn multi_fields_read_the_parent_and_hidden_aliases_are_not_matched() {
        let mut alias = field("al", FieldType::Alias);
        alias.alias_path = Some("secret".to_owned());
        let mapping = mapping(vec![
            field("secret", FieldType::Keyword),
            with_sub(
                field("t", FieldType::Text),
                vec![field("raw", FieldType::Keyword)],
            ),
            alias,
        ]);
        let sec = sec().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
        let source = json!({"t": ["a", null, ["b"]], "secret": "s"});
        let got = fetch(&mapping, &request("*", None), &source, &sec).expect("fetch");
        assert_eq!(got.keys().collect::<Vec<_>>(), ["t", "t.raw"]);
        assert_eq!(got["t.raw"], [keyword("a"), keyword("b")]);
    }
}
