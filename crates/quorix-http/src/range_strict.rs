//! Strict reading of the bounds of `range` queries on date fields: a bound that does not fit the
//! format of the query or of the field is refused instead of being guessed.

use quorix_common::{FieldType, IndexMetadata, QuorixError, QuorixResult};

use crate::field_rules::VisibleMapping;
use crate::sax::{ArenaValue, DedupObject, DocArenaPool, parse_document_dedup};

/// The bounds of one `range` clause as written in the request.
#[derive(Debug, Clone)]
pub struct RangeCheck {
    field: String,
    format: Option<String>,
    bounds: Vec<String>,
    /// Bounds written as JSON numbers with a fraction or an exponent, which no date format reads.
    float_bounds: Vec<String>,
    time_zone: Option<String>,
    /// A `term` clause: only fields of a `date_range` type read its value as a date.
    from_term: bool,
}

const DEFAULT_FORMAT: &str = "strict_date_optional_time||epoch_millis";

/// Collects the `range` clauses of canonical query bytes. Queries without one are not parsed.
pub fn collect(query_bytes: &[u8]) -> Vec<RangeCheck> {
    let mut found = Vec::new();
    if !contains_range(query_bytes) {
        return found;
    }
    let mut pool = DocArenaPool::new();
    if let Ok(doc) = parse_document_dedup(query_bytes, &mut pool) {
        walk_object(&doc.root, &mut found);
    }
    found
}

fn contains_range(bytes: &[u8]) -> bool {
    bytes
        .windows(7)
        .any(|w| w == b"\"range\"" || w.starts_with(b"\"term\""))
}

/// Collects the `date_range` aggregations of canonical aggregation bytes.
pub fn collect_aggs(aggs_bytes: &[u8]) -> Vec<RangeCheck> {
    let mut found = Vec::new();
    if !aggs_bytes.windows(12).any(|w| w == b"\"date_range\"") {
        return found;
    }
    let mut pool = DocArenaPool::new();
    if let Ok(doc) = parse_document_dedup(aggs_bytes, &mut pool) {
        walk_aggs(&doc.root, &mut found);
    }
    found
}

fn walk_aggs(obj: &DedupObject<'_>, found: &mut Vec<RangeCheck>) {
    for field in obj.iter() {
        if field.key == "date_range"
            && let ArenaValue::Object(spec) = &field.value
        {
            if let Some(check) = read_agg_spec(spec) {
                found.push(check);
            }
            continue;
        }
        match &field.value {
            ArenaValue::Object(inner) => walk_aggs(inner, found),
            ArenaValue::Array(items) => {
                for item in items.iter() {
                    if let ArenaValue::Object(inner) = item {
                        walk_aggs(inner, found);
                    }
                }
            }
            _ => {}
        }
    }
}

fn read_agg_spec(spec: &DedupObject<'_>) -> Option<RangeCheck> {
    let ArenaValue::Str(field) = spec.get("field")? else {
        return None;
    };
    let mut check = read_spec(field, spec, false);
    if let Some(ArenaValue::Array(ranges)) = spec.get("ranges") {
        for range in ranges.iter() {
            if let ArenaValue::Object(range) = range {
                let one = read_spec(field, range, false);
                check.bounds.extend(one.bounds);
                // A number is read as the text of its whole part, with the format.
                for key in ["from", "to"] {
                    if let Some(ArenaValue::Number(n)) = range.get(key) {
                        let raw = n.as_raw_str();
                        let whole = if raw.contains(['.', 'e', 'E']) {
                            raw.parse::<f64>().ok().map(|v| (v as i64).to_string())
                        } else {
                            Some(raw.to_owned())
                        };
                        check.bounds.extend(whole);
                    }
                }
            }
        }
    }
    Some(check)
}

fn walk_object(obj: &DedupObject<'_>, found: &mut Vec<RangeCheck>) {
    for field in obj.iter() {
        if field.key == "range"
            && let ArenaValue::Object(fields) = &field.value
        {
            for entry in fields.iter() {
                if let ArenaValue::Object(spec) = &entry.value {
                    found.push(read_spec(entry.key, spec, true));
                }
            }
            continue;
        }
        if field.key == "term"
            && let ArenaValue::Object(fields) = &field.value
        {
            for entry in fields.iter() {
                let text = match &entry.value {
                    ArenaValue::Str(s) => Some((*s).to_owned()),
                    ArenaValue::Object(spec) => match spec.get("value") {
                        Some(ArenaValue::Str(s)) => Some((*s).to_owned()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(text) = text {
                    found.push(RangeCheck {
                        field: entry.key.to_owned(),
                        format: None,
                        bounds: vec![text],
                        float_bounds: Vec::new(),
                        time_zone: None,
                        from_term: true,
                    });
                }
            }
            continue;
        }
        walk_value(&field.value, found);
    }
}

fn walk_value(value: &ArenaValue<'_>, found: &mut Vec<RangeCheck>) {
    match value {
        ArenaValue::Object(obj) => walk_object(obj, found),
        ArenaValue::Array(items) => items.iter().for_each(|v| walk_value(v, found)),
        _ => {}
    }
}

fn read_spec(field: &str, spec: &DedupObject<'_>, numbers: bool) -> RangeCheck {
    let format = match spec.get("format") {
        Some(ArenaValue::Str(f)) => Some((*f).to_owned()),
        _ => None,
    };
    let mut bounds = Vec::new();
    let mut float_bounds = Vec::new();
    for key in ["gt", "gte", "lt", "lte", "from", "to"] {
        match spec.get(key) {
            Some(ArenaValue::Str(s)) => bounds.push((*s).to_owned()),
            Some(ArenaValue::Number(n)) if numbers => {
                let raw = n.as_raw_str();
                if raw.contains(['.', 'e', 'E']) {
                    float_bounds.push(raw.to_owned());
                } else {
                    bounds.push(raw.to_owned());
                }
            }
            _ => {}
        }
    }
    let time_zone = match spec.get("time_zone") {
        Some(ArenaValue::Str(z)) => Some((*z).to_owned()),
        _ => None,
    };
    RangeCheck {
        field: field.to_owned(),
        format,
        bounds,
        float_bounds,
        time_zone,
        from_term: false,
    }
}

/// Refuses the bounds that the format of the query, else of the field, cannot read.
pub(crate) fn check(visible: &VisibleMapping<'_>, checks: &[RangeCheck]) -> QuorixResult<()> {
    let mapping_root = visible.as_mapping();
    for check in checks {
        let Some(mapping) = lookup_mapping(mapping_root, &check.field) else {
            continue;
        };
        if !check.from_term
            && matches!(
                mapping.field_type,
                FieldType::Byte
                    | FieldType::Short
                    | FieldType::Integer
                    | FieldType::Long
                    | FieldType::UnsignedLong
                    | FieldType::HalfFloat
                    | FieldType::Float
                    | FieldType::Double
                    | FieldType::ScaledFloat
            )
        {
            for bound in &check.bounds {
                if is_date_math_text(bound) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("For input string: \"{bound}\""),
                    });
                }
            }
            continue;
        }
        if !matches!(
            mapping.field_type,
            FieldType::Date | FieldType::DateNanos | FieldType::DateRange
        ) || (check.from_term && mapping.field_type != FieldType::DateRange)
        {
            continue;
        }
        let format = check
            .format
            .as_deref()
            .or_else(|| quorix_index::field_date_format(mapping))
            .unwrap_or(DEFAULT_FORMAT);
        if let Some(zone) = check.time_zone.as_deref()
            && !zone_is_known(zone)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("java.time.zone.ZoneRulesException: Unknown time-zone ID: {zone}"),
            });
        }
        if !quorix_index::is_readable_date_format(format) {
            continue;
        }
        for bound in check.bounds.iter().chain(&check.float_bounds) {
            let float = check.float_bounds.contains(bound);
            check_text(mapping.field_type, bound, format, float)?;
        }
    }
    Ok(())
}

/// Refuses the text of a `term`, `match` or phrase query that the format of its date field cannot
/// read. Fields of other types pass.
pub fn check_date_text(meta: &IndexMetadata, field: &str, text: &str) -> QuorixResult<()> {
    let Some(mapping) = lookup(meta, field) else {
        return Ok(());
    };
    if !matches!(mapping.field_type, FieldType::Date | FieldType::DateNanos) {
        return Ok(());
    }
    let format = quorix_index::field_date_format(mapping).unwrap_or(DEFAULT_FORMAT);
    if !quorix_index::is_readable_date_format(format) {
        return Ok(());
    }
    check_text(mapping.field_type, text, format, false).map_err(QuorixError::query_creation_failed)
}

fn check_text(kind: FieldType, text: &str, format: &str, float: bool) -> QuorixResult<()> {
    if text.is_empty() {
        return Err(QuorixError::ParseException {
            reason: "cannot parse empty date".to_owned(),
            caused_by: None,
        });
    }
    if float || !bound_fits(text, format) {
        let anchor = text.split_once("||").map_or(text, |(a, _)| a);
        return Err(QuorixError::date_parse_failed(
            text,
            format,
            &quorix_index::date_text_failure(anchor, format),
        ));
    }
    if kind == FieldType::DateNanos
        && let Some(reason) = nanos_range(text, format)
    {
        return Err(QuorixError::IllegalArgument { reason });
    }
    Ok(())
}

/// The refusal of a `date_nanos` bound outside the instants that nanoseconds since 1970 can hold,
/// from 1970 to 2262-04-11T23:47:16.854775807Z.
fn nanos_range(bound: &str, format: &str) -> Option<String> {
    if bound.contains("||") || bound.starts_with("now") {
        return None;
    }
    let (low, _) = quorix_index::parse_date_format_bounds(bound, format)?;
    if (0..=i128::from(i64::MAX)).contains(&low) {
        return None;
    }
    let seconds = i64::try_from(low.div_euclid(1_000_000_000)).ok()?;
    let nanos = u32::try_from(low.rem_euclid(1_000_000_000)).ok()?;
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = quorix_index::civil_from_days(days);
    let sign = if year > 9999 { "+" } else { "" };
    let mut text = format!(
        "{sign}{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        second_of_day / 3600,
        second_of_day / 60 % 60,
        second_of_day % 60
    );
    if nanos != 0 {
        let fraction = format!("{nanos:09}");
        let digits = if nanos % 1_000_000 == 0 {
            3
        } else if nanos % 1_000 == 0 {
            6
        } else {
            9
        };
        text.push('.');
        text.push_str(&fraction[..digits]);
    }
    let side = if low < 0 {
        "before the epoch in 1970"
    } else {
        "after 2262-04-11T23:47:16.854775807"
    };
    Some(format!(
        "date[{text}Z] is {side} and cannot be stored in nanosecond resolution"
    ))
}

fn lookup<'a>(meta: &'a IndexMetadata, path: &str) -> Option<&'a quorix_common::FieldMapping> {
    lookup_mapping(&meta.mapping, path)
}

fn lookup_mapping<'a>(
    root: &'a quorix_common::IndexMapping,
    path: &str,
) -> Option<&'a quorix_common::FieldMapping> {
    if let Some(field) = root.fields.get(path) {
        return Some(field);
    }
    let mut parts = path.split('.');
    let mut current = root.fields.get(parts.next()?)?;
    for part in parts {
        current = current.sub_fields.get(part)?;
    }
    Some(current)
}

fn is_date_math_text(text: &str) -> bool {
    text == "now"
        || text.starts_with("now+")
        || text.starts_with("now-")
        || text.starts_with("now/")
        || text.contains("||")
}

fn bound_fits(bound: &str, format: &str) -> bool {
    let (anchor, math) = match bound.split_once("||") {
        Some((anchor, math)) => (Some(anchor), math),
        None => match bound.strip_prefix("now") {
            Some(math) => (None, math),
            None => (Some(bound), ""),
        },
    };
    if !math_fits(math) {
        return false;
    }
    match anchor {
        None => true,
        Some(text) => quorix_index::parse_date_format_bounds(text, format).is_some(),
    }
}

/// Whether a `time_zone` text names a zone. Offsets and `UTC`/`GMT` forms are always accepted;
/// only region-like names that the time zone database does not know are refused.
fn zone_is_known(zone: &str) -> bool {
    let zone = zone.trim();
    let region_like = zone.contains('/')
        || (!zone.is_empty()
            && zone.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
            && !matches!(
                zone.to_ascii_uppercase().as_str(),
                "Z" | "UT" | "UTC" | "GMT"
            ));
    !region_like || jiff::tz::TimeZone::get(zone).is_ok()
}

/// Date math: `+1d`, `-2h`, `/M`, repeated.
fn math_fits(math: &str) -> bool {
    let mut chars = math.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '+' | '-' => {
                while chars.peek().is_some_and(char::is_ascii_digit) {
                    chars.next();
                }
                if !chars.next().is_some_and(is_unit) {
                    return false;
                }
            }
            '/' => {
                if !chars.next().is_some_and(is_unit) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn is_unit(c: char) -> bool {
    matches!(c, 'y' | 'M' | 'w' | 'd' | 'h' | 'H' | 'm' | 's')
}

#[cfg(test)]
mod term_tests {
    use super::*;

    #[test]
    fn term_clauses_are_collected_with_their_text() {
        let found =
            collect(br#"{"bool":{"must":[{"term":{"r":"foo"}},{"term":{"s":{"value":"bar"}}}]}}"#);
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|c| c.from_term));
        assert_eq!(found[0].bounds, vec!["foo".to_owned()]);
        assert_eq!(found[1].bounds, vec!["bar".to_owned()]);
    }
}

#[cfg(test)]
mod nanos_tests {
    use super::nanos_range;

    #[test]
    fn bounds_outside_the_nanosecond_range_are_refused_with_their_instant() {
        assert_eq!(
            nanos_range("1615075200000", "epoch_second").as_deref(),
            Some(
                "date[+53149-09-12T00:00:00Z] is after 2262-04-11T23:47:16.854775807 and cannot \
                 be stored in nanosecond resolution"
            )
        );
        assert_eq!(
            nanos_range("-5", "strict_date_optional_time||epoch_millis").as_deref(),
            Some(
                "date[1969-12-31T23:59:59.995Z] is before the epoch in 1970 and cannot be stored \
                 in nanosecond resolution"
            )
        );
        assert_eq!(nanos_range("2021-03-07", "strict_date_optional_time"), None);
        assert_eq!(nanos_range("now-1d", "strict_date_optional_time"), None);
    }

    #[test]
    fn numeric_range_refuses_date_math_bounds() {
        let mut mapping = quorix_common::IndexMapping::default();
        mapping.fields.insert(
            "ts".to_owned(),
            quorix_common::FieldMapping::new("ts", quorix_common::FieldType::Long),
        );
        mapping.fields.insert(
            "d".to_owned(),
            quorix_common::FieldMapping::new("d", quorix_common::FieldType::Date),
        );
        let sec = quorix_common::SecurityContext::unrestricted();
        let visible = crate::field_rules::FieldRules::from_resolved(&sec).visible_mapping(&mapping);
        let bad = super::collect(br#"{"range":{"ts":{"gte":"now-10m","lte":"now"}}}"#);
        let err = super::check(&visible, &bad).expect_err("date math on long must fail");
        assert!(err.to_string().contains("For input string: \"now-10m\""));

        let ok_num = super::collect(br#"{"range":{"ts":{"gte":100,"lte":200}}}"#);
        super::check(&visible, &ok_num).expect("numeric bounds allowed");

        let ok_date = super::collect(br#"{"range":{"d":{"gte":"now-10m","lte":"now"}}}"#);
        super::check(&visible, &ok_date).expect("date math allowed on date field");
    }
}
