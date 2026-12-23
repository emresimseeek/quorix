//! Strict reading of the bounds of `range` queries on date fields: a bound that does not fit the
//! format of the query or of the field is refused instead of being guessed.

use quorix_common::{FieldType, IndexMetadata, QuorixError, QuorixResult};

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
    let mut check = read_spec(field, spec);
    // Number bounds of an aggregation are doubles, which the readers accept.
    check.float_bounds.clear();
    if let Some(ArenaValue::Array(ranges)) = spec.get("ranges") {
        for range in ranges.iter() {
            if let ArenaValue::Object(range) = range {
                let one = read_spec(field, range);
                check.bounds.extend(one.bounds);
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
                    found.push(read_spec(entry.key, spec));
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

fn read_spec(field: &str, spec: &DedupObject<'_>) -> RangeCheck {
    let format = match spec.get("format") {
        Some(ArenaValue::Str(f)) => Some((*f).to_owned()),
        _ => None,
    };
    let mut bounds = Vec::new();
    let mut float_bounds = Vec::new();
    for key in ["gt", "gte", "lt", "lte", "from", "to"] {
        match spec.get(key) {
            Some(ArenaValue::Str(s)) => bounds.push((*s).to_owned()),
            Some(ArenaValue::Number(n)) => {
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
pub fn check(meta: &IndexMetadata, checks: &[RangeCheck]) -> QuorixResult<()> {
    for check in checks {
        let Some(mapping) = lookup(meta, &check.field) else {
            continue;
        };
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
            // Dates of `date_nanos` start in 1970.
            let before_epoch = mapping.field_type == FieldType::DateNanos
                && bound
                    .strip_prefix('-')
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
            if float || before_epoch || !bound_fits(bound, format) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "failed to parse date field [{bound}] with format [{format}]: \
                         [failed to parse date field [{bound}] with format [{format}]]"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn lookup<'a>(meta: &'a IndexMetadata, path: &str) -> Option<&'a quorix_common::FieldMapping> {
    if let Some(field) = meta.mapping.fields.get(path) {
        return Some(field);
    }
    let mut parts = path.split('.');
    let mut current = meta.mapping.fields.get(parts.next()?)?;
    for part in parts {
        current = current.sub_fields.get(part)?;
    }
    Some(current)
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
