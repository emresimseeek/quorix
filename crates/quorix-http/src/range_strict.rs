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
    bytes.windows(7).any(|w| w == b"\"range\"")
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
    RangeCheck {
        field: field.to_owned(),
        format,
        bounds,
        float_bounds,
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
        ) {
            continue;
        }
        let format = check
            .format
            .as_deref()
            .or_else(|| quorix_index::field_date_format(mapping))
            .unwrap_or(DEFAULT_FORMAT);
        if !format_is_known(format) {
            continue;
        }
        for bound in check.bounds.iter().chain(&check.float_bounds) {
            let float = check.float_bounds.contains(bound);
            if float || !bound_fits(bound, format) {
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

/// Whether the reader of every alternative of `format` is complete, so that a refusal is right.
fn format_is_known(format: &str) -> bool {
    format.split("||").all(|alt| {
        let alt = alt.trim();
        let named = alt
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        !named
            || matches!(
                alt,
                "epoch_millis"
                    | "epoch_second"
                    | "strict_date_optional_time"
                    | "date_optional_time"
                    | "strict_date_optional_time_nanos"
                    | "iso8601"
                    | "basic_date"
                    | "date"
                    | "strict_date"
            )
    })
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
        Some(text) => {
            // Signed and expanded years are read by OpenSearch and not by every reader here.
            text.starts_with(['+', '-'])
                || quorix_index::parse_date_format_bounds(text, format).is_some()
        }
    }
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
