//! Checks of queries against the mapping of an index that OpenSearch makes while it builds the
//! query of a shard: supported query kinds per field type, value parsing for range/boolean/numeric
//! fields, the `field` of `random_score` functions, and the values compared with `_seq_no`.

use quorix_common::{FieldType, IndexMetadata, QuorixError, QuorixResult};
use quorix_query::{MultiMatchType, Query, RangeBound, RangeValue, ScoreFunctionKind, TermValue};

fn query_shard(reason: impl Into<String>) -> QuorixError {
    QuorixError::QueryShard {
        reason: reason.into(),
        cause: None,
    }
}

fn resolved_field_type(meta: &IndexMetadata, field: &str) -> Option<FieldType> {
    let f = meta.mapping.get_field_path(field)?;
    if f.field_type == FieldType::Alias {
        return f
            .alias_path
            .as_deref()
            .and_then(|target| meta.mapping.get_field_path(target))
            .map(|target| target.field_type);
    }
    Some(f.field_type)
}

/// Checks a single `(kind, field, field_type)` pair against OpenSearch's field-type query rules.
///
/// Covers `geo_point`, `geo_shape`, `binary`, and pattern/phrase-prefix/fuzzy type restrictions in
/// one table so every leaf query and multi-field query shares the exact same error type and text.
fn check_field_query(meta: &IndexMetadata, kind: &str, field: &str) -> QuorixResult<()> {
    let Some(ft) = resolved_field_type(meta, field) else {
        return Ok(());
    };
    match (ft, kind) {
        (
            FieldType::GeoPoint | FieldType::GeoShape,
            "term" | "terms" | "match" | "match_phrase" | "match_bool_prefix",
        ) => Err(query_shard(format!(
            "Geometry fields do not support exact searching, use dedicated geometry queries instead: [{field}]"
        ))),
        (FieldType::Binary, "term" | "terms" | "match" | "match_phrase" | "match_bool_prefix") => {
            Err(query_shard("Binary fields do not support searching"))
        }
        (_, "phrase prefix")
            if !matches!(
                ft,
                FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
            ) =>
        {
            Err(query_shard(format!(
                "failed to create query: Can only use phrase prefix queries on text fields - not on [{field}] which is of type [{}]",
                ft.as_str()
            )))
        }
        (_, "fuzzy")
            if !matches!(
                ft,
                FieldType::Text
                    | FieldType::Keyword
                    | FieldType::FlatObject
                    | FieldType::MatchOnlyText
                    | FieldType::SearchAsYouType
            ) =>
        {
            Err(query_shard(format!(
                "failed to create query: Can only use fuzzy queries on keyword and text fields - not on [{field}] which is of type [{}]",
                ft.as_str()
            )))
        }
        (_, "regexp" | "prefix" | "wildcard")
            if !matches!(
                ft,
                FieldType::Text
                    | FieldType::Keyword
                    | FieldType::ConstantKeyword
                    | FieldType::Wildcard
                    | FieldType::FlatObject
                    | FieldType::MatchOnlyText
                    | FieldType::SearchAsYouType
            ) =>
        {
            Err(query_shard(format!(
                "Can only use {kind} queries on keyword and text fields - not on [{field}] which is of type [{}]",
                ft.as_str()
            )))
        }
        _ => Ok(()),
    }
}

fn check_field_value(meta: &IndexMetadata, field: &str, text: &str) -> QuorixResult<()> {
    let Some(ft) = resolved_field_type(meta, field) else {
        return Ok(());
    };
    let trimmed = text.trim();
    match ft {
        FieldType::Integer | FieldType::IntegerRange => {
            if let Ok(v) = trimmed.parse::<i64>() {
                if ft == FieldType::Integer
                    && !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v)
                {
                    return Err(query_shard(format!(
                        "failed to create query: Value [{text}] is out of range for an integer"
                    )));
                }
            } else if trimmed.parse::<f64>().is_err() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("For input string: \"{text}\""),
                    },
                ));
            }
        }
        FieldType::Long | FieldType::Short | FieldType::Byte | FieldType::LongRange => {
            // OpenSearch accepts decimal representations like "5.0" on long fields and treats
            // out-of-range byte/short literals as non-matching (200 hits=0).
            if trimmed.parse::<i64>().is_err() && trimmed.parse::<f64>().is_err() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("For input string: \"{text}\""),
                    },
                ));
            }
        }
        FieldType::Float
        | FieldType::Double
        | FieldType::HalfFloat
        | FieldType::ScaledFloat
        | FieldType::FloatRange
        | FieldType::DoubleRange => {
            if trimmed.parse::<f64>().is_err() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("For input string: \"{text}\""),
                    },
                ));
            }
        }
        FieldType::Boolean if !matches!(trimmed, "true" | "false") => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: format!(
                        "Can't parse boolean value [{text}], expected [true] or [false]"
                    ),
                },
            ));
        }
        FieldType::Ip if !is_address_or_network(trimmed) => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: format!("'{text}' is not an IP string literal."),
                },
            ));
        }
        FieldType::Date | FieldType::DateNanos => {
            crate::range_strict::check_date_text(meta, field, text)?;
        }
        _ => {}
    }
    Ok(())
}

/// `10.0.0.1`, `::1` or `10.0.0.0/8`.
fn is_address_or_network(text: &str) -> bool {
    use std::net::IpAddr;
    let Some((address, length)) = text.split_once('/') else {
        return text.parse::<IpAddr>().is_ok();
    };
    match (address.parse::<IpAddr>(), length.parse::<u8>()) {
        (Ok(IpAddr::V4(_)), Ok(length)) => length <= 32,
        (Ok(IpAddr::V6(_)), Ok(length)) => length <= 128,
        _ => false,
    }
}

fn is_range_field_type(meta: &IndexMetadata, field: &str) -> bool {
    meta.mapping.get_field_path(field).is_some_and(|f| {
        matches!(
            f.field_type,
            quorix_common::FieldType::IntegerRange
                | quorix_common::FieldType::LongRange
                | quorix_common::FieldType::FloatRange
                | quorix_common::FieldType::DoubleRange
        )
    })
}

/// Strips optional field boost suffix (`^2.0`) when checking a multi-field spec.
fn strip_field_boost(spec: &str) -> &str {
    spec.split_once('^').map_or(spec, |(name, _)| name)
}

/// Fails when a `random_score` function of `query` names a field that cannot feed it.
pub(crate) fn check_field_queries(meta: &IndexMetadata, query: &Query) -> QuorixResult<()> {
    match query {
        Query::Bool(b) => {
            for sub in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                check_field_queries(meta, sub)?;
            }
        }
        Query::ConstantScore(c) => check_field_queries(meta, &c.filter)?,
        Query::Nested(n) => check_field_queries(meta, &n.query)?,
        Query::Boosting(b) => {
            check_field_queries(meta, &b.positive)?;
            check_field_queries(meta, &b.negative)?;
        }
        Query::DisMax(d) => {
            for sub in &d.queries {
                check_field_queries(meta, sub)?;
            }
        }
        Query::FunctionScore(f) => {
            check_field_queries(meta, &f.query)?;
            for func in &f.functions {
                if let Some(filter) = &func.filter {
                    check_field_queries(meta, filter)?;
                }
                // Without a seed the function hashes document ids and reads no field.
                if let Some(ScoreFunctionKind::RandomScore(rs)) = &func.kind
                    && rs.seed.is_some()
                    && let Some(field) = rs.field.as_deref()
                {
                    check_field(meta, field)?;
                } else if let Some(ScoreFunctionKind::Decay(decay)) = &func.kind
                    && let Some(f) = meta.mapping.get_field_path(&decay.field)
                    && !matches!(
                        f.field_type,
                        FieldType::Byte
                            | FieldType::Short
                            | FieldType::Integer
                            | FieldType::Long
                            | FieldType::UnsignedLong
                            | FieldType::Float
                            | FieldType::Double
                            | FieldType::HalfFloat
                            | FieldType::ScaledFloat
                            | FieldType::Date
                            | FieldType::DateNanos
                            | FieldType::GeoPoint
                    )
                {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "field [{}] is of type [{}], but only numeric types are supported.",
                            decay.field,
                            f.field_type.as_str()
                        ),
                        line: Some(1),
                        col: Some(1),
                        caused_by: None,
                    });
                } else if let Some(ScoreFunctionKind::FieldValueFactor(fvf)) = &func.kind
                    && fvf.missing.is_none()
                    && meta.mapping.get_field_path(&fvf.field).is_none()
                    && fvf.field != "_seq_no"
                {
                    return Err(query_shard(format!(
                        "Unable to find a field mapper for field [{}]. No 'missing' value defined.",
                        fvf.field
                    )));
                }
            }
        }
        Query::Regexp(q) if q.field == "_index" => {
            return Err(QuorixError::QueryShard {
                reason: "Can only use regexp queries on keyword and text fields - not on [_index] which is of type [_index]".to_owned(),
                cause: None,
            });
        }
        Query::MatchPhrasePrefix(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Can only use phrase prefix queries on text fields - not on [_index] which is of type [_index]".to_owned(),
                },
            ));
        }
        Query::Fuzzy(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Can only use fuzzy queries on keyword and text fields - not on [_index] which is of type [_index]".to_owned(),
                },
            ));
        }
        Query::Range(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Field [_index] of type [_index] does not support range queries"
                        .to_owned(),
                },
            ));
        }
        Query::Range(q) => {
            if let Some(ft) = no_range_field_type(meta, &q.field) {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!(
                            "Field [{}] of type [{ft}] does not support range queries",
                            q.field
                        ),
                    },
                ));
            }
            if matches!(
                meta.mapping.get_field_path(&q.field).map(|f| f.field_type),
                Some(FieldType::Boolean)
            ) {
                for bound in [&q.lower, &q.upper] {
                    if let RangeBound::Included(value) | RangeBound::Excluded(value) = bound {
                        let raw = match value {
                            RangeValue::Keyword(s) => s.as_str(),
                            RangeValue::Int(v) => {
                                return Err(query_shard(format!(
                                    "failed to create query: Can't parse boolean value [{v}], expected [true] or [false]"
                                )));
                            }
                            _ => continue,
                        };
                        if !matches!(raw, "true" | "false") {
                            return Err(query_shard(format!(
                                "failed to create query: Can't parse boolean value [{raw}], expected [true] or [false]"
                            )));
                        }
                    }
                }
            }
            if is_unsigned_long(meta, &q.field) {
                for bound in [&q.lower, &q.upper] {
                    if let RangeBound::Included(value) | RangeBound::Excluded(value) = bound {
                        match value {
                            RangeValue::Int(v) | RangeValue::DateMillis(v) => {
                                check_unsigned_double(*v as f64, &v.to_string())?;
                            }
                            RangeValue::Float(v) => check_unsigned_double(*v, &v.to_string())?,
                            _ => {}
                        }
                    }
                }
            } else if q.field == "_seq_no" {
                for bound in [&q.lower, &q.upper] {
                    if let RangeBound::Included(value) | RangeBound::Excluded(value) = bound {
                        match value {
                            RangeValue::Keyword(text) => check_seq_no_text(text)?,
                            RangeValue::Float(f) => check_seq_no_float(*f)?,
                            _ => {}
                        }
                    }
                }
            } else if is_range_field_type(meta, &q.field)
                || meta
                    .mapping
                    .get_field_path(&q.field)
                    .is_some_and(|f| f.field_type == quorix_common::FieldType::Boolean)
            {
                for bound in [&q.lower, &q.upper] {
                    if let RangeBound::Included(RangeValue::Keyword(text))
                    | RangeBound::Excluded(RangeValue::Keyword(text)) = bound
                    {
                        check_field_value(meta, &q.field, text)?;
                    }
                }
            }
        }
        Query::Term(q) => {
            check_field_query(meta, "term", &q.field)?;
            if is_range_field_type(meta, &q.field) {
                check_field_value(meta, &q.field, q.value.as_term_string().as_ref())?;
            } else if let TermValue::String(text) = &q.value {
                crate::range_strict::check_date_text(meta, &q.field, text)?;
            }
            if is_unsigned_long(meta, &q.field) {
                check_unsigned_term(&q.value)?;
            } else if q.field == "_seq_no" {
                check_seq_no_term(&q.value)?;
            }
        }
        Query::Terms(q) => {
            check_field_query(meta, "terms", &q.field)?;
            if is_range_field_type(meta, &q.field) {
                for value in &q.values {
                    check_field_value(meta, &q.field, value.as_term_string().as_ref())?;
                }
            } else if is_date_field_type(meta, &q.field) {
                for value in &q.values {
                    if let TermValue::String(text) = value {
                        crate::range_strict::check_date_text(meta, &q.field, text)?;
                    }
                }
            }
            if is_unsigned_long(meta, &q.field) {
                // OpenSearch reads a negative whole number of a `terms` list as its two's complement
                // and does not refuse it.
                for value in q
                    .values
                    .iter()
                    .filter(|v| !matches!(v, TermValue::Int(i) if *i < 0))
                {
                    check_unsigned_term(value)?;
                }
            } else if q.field == "_seq_no" {
                for value in &q.values {
                    check_seq_no_term(value)?;
                }
            }
        }
        Query::Match(q) => {
            if !q.lenient {
                check_field_query(meta, "match", &q.field)?;
                if is_range_field_type(meta, &q.field) || is_date_field_type(meta, &q.field) {
                    check_field_value(meta, &q.field, &q.query)?;
                }
            }
            if q.field == "_seq_no" {
                check_seq_no_text(&q.query)?;
            }
        }
        Query::MatchPhrase(q) => {
            check_field_query(meta, "match_phrase", &q.field)?;
            if is_range_field_type(meta, &q.field) || is_date_field_type(meta, &q.field) {
                check_field_value(meta, &q.field, &q.query)?;
            }
        }
        Query::MatchBoolPrefix(q) => {
            check_field_query(meta, "match_bool_prefix", &q.field)?;
            check_field_value(meta, &q.field, &q.query)?;
        }
        Query::MultiMatch(q) => {
            if q.lenient != Some(true) {
                let kind = match q.query_type {
                    MultiMatchType::Phrase => "match_phrase",
                    MultiMatchType::PhrasePrefix => "phrase prefix",
                    MultiMatchType::BoolPrefix => "match_bool_prefix",
                    _ => "match",
                };
                for field_spec in &q.fields {
                    let field = strip_field_boost(field_spec);
                    if !field.contains('*') {
                        check_field_query(meta, kind, field)?;
                        if is_range_field_type(meta, field) || is_date_field_type(meta, field) {
                            check_field_value(meta, field, &q.query)?;
                        }
                    }
                }
            }
        }
        Query::QueryString(q) => {
            if q.lenient != Some(true) {
                if let Some(df) = q.default_field.as_deref()
                    && !df.contains('*')
                {
                    check_field_query(meta, "term", df)?;
                    if is_range_field_type(meta, df) {
                        check_field_value(meta, df, &q.query)?;
                    }
                }
                for field_spec in &q.fields {
                    let field = strip_field_boost(field_spec);
                    if !field.contains('*') {
                        check_field_query(meta, "term", field)?;
                        if is_range_field_type(meta, field) {
                            check_field_value(meta, field, &q.query)?;
                        }
                    }
                }
            }
        }
        Query::SimpleQueryString(q) => {
            if q.lenient != Some(true) {
                let kind = if q.query.contains('*') {
                    "prefix"
                } else {
                    "term"
                };
                for field_spec in &q.fields {
                    let field = strip_field_boost(field_spec);
                    if !field.contains('*') {
                        check_field_query(meta, kind, field)?;
                        if is_range_field_type(meta, field) {
                            check_field_value(meta, field, &q.query)?;
                        }
                    }
                }
            }
        }
        Query::Prefix(q) => check_field_query(meta, "prefix", &q.field)?,
        Query::Wildcard(q) => check_field_query(meta, "wildcard", &q.field)?,
        Query::Regexp(q) => check_field_query(meta, "regexp", &q.field)?,
        Query::Fuzzy(q) => check_field_query(meta, "fuzzy", &q.field)?,
        Query::MatchPhrasePrefix(q) => check_field_query(meta, "phrase prefix", &q.field)?,
        Query::Intervals(q) => check_intervals_text_only(meta, &q.field)?,
        Query::MoreLikeThis(q) => {
            for field_spec in &q.fields {
                let field = strip_field_boost(field_spec);
                if !field.contains('*')
                    && let Some(f) = meta.mapping.get_field_path(field)
                    && !matches!(
                        f.field_type,
                        FieldType::Text | FieldType::Keyword | FieldType::MatchOnlyText
                    )
                {
                    return Err(query_shard(format!(
                        "failed to create query: more_like_this only supports text/keyword fields: [{field}]"
                    )));
                }
            }
        }
        Query::Knn(knn) => {
            if let Some(f) = meta.mapping.get_field_path(&knn.field)
                && let Some(cfg) = f.knn.as_ref()
            {
                let dim = cfg.dimension as usize;
                match cfg.data_type {
                    quorix_common::KnnDataType::Byte => {
                        if dim > 0 && knn.vector.len() != dim {
                            return Err(query_shard(format!(
                                "failed to create query: Query vector has invalid dimension: {}. Dimension should be: {dim}",
                                knn.vector.len()
                            )));
                        }
                        for &v in &knn.vector {
                            if !v.is_finite() || v.fract() != 0.0_f32 {
                                return Err(query_shard(
                                    "failed to create query: [data_type] field was set as [byte] in index mapping. But, KNN vector values are floats instead of byte integers",
                                ));
                            }
                            if !(-128.0_f32..=127.0_f32).contains(&v) {
                                return Err(query_shard(
                                    "failed to create query: [data_type] field was set as [byte] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]",
                                ));
                            }
                        }
                    }
                    quorix_common::KnnDataType::Binary => {
                        let expected_bytes = dim / 8;
                        if expected_bytes > 0 && knn.vector.len() != expected_bytes {
                            return Err(query_shard(format!(
                                "failed to create query: Query vector has invalid dimension: {}. Dimension should be: {dim}",
                                knn.vector.len().saturating_mul(8)
                            )));
                        }
                        for &v in &knn.vector {
                            if !v.is_finite() || v.fract() != 0.0_f32 {
                                return Err(query_shard(
                                    "failed to create query: [data_type] field was set as [binary] in index mapping. But, KNN vector values are floats instead of byte integers",
                                ));
                            }
                            if !(-128.0_f32..=127.0_f32).contains(&v) {
                                return Err(query_shard(
                                    "failed to create query: [data_type] field was set as [binary] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]",
                                ));
                            }
                        }
                    }
                    quorix_common::KnnDataType::Float => {}
                }
            }
            if let Some(filter) = knn.filter.as_deref() {
                check_field_queries(meta, filter)?;
            }
        }
        Query::DistanceFeature(q) => {
            if let Some(f) = meta.mapping.get_field_path(&q.field)
                && !matches!(
                    f.field_type,
                    FieldType::Date | FieldType::DateNanos | FieldType::GeoPoint
                )
            {
                return Err(query_shard(format!(
                    "failed to create query: Illegal data type of [{}]![distance_feature] query can only be run on a date, date_nanos or geo_point field type!",
                    f.field_type.as_str()
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_date_field_type(meta: &IndexMetadata, field: &str) -> bool {
    matches!(
        meta.mapping.get_field_path(field).map(|f| f.field_type),
        Some(FieldType::Date | FieldType::DateNanos)
    )
}

fn no_range_field_type(meta: &IndexMetadata, field: &str) -> Option<&'static str> {
    let ft = meta.mapping.get_field_path(field)?.field_type;
    match ft {
        quorix_common::FieldType::GeoPoint => Some("geo_point"),
        quorix_common::FieldType::GeoShape => Some("geo_shape"),
        quorix_common::FieldType::Binary => Some("binary"),
        _ => None,
    }
}

fn check_intervals_text_only(meta: &IndexMetadata, field: &str) -> QuorixResult<()> {
    check_text_only(meta, field, "interval")?;
    if let Some(f) = meta.mapping.get_field_path(field)
        && f.field_type != quorix_common::FieldType::Text
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Can only use interval queries on text fields - not on [{field}] which is of type [{}]",
                    f.field_type.as_str()
                ),
            },
        ));
    }
    Ok(())
}

/// A `flat_object` and the paths below it hold keywords, which these queries cannot read.
fn check_text_only(meta: &IndexMetadata, field: &str, kind: &str) -> QuorixResult<()> {
    let flat = meta
        .mapping
        .get_field_path(field)
        .is_some_and(|f| f.field_type == quorix_common::FieldType::FlatObject)
        || quorix_index::is_flat_object_ancestor(&meta.mapping, field).is_some();
    if !flat {
        return Ok(());
    }
    Err(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument {
            reason: format!(
                "Can only use {kind} queries on text fields - not on [{field}] which is of type [flat_object]"
            ),
        },
    ))
}

fn is_unsigned_long(meta: &IndexMetadata, field: &str) -> bool {
    meta.mapping
        .get_field_path(field)
        .is_some_and(|f| f.field_type == quorix_common::FieldType::UnsignedLong)
}

/// OpenSearch reads a bound as a double first: below zero and above 2^64 it is out of range.
fn check_unsigned_double(value: f64, shown: &str) -> QuorixResult<()> {
    if value < 0.0 || value >= 18_446_744_073_709_551_616.0 {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!("Value [{shown}] is out of range for an unsigned long"),
            },
        ));
    }
    Ok(())
}

fn check_unsigned_term(value: &TermValue) -> QuorixResult<()> {
    match value {
        TermValue::Int(v) => check_unsigned_double(*v as f64, &v.to_string()),
        TermValue::Float(v) => check_unsigned_double(*v, &v.to_string()),
        TermValue::String(text) => {
            let parsed = quorix_query::float_lit::parse_java_f64(text)?;
            let beyond = match quorix_common::decimal::truncated_decimal(text.trim()) {
                Some((whole, _)) => whole > i128::from(u64::MAX),
                None => parsed >= 18_446_744_073_709_551_616.0,
            };
            if parsed < 0.0 || beyond {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("Value [{text}] is out of range for an unsigned long"),
                    },
                ));
            }
            Ok(())
        }
        TermValue::Uint(_) | TermValue::Bool(_) => Ok(()),
    }
}

fn number_format_error(text: &str) -> QuorixError {
    QuorixError::query_creation_failed(QuorixError::IllegalArgument {
        reason: format!("For input string: \"{text}\""),
    })
}

/// A number is a sequence number when it has no decimal part.
fn check_seq_no_float(value: f64) -> QuorixResult<()> {
    if value.fract() == 0.0 {
        return Ok(());
    }
    Err(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument {
            reason: format!("Value [{value}] has a decimal part"),
        },
    ))
}

/// Text is a sequence number when Java's `Long.parseLong` reads it.
fn check_seq_no_text(text: &str) -> QuorixResult<()> {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && {
        let signed = text.strip_prefix('+').unwrap_or(text);
        signed.parse::<i64>().is_ok()
    } {
        return Ok(());
    }
    Err(number_format_error(text))
}

fn check_seq_no_term(value: &TermValue) -> QuorixResult<()> {
    match value {
        TermValue::Int(_) => Ok(()),
        TermValue::Float(f) => check_seq_no_float(*f),
        TermValue::String(text) => check_seq_no_text(text),
        TermValue::Uint(n) => Err(number_format_error(&n.to_string())),
        TermValue::Bool(b) => Err(number_format_error(&b.to_string())),
    }
}

fn check_field(meta: &IndexMetadata, field: &str) -> QuorixResult<()> {
    let fail = |reason: String| {
        Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument { reason },
        ))
    };
    match field {
        "_id" | "_seq_no" | "_index" => return Ok(()),
        "_version" | "_routing" | "_source" | "_field_names" | "_ignored" | "_doc_count"
        | "_nested_path" => {
            return fail(format!(
                "Fielddata is not supported on field [{field}] of type [{field}]"
            ));
        }
        _ => {}
    }
    // An index without any mapping is empty, and the function then scores by document.
    if meta.mapping.fields.is_empty() {
        return Ok(());
    }
    if let Some(mapping) = meta.mapping.get_field_path(field) {
        use quorix_common::FieldType;
        let unmapped = matches!(mapping.field_type, FieldType::Object | FieldType::Nested);
        if unmapped {
            return fail(format!(
                "Field [{field}] is not mapped on [[{}/{}]] and cannot be used as a source of random numbers.",
                meta.name, meta.uuid
            ));
        }
        if matches!(
            mapping.field_type,
            FieldType::Completion | FieldType::Binary
        ) {
            let name = mapping.field_type.as_str();
            return fail(if mapping.field_type == FieldType::Binary {
                format!(
                    "Can't load fielddata on [{field}] because fielddata is unsupported on fields of type [{name}]. Use doc values instead."
                )
            } else {
                format!("Fielddata is not supported on field [{field}] of type [{name}]")
            });
        }
        if mapping.field_type == FieldType::Text && !quorix_index::field_params(mapping).fielddata {
            return fail(no_text_fielddata(field));
        }
        return Ok(());
    }
    if quorix_index::is_flat_object_ancestor(&meta.mapping, field).is_some() {
        return Ok(());
    }
    fail(format!(
        "Field [{field}] is not mapped on [[{}/{}]] and cannot be used as a source of random numbers.",
        meta.name, meta.uuid
    ))
}

/// Why a text field without `fielddata` cannot give its values to a sort or an aggregation.
pub(crate) fn no_text_fielddata(field: &str) -> String {
    format!(
        "Text fields are not optimised for operations that require per-document field data like aggregations and sorting, so these operations are disabled by default. Please use a keyword field instead. Alternatively, set fielddata=true on [{field}] in order to load field data by uninverting the inverted index. Note that this can use significant memory."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::FieldMapping;

    fn test_meta() -> IndexMetadata {
        let mut meta = IndexMetadata {
            uuid: quorix_common::IndexUuid::from_bytes([1; 16]),
            name: "t".to_owned(),
            settings: quorix_common::IndexSettings::default(),
            mapping: quorix_common::IndexMapping::default(),
            shards: std::sync::Arc::from([]),
            allocation: Default::default(),
            shard_allocations: Vec::new(),
        };
        for (name, ft) in [
            ("d", FieldType::Date),
            ("i", FieldType::Ip),
            ("b", FieldType::Boolean),
        ] {
            meta.mapping
                .fields
                .insert(name.to_owned(), FieldMapping::new(name, ft));
        }
        let mut formatted = FieldMapping::new("f", FieldType::Date);
        formatted.meta = Some(
            [(
                quorix_index::mapping::FIELD_META_DATE_FORMAT.to_owned(),
                "dd/MM/yyyy".to_owned(),
            )]
            .into_iter()
            .collect(),
        );
        meta.mapping.fields.insert("f".to_owned(), formatted);
        meta
    }

    #[test]
    fn field_value_checks_ip_date_boolean_table() {
        let meta = test_meta();
        let cases = [
            (r#"{"match_bool_prefix":{"i":"abc"}}"#, false),
            (r#"{"match_bool_prefix":{"i":"5"}}"#, false),
            (r#"{"match_bool_prefix":{"i":"10.0.0.1"}}"#, true),
            (r#"{"match_phrase":{"d":"abc"}}"#, false),
            (r#"{"match_phrase":{"d":"2026-01-01"}}"#, true),
            (r#"{"match_phrase":{"d":"now-1d/d"}}"#, true),
            (r#"{"match":{"d":"abc"}}"#, false),
            (r#"{"match":{"d":{"query":"abc","lenient":true}}}"#, true),
            (r#"{"term":{"d":"abc"}}"#, false),
            (r#"{"terms":{"d":["2026-01-01","abc"]}}"#, false),
            (r#"{"match_phrase":{"f":"31/12/2026"}}"#, true),
            (r#"{"match_phrase":{"f":"2026-12-31"}}"#, false),
            (r#"{"match_bool_prefix":{"i":"10.0.0.0/8"}}"#, true),
            (r#"{"match_bool_prefix":{"i":"10.0.0.0/33"}}"#, false),
            (
                r#"{"multi_match":{"query":"abc","fields":["d"],"type":"phrase"}}"#,
                false,
            ),
            (r#"{"range":{"b":{"gte":"5"}}}"#, false),
            (r#"{"range":{"b":{"gte":"true"}}}"#, true),
            (
                r#"{"function_score":{"field_value_factor":{"field":"nope"}}}"#,
                false,
            ),
            (
                r#"{"function_score":{"field_value_factor":{"field":"nope","missing":1}}}"#,
                true,
            ),
        ];
        for (json, should_ok) in cases {
            let q = quorix_query::parse_query_dsl_bytes(json.as_bytes()).unwrap();
            let res = check_field_queries(&meta, &q);
            assert_eq!(res.is_ok(), should_ok, "case: {json} -> {res:?}");
        }
    }
}
