//! Query-literal handling for the floating point field family (`float`, `half_float`, `double`).
//!
//! OpenSearch converts a `term` / `terms` / `range` literal once, when the query is built:
//! the literal is parsed like `Float.parseFloat` / `Double.parseDouble`, must be finite, and (for
//! `term`) is rounded to the precision the field stores. Points and doc values compare in the
//! IEEE total order, so `-0.0` sorts strictly before `+0.0`. This module reproduces those rules so
//! the executor converts each literal exactly once per segment evaluation instead of per document.

use std::cmp::Ordering;

use quorix_common::{QuorixError, QuorixResult};
use quorix_index::quantize_half_float;

use crate::dsl::{RangeBound, RangeQuery, RangeValue, TermValue};

/// Floating point field flavor a literal is converted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatFamily {
    /// 32-bit `float`.
    Float,
    /// binary16 `half_float`.
    HalfFloat,
    /// 64-bit `double`.
    Double,
}

impl FloatFamily {
    /// Maps a segment field type name to its family, or `None` for every other type.
    pub(crate) fn from_field_type(field_type: &str) -> Option<Self> {
        match field_type {
            "float" => Some(Self::Float),
            "half_float" => Some(Self::HalfFloat),
            "double" => Some(Self::Double),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::HalfFloat => "half_float",
            Self::Double => "double",
        }
    }
}

/// Borrowed view over the literal kinds the query AST can carry.
enum Lit<'a> {
    Str(&'a str),
    Int(i64),
    Uint(u64),
    Float(f64),
    Bool(bool),
}

impl<'a> From<&'a TermValue> for Lit<'a> {
    fn from(v: &'a TermValue) -> Self {
        match v {
            TermValue::String(s) => Lit::Str(s),
            TermValue::Int(i) => Lit::Int(*i),
            TermValue::Uint(u) => Lit::Uint(*u),
            TermValue::Float(f) => Lit::Float(*f),
            TermValue::Bool(b) => Lit::Bool(*b),
        }
    }
}

fn number_format_error(text: &str) -> QuorixError {
    QuorixError::query_creation_failed(QuorixError::IllegalArgument {
        reason: format!("For input string: \"{text}\""),
    })
}

fn non_finite_error(family: FloatFamily, shown: &str) -> QuorixError {
    QuorixError::query_creation_failed(QuorixError::IllegalArgument {
        reason: format!(
            "[{}] supports only finite values, but got [{shown}]",
            family.name()
        ),
    })
}

/// Validates the Java floating point literal grammar (decimal form only) and returns the text
/// to hand to Rust's parser, with surrounding whitespace and a `f`/`F`/`d`/`D` suffix removed.
/// `NaN` and `Infinity` are returned unchanged and resolved by the caller.
fn java_fp_text(raw: &str) -> Option<&str> {
    let t = raw.trim_matches(|c: char| c <= ' ');
    let unsigned = t.strip_prefix(['+', '-']).unwrap_or(t);
    if unsigned == "NaN" || unsigned == "Infinity" {
        return Some(t);
    }
    let body = unsigned
        .strip_suffix(['f', 'F', 'd', 'D'])
        .unwrap_or(unsigned);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all_digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if !all_digits(int_part)
        || !all_digits(frac_part)
        || (int_part.is_empty() && frac_part.is_empty())
    {
        return None;
    }
    if let Some(exp) = exponent {
        let digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
        if digits.is_empty() || !all_digits(digits) {
            return None;
        }
    }
    let cut = t.len() - unsigned.len() + body.len();
    Some(&t[..cut])
}

fn parse_java_f32(raw: &str) -> QuorixResult<f32> {
    let text = java_fp_text(raw).ok_or_else(|| number_format_error(raw))?;
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let negative = text.starts_with('-');
    match unsigned {
        "NaN" => Ok(f32::NAN),
        "Infinity" if negative => Ok(f32::NEG_INFINITY),
        "Infinity" => Ok(f32::INFINITY),
        _ => text.parse::<f32>().map_err(|_| number_format_error(raw)),
    }
}

/// Parses `raw` like `Double.parseDouble`; the error is the `NumberFormatException` query failure.
pub fn parse_java_f64(raw: &str) -> QuorixResult<f64> {
    let text = java_fp_text(raw).ok_or_else(|| number_format_error(raw))?;
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let negative = text.starts_with('-');
    match unsigned {
        "NaN" => Ok(f64::NAN),
        "Infinity" if negative => Ok(f64::NEG_INFINITY),
        "Infinity" => Ok(f64::INFINITY),
        _ => text.parse::<f64>().map_err(|_| number_format_error(raw)),
    }
}

/// Renders a finite magnitude in Java's `Float.toString` / `Double.toString` layout: plain
/// decimal between `1e-3` and `1e7`, otherwise computerized scientific notation (`1.0E10`).
fn java_decimal(plain: String, sci: String, magnitude: f64) -> String {
    if magnitude == 0.0 || (1.0e-3..1.0e7).contains(&magnitude) {
        return plain;
    }
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    if mantissa.contains('.') {
        format!("{mantissa}E{exp}")
    } else {
        format!("{mantissa}.0E{exp}")
    }
}

fn java_non_finite(v: f64) -> Option<String> {
    if v.is_nan() {
        Some("NaN".to_owned())
    } else if v.is_infinite() {
        Some(if v > 0.0 { "Infinity" } else { "-Infinity" }.to_owned())
    } else {
        None
    }
}

/// Renders an `f32` like `Float.toString` (`65520.0`, `1.0E10`, `Infinity`, `NaN`).
fn java_f32_string(v: f32) -> String {
    java_non_finite(f64::from(v))
        .unwrap_or_else(|| java_decimal(format!("{v:?}"), format!("{v:e}"), f64::from(v.abs())))
}

fn java_f64_string(v: f64) -> String {
    java_non_finite(v).unwrap_or_else(|| java_decimal(format!("{v:?}"), format!("{v:e}"), v.abs()))
}

/// Parses a literal to the single-precision value OpenSearch builds the query with, applying the
/// finite check that `float` and `half_float` share.
fn lit_to_f32(family: FloatFamily, lit: &Lit<'_>) -> QuorixResult<f32> {
    let v = match lit {
        Lit::Str(s) => parse_java_f32(s)?,
        Lit::Int(i) => *i as f32,
        Lit::Uint(u) => *u as f32,
        Lit::Float(f) => *f as f32,
        Lit::Bool(b) => return Err(number_format_error(if *b { "true" } else { "false" })),
    };
    if !v.is_finite() {
        return Err(non_finite_error(family, &java_f32_string(v)));
    }
    if family == FloatFamily::HalfFloat && !quantize_half_float(v).is_finite() {
        return Err(non_finite_error(family, &java_f32_string(v)));
    }
    Ok(v)
}

/// Parses a literal to `f64` without the finite check (range bounds on `double` accept
/// `NaN` / `Infinity`).
fn lit_to_f64_any(lit: &Lit<'_>) -> QuorixResult<f64> {
    match lit {
        Lit::Str(s) => parse_java_f64(s),
        Lit::Int(i) => Ok(*i as f64),
        Lit::Uint(u) => Ok(*u as f64),
        Lit::Float(f) => Ok(*f),
        Lit::Bool(b) => Err(number_format_error(if *b { "true" } else { "false" })),
    }
}

fn lit_to_f64(lit: &Lit<'_>) -> QuorixResult<f64> {
    let v = lit_to_f64_any(lit)?;
    if !v.is_finite() {
        return Err(non_finite_error(FloatFamily::Double, &java_f64_string(v)));
    }
    Ok(v)
}

/// Converts an exact-match literal to the value stored in doc values / points: the literal is
/// rounded to the field precision (`float` to 32 bits, `half_float` to binary16).
pub(crate) fn term_target(family: FloatFamily, value: &TermValue) -> QuorixResult<f64> {
    let lit = Lit::from(value);
    match family {
        FloatFamily::Double => lit_to_f64(&lit),
        FloatFamily::Float => lit_to_f32(family, &lit).map(f64::from),
        FloatFamily::HalfFloat => {
            lit_to_f32(family, &lit).map(|v| f64::from(quantize_half_float(v)))
        }
    }
}

fn range_literal(family: FloatFamily, value: &RangeValue) -> QuorixResult<f64> {
    let lit = match value {
        RangeValue::Int(i) => Lit::Int(*i),
        RangeValue::Uint(u) => Lit::Uint(*u),
        RangeValue::Float(f) => Lit::Float(*f),
        RangeValue::DateMillis(ms) => return Err(number_format_error(&ms.to_string())),
        RangeValue::Keyword(s) => Lit::Str(s),
    };
    match family {
        FloatFamily::Double => lit_to_f64_any(&lit),
        // Bounds are compared against the stored values without being rounded to binary16:
        // OpenSearch only widens the bound to `float`, so a half_float bound keeps its 32-bit
        // value while the finite check still applies to the binary16 rounding.
        FloatFamily::Float | FloatFamily::HalfFloat => lit_to_f32(family, &lit).map(f64::from),
    }
}

fn convert_bound(family: FloatFamily, bound: &RangeBound) -> QuorixResult<RangeBound> {
    Ok(match bound {
        RangeBound::Unbounded => RangeBound::Unbounded,
        RangeBound::Included(v) => {
            RangeBound::Included(RangeValue::Float(range_literal(family, v)?))
        }
        RangeBound::Excluded(v) => {
            RangeBound::Excluded(RangeValue::Float(range_literal(family, v)?))
        }
    })
}

/// Rewrites both bounds of `q` to the finite values the field compares against.
///
/// A `double` range may carry `NaN` / `Infinity` literals (OpenSearch accepts them and orders
/// `NaN` above `+Infinity`); stored values are always finite, so such a bound either selects
/// every value (`lt Infinity`, `lt NaN`, `gt -Infinity`) or none (`gt Infinity`, `gt NaN`,
/// `lt -Infinity`) and is rewritten to the equivalent finite bound or an empty range.
pub(crate) fn normalize_range(family: FloatFamily, q: &RangeQuery) -> QuorixResult<RangeQuery> {
    let mut lower = convert_bound(family, &q.lower)?;
    let mut upper = convert_bound(family, &q.upper)?;
    let mut empty = false;
    if let Some((v, _)) = bound_value(&lower)
        && !v.is_finite()
    {
        if v == f64::NEG_INFINITY {
            lower = RangeBound::Included(RangeValue::Float(f64::MIN));
        } else {
            empty = true;
        }
    }
    if let Some((v, _)) = bound_value(&upper)
        && !v.is_finite()
    {
        if v == f64::NEG_INFINITY {
            empty = true;
        } else {
            upper = RangeBound::Included(RangeValue::Float(f64::MAX));
        }
    }
    if empty {
        // Contradictory bounds: nothing can satisfy `v >= MAX && v <= MIN`.
        lower = RangeBound::Included(RangeValue::Float(f64::MAX));
        upper = RangeBound::Included(RangeValue::Float(f64::MIN));
    }
    Ok(RangeQuery {
        relation: crate::dsl::RangeRelation::Intersects,
        field: q.field.clone(),
        lower,
        upper,
        boost: q.boost,
    })
}

fn bound_value(bound: &RangeBound) -> Option<(f64, bool)> {
    match bound {
        RangeBound::Unbounded => None,
        RangeBound::Included(RangeValue::Float(v)) => Some((*v, true)),
        RangeBound::Excluded(RangeValue::Float(v)) => Some((*v, false)),
        RangeBound::Included(_) | RangeBound::Excluded(_) => None,
    }
}

/// `true` when a normalized bound is exactly `+0.0` or `-0.0`; the two zeros are only told apart
/// by the total-order doc values scan, not by the canonicalizing BKD keys.
pub(crate) fn range_touches_zero(q: &RangeQuery) -> bool {
    [&q.lower, &q.upper]
        .into_iter()
        .filter_map(bound_value)
        .any(|(v, _)| v == 0.0)
}

/// Total-order range predicate over a normalized range (`-0.0 < +0.0`).
pub(crate) fn total_order_range(q: &RangeQuery) -> impl Fn(f64) -> bool + use<> {
    let lo = bound_value(&q.lower);
    let hi = bound_value(&q.upper);
    move |v: f64| {
        let above = lo.is_none_or(|(b, inclusive)| match v.total_cmp(&b) {
            Ordering::Greater => true,
            Ordering::Equal => inclusive,
            Ordering::Less => false,
        });
        above
            && hi.is_none_or(|(b, inclusive)| match v.total_cmp(&b) {
                Ordering::Less => true,
                Ordering::Equal => inclusive,
                Ordering::Greater => false,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(family: FloatFamily, v: TermValue) -> QuorixResult<f64> {
        term_target(family, &v)
    }

    #[test]
    fn term_literals_round_to_field_precision() {
        let f = term(FloatFamily::Float, TermValue::Float(1999.98)).unwrap();
        assert_eq!(f, f64::from(1999.98_f32));
        assert_eq!(
            term(FloatFamily::Float, TermValue::String("0.1".into())).unwrap(),
            f64::from(0.1_f32)
        );
        assert_eq!(
            term(FloatFamily::Float, TermValue::Int(16_777_217)).unwrap(),
            16_777_216.0
        );
        assert_eq!(
            term(FloatFamily::HalfFloat, TermValue::Float(1.0005)).unwrap(),
            f64::from(1.000_976_6_f32)
        );
        // Tie between 1.0 and 1.0009765625 rounds to even (1.0).
        assert_eq!(
            term(FloatFamily::HalfFloat, TermValue::Float(1.000_488_281_25)).unwrap(),
            1.0
        );
        assert_eq!(
            term(FloatFamily::Double, TermValue::String(" 0.1 ".into())).unwrap(),
            0.1
        );
        assert!(
            term(FloatFamily::Float, TermValue::Float(-0.0))
                .unwrap()
                .is_sign_negative()
        );
    }

    #[test]
    fn invalid_literals_fail_like_opensearch() {
        let msg = |r: QuorixResult<f64>| match r {
            Err(QuorixError::QueryShard { reason, .. }) => reason,
            other => panic!("expected an error, got {other:?}"),
        };
        assert_eq!(
            msg(term(FloatFamily::Float, TermValue::Float(3.5e38))),
            "failed to create query: [float] supports only finite values, but got [Infinity]"
        );
        assert_eq!(
            msg(term(FloatFamily::HalfFloat, TermValue::Float(65520.0))),
            "failed to create query: [half_float] supports only finite values, but got [65520.0]"
        );
        assert_eq!(
            msg(term(FloatFamily::Double, TermValue::String("1e400".into()))),
            "failed to create query: [double] supports only finite values, but got [Infinity]"
        );
        assert_eq!(
            msg(term(FloatFamily::Float, TermValue::String("abc".into()))),
            "failed to create query: For input string: \"abc\""
        );
        assert_eq!(
            msg(term(FloatFamily::Float, TermValue::Bool(true))),
            "failed to create query: For input string: \"true\""
        );
        assert_eq!(
            msg(term(FloatFamily::Float, TermValue::String("NaN".into()))),
            "failed to create query: [float] supports only finite values, but got [NaN]"
        );
        assert!(term(FloatFamily::HalfFloat, TermValue::Float(65504.0)).is_ok());
    }

    fn range_matches(lower: RangeBound, upper: RangeBound, v: f64) -> bool {
        let q = RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "d".to_owned(),
            lower,
            upper,
            boost: 1.0,
        };
        let norm = normalize_range(FloatFamily::Double, &q).expect("double range");
        total_order_range(&norm)(v)
    }

    #[test]
    fn double_range_accepts_non_finite_literals() {
        let lit = |s: &str| RangeValue::Keyword(s.to_owned());
        let inc = |s: &str| RangeBound::Included(lit(s));
        let exc = |s: &str| RangeBound::Excluded(lit(s));
        let un = || RangeBound::Unbounded;
        for v in [-1.5, 0.0, 42.0, f64::MAX] {
            // all docs with the field
            assert!(range_matches(un(), exc("NaN"), v));
            assert!(range_matches(un(), inc("NaN"), v));
            assert!(range_matches(un(), exc("Infinity"), v));
            assert!(range_matches(exc("-Infinity"), un(), v));
            // no docs
            assert!(!range_matches(exc("NaN"), un(), v));
            assert!(!range_matches(exc("Infinity"), un(), v));
            assert!(!range_matches(inc("Infinity"), un(), v));
            assert!(!range_matches(un(), exc("-Infinity"), v));
            assert!(!range_matches(un(), inc("-Infinity"), v));
        }
        // A finite bound next to a non-finite one still applies.
        assert!(range_matches(inc("5"), exc("Infinity"), 6.0));
        assert!(!range_matches(inc("5"), exc("Infinity"), 4.0));
        // `term` on double stays strict.
        assert!(term(FloatFamily::Double, TermValue::String("Infinity".into())).is_err());
        // Float ranges keep the finite check.
        let q = RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "f".to_owned(),
            lower: RangeBound::Excluded(lit("Infinity")),
            upper: RangeBound::Unbounded,
            boost: 1.0,
        };
        assert!(normalize_range(FloatFamily::Float, &q).is_err());
    }

    #[test]
    fn java_literal_grammar() {
        assert_eq!(parse_java_f32("1.5f").unwrap(), 1.5);
        assert_eq!(parse_java_f64("  2e2 ").unwrap(), 200.0);
        assert!(parse_java_f32("1,5").is_err());
        assert!(parse_java_f32("inf").is_err());
        assert!(parse_java_f32("").is_err());
        assert!(parse_java_f32(".").is_err());
        assert_eq!(java_f32_string(1.0e10), "1.0E10");
        assert_eq!(java_f32_string(70000.0), "70000.0");
    }

    #[test]
    fn range_predicate_uses_total_order_for_zero() {
        let q = RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "f".into(),
            lower: RangeBound::Excluded(RangeValue::Float(-0.0)),
            upper: RangeBound::Unbounded,
            boost: 1.0,
        };
        assert!(range_touches_zero(&q));
        let p = total_order_range(&q);
        assert!(!p(-0.0));
        assert!(p(0.0));
        let q = RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            lower: RangeBound::Included(RangeValue::Float(0.0)),
            ..q
        };
        let p = total_order_range(&q);
        assert!(!p(-0.0));
        assert!(p(0.0));
    }
}
