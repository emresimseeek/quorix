//! Shared JSON sort-value comparison for merging hit pages from remote clusters or sibling nodes.
//!
//! Orders `"-Infinity"` < finite numbers < `"Infinity"` when represented as JSON strings, compares
//! integers and floats without losing `u64` precision above `2^53`, and orders valid IPv4/IPv6
//! strings by 16-byte IPv4-mapped IPv6 network bytes.

use std::cmp::Ordering;
use std::net::IpAddr;

use serde_json::Value;

/// What a missing sort value counts as when comparing slices.
static NULL: Value = Value::Null;

/// One key of the sort of a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKey {
    /// Descending order when `true`.
    pub descending: bool,
    /// Missing values sort before present values when `true`.
    pub missing_first: bool,
}

/// Normalizes `-0.0` to `+0.0`.
#[must_use]
pub fn normalize_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn infinity_sentinel(value: &Value) -> Option<f64> {
    match value.as_str() {
        Some("Infinity") => Some(f64::INFINITY),
        Some("-Infinity") => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

fn json_type_rank(value: &Value) -> u8 {
    match value {
        Value::Null => 0,
        Value::Bool(_) => 1,
        Value::Number(_) => 2,
        Value::String(_) if infinity_sentinel(value).is_some() => 2,
        Value::String(_) => 3,
        Value::Array(_) => 4,
        Value::Object(_) => 5,
    }
}

fn json_int(n: &serde_json::Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
}

fn cmp_int_f64(i: i128, f: f64) -> Ordering {
    const MIN_I128_F64: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    const MAX_I128_PLUS_1_F64: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if f.is_nan() {
        return Ordering::Less;
    }
    if !f.is_finite() {
        return if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if f < MIN_I128_F64 {
        return Ordering::Greater;
    }
    if f >= MAX_I128_PLUS_1_F64 {
        return Ordering::Less;
    }
    let f = normalize_f64(f);
    let truncated = f.trunc();
    let trunc_i = truncated as i128;
    match i.cmp(&trunc_i) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = f - truncated;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

fn cmp_json_numbers(x: &serde_json::Number, y: &serde_json::Number) -> Ordering {
    match (json_int(x), json_int(y)) {
        (Some(a), Some(b)) => a.cmp(&b),
        (Some(a), None) => cmp_int_f64(a, y.as_f64().unwrap_or(f64::NAN)),
        (None, Some(b)) => cmp_int_f64(b, x.as_f64().unwrap_or(f64::NAN)).reverse(),
        (None, None) => normalize_f64(x.as_f64().unwrap_or(f64::NAN))
            .total_cmp(&normalize_f64(y.as_f64().unwrap_or(f64::NAN))),
    }
}

#[inline]
fn ip_to_sort_bytes(ip: IpAddr) -> [u8; 16] {
    match ip {
        IpAddr::V4(v4) => v4.to_ipv6_mapped().octets(),
        IpAddr::V6(v6) => v6.octets(),
    }
}

#[inline]
fn looks_like_ip(s: &str) -> bool {
    s.bytes()
        .next()
        .is_some_and(|b| b.is_ascii_hexdigit() || b == b':')
        && (s.contains('.') || s.contains(':'))
}

/// Compares two JSON sort values in ascending order, treating `"Infinity"` / `"-Infinity"` as
/// floating-point infinities and valid IP strings in 16-byte network order.
#[must_use]
pub fn compare_values(a: &Value, b: &Value) -> Ordering {
    json_type_rank(a)
        .cmp(&json_type_rank(b))
        .then_with(|| match (a, b) {
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
            (Value::Number(x), Value::Number(y)) => cmp_json_numbers(x, y),
            (Value::Number(x), y) => match infinity_sentinel(y) {
                Some(inf) => match json_int(x) {
                    Some(i) => cmp_int_f64(i, inf),
                    None => normalize_f64(x.as_f64().unwrap_or(f64::NAN)).total_cmp(&inf),
                },
                None => Ordering::Less,
            },
            (x, Value::Number(y)) => match infinity_sentinel(x) {
                Some(inf) => match json_int(y) {
                    Some(i) => cmp_int_f64(i, inf).reverse(),
                    None => inf.total_cmp(&normalize_f64(y.as_f64().unwrap_or(f64::NAN))),
                },
                None => Ordering::Greater,
            },
            (Value::String(x), Value::String(y)) => {
                if let (Some(ix), Some(iy)) = (infinity_sentinel(a), infinity_sentinel(b)) {
                    return ix.total_cmp(&iy);
                }
                if looks_like_ip(x)
                    && looks_like_ip(y)
                    && let (Ok(ix), Ok(iy)) = (x.parse::<IpAddr>(), y.parse::<IpAddr>())
                {
                    return ip_to_sort_bytes(ix).cmp(&ip_to_sort_bytes(iy));
                }
                x.cmp(y)
            }
            _ => a.to_string().cmp(&b.to_string()),
        })
}

/// Compares the sort value slices of two hits using `keys`.
#[must_use]
pub fn compare_sort(keys: &[SortKey], a: &[Value], b: &[Value]) -> Ordering {
    for (i, key) in keys.iter().enumerate() {
        let (x, y) = (a.get(i).unwrap_or(&NULL), b.get(i).unwrap_or(&NULL));
        let order = match (x.is_null(), y.is_null()) {
            (true, true) => Ordering::Equal,
            (true, false) => {
                if key.missing_first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (false, true) => {
                if key.missing_first {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (false, false) => {
                let order = compare_values(x, y);
                if key.descending {
                    order.reverse()
                } else {
                    order
                }
            }
        };
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn orders_infinities_large_integers_and_ips() {
        let asc_last = [SortKey {
            descending: false,
            missing_first: false,
        }];
        let desc_last = [SortKey {
            descending: true,
            missing_first: false,
        }];
        let asc_first = [SortKey {
            descending: false,
            missing_first: true,
        }];

        assert_eq!(
            compare_sort(&desc_last, &[json!(1.0)], &[json!("-Infinity")]),
            Ordering::Less
        );
        assert_eq!(
            compare_sort(&asc_first, &[json!("-Infinity")], &[json!(-1e12)]),
            Ordering::Less
        );
        assert_eq!(
            compare_sort(&asc_last, &[json!(u64::MAX)], &[json!("Infinity")]),
            Ordering::Less
        );
        assert_eq!(
            compare_values(
                &json!(9_007_199_254_740_993_u64),
                &json!(9_007_199_254_740_994_u64)
            ),
            Ordering::Less
        );
        assert_eq!(
            compare_values(&json!("10.0.0.2"), &json!("10.0.0.10")),
            Ordering::Less
        );
        assert_eq!(
            compare_values(&json!("2.0.0.1"), &json!("10.0.0.2")),
            Ordering::Less
        );
        assert_eq!(
            compare_values(&json!("::ffff:10.0.0.2"), &json!("10.0.0.10")),
            Ordering::Less
        );
    }
}
