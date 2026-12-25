//! `terms` lookups: serialized bitmap values and the walk that replaces every
//! [`Query::TermsLookup`] with the `terms` query of the values it fetched.

use quorix_common::{QuorixError, QuorixResult};
use quorix_index::lucene_shape::{Part, ShapeLookup, ShapeSpec};
use roaring::{RoaringBitmap, RoaringTreemap};

use crate::dsl::{Query, TermValue, TermsLookupQuery, TermsQuery};

/// Most values one serialized bitmap may expand to.
pub const MAX_BITMAP_VALUES: u64 = 1 << 20;

fn bad_bitmap(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

/// Standard-alphabet base64 decoder; padding is optional.
pub(crate) fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3 + 3);
    let (mut acc, mut bits) = (0_u32, 0_u32);
    for c in input.trim_end_matches('=').bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(u8::try_from((acc >> bits) & 0xFF).ok()?);
        }
    }
    Some(out)
}

/// Decodes a base64 serialized roaring bitmap (32-bit or 64-bit portable format) into the
/// integers it holds.
pub fn decode_bitmap(encoded: &str) -> QuorixResult<Vec<TermValue>> {
    let bytes = base64_decode(encoded.trim()).ok_or_else(|| {
        bad_bitmap("Invalid value for bitmap type: the bitmap is not valid base64")
    })?;
    let cookie = bytes
        .first_chunk::<4>()
        .map(|c| u32::from_le_bytes(*c))
        .ok_or_else(|| bad_bitmap("Invalid value for bitmap type: the bitmap is too short"))?;
    let mut out = Vec::new();
    if cookie == 12_346 || cookie & 0xFFFF == 12_347 {
        let bitmap = RoaringBitmap::deserialize_from(bytes.as_slice())
            .map_err(|e| bad_bitmap(format!("Invalid value for bitmap type: {e}")))?;
        check_len(bitmap.len())?;
        out.extend(bitmap.iter().map(|v| TermValue::Int(i64::from(v))));
    } else {
        let bitmap = RoaringTreemap::deserialize_from(bytes.as_slice())
            .map_err(|e| bad_bitmap(format!("Invalid value for bitmap type: {e}")))?;
        check_len(bitmap.len())?;
        for v in &bitmap {
            out.push(match i64::try_from(v) {
                Ok(v) => TermValue::Int(v),
                Err(_) => TermValue::Uint(v),
            });
        }
    }
    Ok(out)
}

fn check_len(len: u64) -> QuorixResult<()> {
    if len > MAX_BITMAP_VALUES {
        return Err(bad_bitmap(format!(
            "Invalid value for bitmap type: the bitmap holds [{len}] values, more than the allowed [{MAX_BITMAP_VALUES}]"
        )));
    }
    Ok(())
}

/// Returns `true` when `query` holds a [`Query::TermsLookup`] at any depth.
#[must_use]
pub fn contains_terms_lookup(query: &Query) -> bool {
    match query {
        Query::TermsLookup(_) => true,
        Query::GeoShape(q) => q.shape.lookup.is_some(),
        Query::XyShape(q) => q.shape.lookup.is_some(),
        Query::Bool(b) => [&b.must, &b.filter, &b.should, &b.must_not]
            .into_iter()
            .any(|v| v.iter().any(contains_terms_lookup)),
        Query::ConstantScore(q) => contains_terms_lookup(&q.filter),
        Query::Boosting(q) => {
            contains_terms_lookup(&q.positive) || contains_terms_lookup(&q.negative)
        }
        Query::DisMax(q) => q.queries.iter().any(contains_terms_lookup),
        Query::FunctionScore(q) => {
            contains_terms_lookup(&q.query)
                || q.functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(contains_terms_lookup))
        }
        Query::ScriptScore(q) => contains_terms_lookup(&q.query),
        Query::Sltr(q) => q
            .model
            .features
            .iter()
            .filter_map(|f| f.query.as_ref())
            .any(contains_terms_lookup),
        Query::Pinned(q) => contains_terms_lookup(&q.organic),
        Query::Nested(q) => contains_terms_lookup(&q.query),
        Query::HasChild(q) => contains_terms_lookup(&q.query),
        Query::HasParent(q) => contains_terms_lookup(&q.query),
        Query::Knn(q) => q.filter.as_deref().is_some_and(contains_terms_lookup),
        Query::Hybrid(q) => {
            q.queries.iter().any(contains_terms_lookup)
                || q.filter.as_deref().is_some_and(contains_terms_lookup)
        }
        _ => false,
    }
}

/// Replaces every [`Query::TermsLookup`] of `query` with the `terms` query over the values that
/// `fetch` returns for it.
pub fn resolve_terms_lookups(
    query: &Query,
    fetch: &mut dyn FnMut(&TermsLookupQuery) -> QuorixResult<Vec<TermValue>>,
) -> QuorixResult<Query> {
    resolve_lookups(query, fetch, &mut |_, _| Ok(Vec::new()))
}

/// Fetcher of a pre-indexed shape: the lookup and whether the field is cartesian.
pub type ShapeFetch<'a> = dyn FnMut(&ShapeLookup, bool) -> QuorixResult<Vec<Part>> + 'a;

/// Replaces the `terms` lookups and the `indexed_shape` references of `query`.
pub fn resolve_lookups(
    query: &Query,
    fetch: &mut dyn FnMut(&TermsLookupQuery) -> QuorixResult<Vec<TermValue>>,
    fetch_shape: &mut ShapeFetch<'_>,
) -> QuorixResult<Query> {
    let mut rec = |q: &Query| resolve_lookups(q, fetch, fetch_shape);
    Ok(match query {
        Query::GeoShape(q) if q.shape.lookup.is_some() => {
            let mut out = q.clone();
            if let Some(lookup) = q.shape.lookup.as_ref() {
                out.shape = ShapeSpec::of(fetch_shape(lookup, false)?);
            }
            Query::GeoShape(out)
        }
        Query::XyShape(q) if q.shape.lookup.is_some() => {
            let mut out = q.clone();
            if let Some(lookup) = q.shape.lookup.as_ref() {
                out.shape = ShapeSpec::of(fetch_shape(lookup, true)?);
            }
            Query::XyShape(out)
        }
        Query::TermsLookup(l) => Query::Terms(TermsQuery {
            field: l.field.clone(),
            values: fetch(l)?,
            boost: l.boost,
        }),
        Query::Bool(q) => {
            let mut out = q.clone();
            for (dst, src) in [
                (&mut out.must, &q.must),
                (&mut out.filter, &q.filter),
                (&mut out.should, &q.should),
                (&mut out.must_not, &q.must_not),
            ] {
                *dst = src.iter().map(&mut rec).collect::<QuorixResult<_>>()?;
            }
            Query::Bool(out)
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rec(&q.filter)?);
            Query::ConstantScore(out)
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rec(&q.positive)?);
            out.negative = Box::new(rec(&q.negative)?);
            Query::Boosting(out)
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(&mut rec)
                .collect::<QuorixResult<_>>()?;
            Query::DisMax(out)
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rec(&q.query)?);
            for func in &mut out.functions {
                if let Some(f) = &func.filter {
                    func.filter = Some(rec(f)?);
                }
            }
            Query::FunctionScore(out)
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rec(&q.query)?);
            Query::ScriptScore(out)
        }
        Query::Sltr(q) => Query::Sltr(q.try_map_queries(&mut rec)?),
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rec(&q.organic)?);
            Query::Pinned(out)
        }
        Query::Nested(q) => {
            let mut out = q.clone();
            out.query = Box::new(rec(&q.query)?);
            Query::Nested(out)
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            out.query = Box::new(rec(&q.query)?);
            Query::HasChild(out)
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            out.query = Box::new(rec(&q.query)?);
            Query::HasParent(out)
        }
        Query::Knn(q) => {
            let mut out = q.clone();
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rec(filter)?));
            }
            Query::Knn(out)
        }
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(&mut rec)
                .collect::<QuorixResult<_>>()?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rec(filter)?));
            }
            Query::Hybrid(out)
        }
        other => other.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_32_bit_bitmap() {
        let values = decode_bitmap("OjAAAAEAAAAAAAEAEAAAAG8A3gA=").unwrap();
        assert_eq!(values, vec![TermValue::Int(111), TermValue::Int(222)]);
    }

    #[test]
    fn decodes_64_bit_bitmap() {
        let values = decode_bitmap("AQAAAAAAAADoAAAAOjAAAAEAAAClAAAAEAAAAAEQ").map(|v| v.len());
        assert!(values.is_ok());
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode_bitmap("not base64!").is_err());
        assert!(decode_bitmap("AAAA").is_err());
    }
}
