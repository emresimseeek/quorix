//! Bounds of a `range` query on an `unsigned_long` field, rounded the way OpenSearch rounds them:
//! a fraction moves a lower bound up and cuts an upper bound off, whatever the side's flag says.

use crate::dsl::{RangeBound, RangeQuery, RangeRelation, RangeValue};

/// Exclusive upper limit of an unsigned long as a double.
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

enum Side {
    Lower,
    Upper,
}

/// What a bound turns into: a bound on `u64`, no bound at all, or no document at all.
enum Mapped {
    Bound(RangeBound),
    Open,
    Nothing,
}

fn map_bound(bound: &RangeBound, side: &Side) -> Mapped {
    let (value, inclusive) = match bound {
        RangeBound::Unbounded => return Mapped::Open,
        RangeBound::Included(v) => (v, true),
        RangeBound::Excluded(v) => (v, false),
    };
    let wrap = |u: u64, inclusive: bool| {
        let v = RangeValue::Uint(u);
        Mapped::Bound(if inclusive {
            RangeBound::Included(v)
        } else {
            RangeBound::Excluded(v)
        })
    };
    let below = || match side {
        Side::Lower => Mapped::Open,
        Side::Upper => Mapped::Nothing,
    };
    let above = || match side {
        Side::Lower => Mapped::Nothing,
        Side::Upper => Mapped::Open,
    };
    match value {
        RangeValue::Uint(u) => wrap(*u, inclusive),
        RangeValue::Int(i) | RangeValue::DateMillis(i) => match u64::try_from(*i) {
            Ok(u) => wrap(u, inclusive),
            Err(_) => below(),
        },
        RangeValue::Float(f) => {
            if f.is_nan() || *f < 0.0 {
                return below();
            }
            if *f >= TWO_POW_64 {
                return above();
            }
            let whole = f.trunc() as u64;
            match (side, f.fract() != 0.0) {
                (Side::Lower, true) => match whole.checked_add(1) {
                    Some(next) => wrap(next, true),
                    None => Mapped::Nothing,
                },
                (Side::Upper, true) => wrap(whole, true),
                (_, false) => wrap(whole, inclusive),
            }
        }
        RangeValue::Keyword(_) => Mapped::Open,
    }
}

/// `range` rewritten onto exact `u64` bounds, or `None` when no value can match.
pub(crate) fn normalize_range(q: &RangeQuery) -> Option<RangeQuery> {
    let lower = match map_bound(&q.lower, &Side::Lower) {
        Mapped::Bound(b) => b,
        Mapped::Open => RangeBound::Unbounded,
        Mapped::Nothing => return None,
    };
    let upper = match map_bound(&q.upper, &Side::Upper) {
        Mapped::Bound(b) => b,
        Mapped::Open => RangeBound::Unbounded,
        Mapped::Nothing => return None,
    };
    Some(RangeQuery {
        relation: RangeRelation::Intersects,
        field: q.field.clone(),
        lower,
        upper,
        boost: q.boost,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(lower: RangeBound, upper: RangeBound) -> RangeQuery {
        RangeQuery {
            relation: RangeRelation::Intersects,
            field: "u".to_owned(),
            lower,
            upper,
            boost: 1.0,
        }
    }

    #[test]
    fn a_fraction_moves_the_lower_bound_up_and_cuts_the_upper_one() {
        let q = range(
            RangeBound::Included(RangeValue::Float(1.5)),
            RangeBound::Excluded(RangeValue::Float(7.5)),
        );
        let n = normalize_range(&q).expect("some values may match");
        assert_eq!(n.lower, RangeBound::Included(RangeValue::Uint(2)));
        assert_eq!(n.upper, RangeBound::Included(RangeValue::Uint(7)));
    }

    #[test]
    fn bounds_beyond_the_range_open_or_close_the_query() {
        let q = range(
            RangeBound::Included(RangeValue::Int(-3)),
            RangeBound::Included(RangeValue::Float(1.0e30)),
        );
        let n = normalize_range(&q).expect("both bounds are open");
        assert_eq!(n.lower, RangeBound::Unbounded);
        assert_eq!(n.upper, RangeBound::Unbounded);
        let none = range(
            RangeBound::Included(RangeValue::Float(1.0e30)),
            RangeBound::Unbounded,
        );
        assert!(normalize_range(&none).is_none());
    }

    #[test]
    fn exact_bounds_keep_their_flags() {
        let q = range(
            RangeBound::Excluded(RangeValue::Uint(u64::MAX - 1)),
            RangeBound::Included(RangeValue::Uint(u64::MAX)),
        );
        let n = normalize_range(&q).expect("one value matches");
        assert_eq!(
            n.lower,
            RangeBound::Excluded(RangeValue::Uint(u64::MAX - 1))
        );
        assert_eq!(n.upper, RangeBound::Included(RangeValue::Uint(u64::MAX)));
    }
}
