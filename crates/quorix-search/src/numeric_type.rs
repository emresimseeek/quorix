//! `numeric_type` of a sort clause: the values of a number or date field are read as another type
//! before they are reduced to a sort key and compared.

use quorix_common::sort_mode::{reduce_f64, reduce_i64};
use quorix_index::decode_scaled_float;

use crate::request::{SortMode, SortSpec};
use crate::response::SortValue;

const NANOS_PER_MILLI: i64 = 1_000_000;

/// How the stored values of a column become values of the `numeric_type` of a sort clause.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum NumericCast {
    /// Floating point values lose their fraction.
    DoubleToLong,
    /// The scaled longs of a `scaled_float` with this factor are decoded and lose their fraction.
    ScaledToLong(f64),
    /// The scaled longs of a `scaled_float` with this factor are decoded to doubles.
    ScaledToDouble(f64),
    /// Whole numbers kept as longs (so missing sentinels use the long range).
    IdentityLong,
    /// Floats kept as doubles (so values keep full `f64` precision without shortest-f32 rounding).
    IdentityDouble,
    /// Whole numbers and milliseconds become doubles.
    LongToDouble,
    /// Nanoseconds become a double of milliseconds.
    NanosToDouble,
    /// Milliseconds become nanoseconds.
    MillisToNanos,
    /// Nanoseconds become milliseconds.
    NanosToMillis,
}

impl NumericCast {
    /// The cast of `spec` for a field of `field_type`; `None` when the values are compared as they
    /// are stored.
    pub(crate) fn of(spec: &SortSpec, field_type: &str) -> Option<Self> {
        match (spec.numeric_type.as_deref()?, field_type) {
            ("long" | "date" | "date_nanos", "double" | "float" | "half_float") => {
                Some(Self::DoubleToLong)
            }
            ("long" | "date" | "date_nanos", "scaled_float") => Some(
                spec.scaled_float_factor
                    .map_or(Self::DoubleToLong, Self::ScaledToLong),
            ),
            ("double", "scaled_float") => spec.scaled_float_factor.map(Self::ScaledToDouble),
            ("long" | "date" | "date_nanos", "integer" | "short" | "byte") => {
                Some(Self::IdentityLong)
            }
            ("double", "float" | "half_float") => Some(Self::IdentityDouble),
            ("double", "long" | "integer" | "short" | "byte" | "date") => Some(Self::LongToDouble),
            ("double", "date_nanos") => Some(Self::NanosToDouble),
            ("date_nanos", "date") => Some(Self::MillisToNanos),
            ("date", "date_nanos") => Some(Self::NanosToMillis),
            _ => None,
        }
    }

    /// The field type whose sort values look like the ones of this cast.
    pub(crate) const fn target_type(self) -> &'static str {
        match self {
            Self::LongToDouble
            | Self::NanosToDouble
            | Self::ScaledToDouble(_)
            | Self::IdentityDouble => "double",
            Self::DoubleToLong
            | Self::ScaledToLong(_)
            | Self::IdentityLong
            | Self::MillisToNanos
            | Self::NanosToMillis => "long",
        }
    }

    /// Casts one value; `None` when the cast does not apply to it.
    pub(crate) fn cast(self, value: &SortValue) -> Option<SortValue> {
        Some(match (self, value) {
            (Self::DoubleToLong | Self::ScaledToLong(_), SortValue::F64(v)) => {
                SortValue::I64(*v as i64)
            }
            (Self::ScaledToLong(factor), SortValue::I64(v)) => {
                SortValue::I64(decode_scaled_float(*v, factor) as i64)
            }
            (Self::ScaledToDouble(factor), SortValue::I64(v)) => {
                SortValue::F64(decode_scaled_float(*v, factor))
            }
            (Self::LongToDouble, SortValue::I64(v)) => SortValue::F64(*v as f64),
            (Self::NanosToDouble, SortValue::I64(v)) => {
                SortValue::F64((v / NANOS_PER_MILLI) as f64)
            }
            (Self::MillisToNanos, SortValue::I64(v)) => {
                SortValue::I64(v.saturating_mul(NANOS_PER_MILLI))
            }
            (Self::NanosToMillis, SortValue::I64(v)) => {
                SortValue::I64(v.div_euclid(NANOS_PER_MILLI))
            }
            _ => return None,
        })
    }

    /// Casts the `missing` value of a clause, which is given as a value and never as the scaled long
    /// of a `scaled_float`. For date resolution casts, OpenSearch takes a numeric `missing` value
    /// as it is without converting its unit.
    pub(crate) fn cast_missing(self, value: &SortValue) -> Option<SortValue> {
        match (self, value) {
            (Self::ScaledToLong(_), SortValue::I64(_)) => None,
            (Self::ScaledToDouble(_), SortValue::I64(v)) => Some(SortValue::F64(*v as f64)),
            (Self::MillisToNanos | Self::NanosToMillis, _) => None,
            (Self::NanosToDouble, SortValue::I64(v)) => Some(SortValue::F64(*v as f64)),
            _ => self.cast(value),
        }
    }

    /// Casts every value of one document and reduces the results to the sort key of `mode`.
    pub(crate) fn reduce<T: Copy>(
        self,
        vals: &[T],
        wrap: impl Fn(T) -> SortValue,
        mode: SortMode,
    ) -> Option<SortValue> {
        let cast = |v: &T| {
            let stored = wrap(*v);
            self.cast(&stored).unwrap_or(stored)
        };
        if let [only] = vals {
            return Some(cast(only));
        }
        let mut longs: Vec<i64> = Vec::new();
        let mut doubles: Vec<f64> = Vec::new();
        for value in vals.iter().map(cast) {
            match value {
                SortValue::I64(v) => longs.push(v),
                SortValue::F64(v) => doubles.push(v),
                _ => {}
            }
        }
        if doubles.is_empty() {
            reduce_i64(&longs, mode).map(SortValue::I64)
        } else {
            reduce_f64(&doubles, mode).map(SortValue::F64)
        }
    }

    /// Reads a `search_after` value, which has the type of the shown sort values.
    pub(crate) fn read_cursor(self, key: &mut SortValue) {
        let read = match (self.target_type(), &*key) {
            ("double", SortValue::I64(v)) => SortValue::F64(*v as f64),
            ("double", SortValue::U64(v)) => SortValue::F64(*v as f64),
            ("long", SortValue::F64(v)) => SortValue::I64(*v as i64),
            _ => return,
        };
        *key = read;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::SortField;

    fn cast_of(field_type: &str, numeric_type: &str, factor: Option<f64>) -> Option<NumericCast> {
        let mut spec = SortSpec::new(SortField::Field("f".to_owned()));
        spec.numeric_type = Some(numeric_type.to_owned());
        spec.scaled_float_factor = factor;
        NumericCast::of(&spec, field_type)
    }

    fn cast(field_type: &str, numeric_type: &str, value: SortValue) -> Option<SortValue> {
        cast_of(field_type, numeric_type, None)?.cast(&value)
    }

    #[test]
    fn numeric_type_changes_the_unit_of_a_value() {
        assert_eq!(
            cast("double", "long", SortValue::F64(-2.9)),
            Some(SortValue::I64(-2))
        );
        assert_eq!(
            cast("long", "double", SortValue::I64(5)),
            Some(SortValue::F64(5.0))
        );
        assert_eq!(
            cast("date", "date_nanos", SortValue::I64(1_500)),
            Some(SortValue::I64(1_500_000_000))
        );
        assert_eq!(
            cast("date_nanos", "date", SortValue::I64(1_999_999)),
            Some(SortValue::I64(1))
        );
        assert_eq!(
            cast_of("scaled_float", "long", Some(100.0))
                .and_then(|cast| cast.cast(&SortValue::I64(290))),
            Some(SortValue::I64(2))
        );
        // The type of the field itself and fields without numbers stay as they are.
        assert_eq!(cast_of("long", "long", None), None);
        assert_eq!(cast_of("double", "double", None), None);
        assert_eq!(cast_of("keyword", "long", None), None);
    }

    #[test]
    fn values_are_cast_before_they_are_reduced() {
        let to_long = cast_of("double", "long", None).expect("cast");
        let vals = [1.9_f64, 1.9, 1.9];
        // 1 + 1 + 1, not the whole part of 5.7.
        assert_eq!(
            to_long.reduce(&vals, SortValue::F64, SortMode::Sum),
            Some(SortValue::I64(3))
        );
        let to_double = cast_of("long", "double", None).expect("cast");
        // An average of doubles keeps its fraction, one of longs is rounded.
        assert_eq!(
            to_double.reduce(&[1_i64, 2], SortValue::I64, SortMode::Avg),
            Some(SortValue::F64(1.5))
        );
        assert_eq!(
            to_long.reduce(&[], SortValue::F64, SortMode::Min),
            None,
            "a document without a value has no key"
        );
    }

    #[test]
    fn missing_and_identity_casts_match_opensearch() {
        let sf_double = cast_of("scaled_float", "double", Some(100.0)).expect("cast");
        assert_eq!(sf_double.target_type(), "double");
        assert_eq!(
            sf_double.cast(&SortValue::I64(90)),
            Some(SortValue::F64(0.9))
        );
        assert_eq!(
            sf_double.cast_missing(&SortValue::I64(1)),
            Some(SortValue::F64(1.0))
        );

        let d_to_n = cast_of("date", "date_nanos", None).expect("cast");
        assert_eq!(d_to_n.cast_missing(&SortValue::I64(1_500)), None);

        let n_to_d = cast_of("date_nanos", "date", None).expect("cast");
        assert_eq!(n_to_d.cast_missing(&SortValue::I64(1_500)), None);

        let n_to_f = cast_of("date_nanos", "double", None).expect("cast");
        assert_eq!(
            n_to_f.cast_missing(&SortValue::I64(1_500)),
            Some(SortValue::F64(1_500.0))
        );

        let i_to_l = cast_of("integer", "long", None).expect("cast");
        assert_eq!(i_to_l.target_type(), "long");
        assert_eq!(i_to_l.cast(&SortValue::I64(42)), None);

        let i_to_d = cast_of("integer", "date", None).expect("cast");
        assert_eq!(i_to_d.target_type(), "long");

        let f_to_f = cast_of("float", "double", None).expect("cast");
        assert_eq!(f_to_f.target_type(), "double");
        assert_eq!(f_to_f.cast(&SortValue::F64(1.899_999_976_158_142)), None);

        let hf_to_f = cast_of("half_float", "double", None).expect("cast");
        assert_eq!(hf_to_f.target_type(), "double");
    }
}
