//! Zero-copy `doc['field']` Doc Values bridge guarded by [`SecurityContext`].
//!
//! Values are borrowed directly from a [`DocValuesProvider`] and exposed as a
//! [`ScriptDocValues`] view that reproduces OpenSearch 3.10.1 Painless
//! contracts:
//!
//! * text fields reject fielddata access with an `illegal_argument` message;
//! * `.value` on an empty/missing field returns OpenSearch's exact
//!   `illegal_state` diagnostic;
//! * multi-valued `.value` returns the sorted minimum;
//! * FLS-denied fields fail closed to an empty view and masked fields fail
//!   closed with a `ScriptError` before any raw value is exposed.

#![deny(unsafe_code)]

use quorix_common::SecurityContext;

use crate::runtime_error::ScriptError;
use crate::stdlib_math::{compare_f64, java_double_to_string};

/// Exact OpenSearch message for `.value` on an empty or missing field.
pub const EMPTY_FIELD_MESSAGE: &str = "A document doesn't have a value for a field! Use doc[<field>].size()==0 to check if a document is missing a field!";

/// Earth's mean radius in meters and exact distance helpers shared with `quorix-common`.
pub use quorix_common::geo::{EARTH_MEAN_RADIUS_METERS, haversin_meters, plane_distance_meters};

/// OpenSearch `doc['field']` mapping field kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DocValuesFieldKind {
    /// `integer` (32-bit signed).
    NumericInt,
    /// `long` (64-bit signed).
    NumericLong,
    /// `float` (32-bit IEEE-754).
    NumericFloat,
    /// `double` (64-bit IEEE-754).
    NumericDouble,
    /// `date` stored as epoch milliseconds.
    DateMillis,
    /// `date_nanos` stored as epoch nanoseconds.
    DateNanos,
    /// `unsigned_long` (64-bit unsigned).
    UnsignedLong,
    /// `boolean`.
    Boolean,
    /// `keyword` / exact-value string.
    Keyword,
    /// `binary` (raw bytes exposed as Lucene `BytesRef`).
    Binary,
    /// `geo_point`.
    GeoPoint,
    /// `text` (fielddata disabled by default).
    Text,
}

/// A borrowed geo-point value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoPoint {
    /// Latitude in degrees (`-90..=90`).
    pub lat: f64,
    /// Longitude in degrees (`-180..=180`).
    pub lon: f64,
}

impl GeoPoint {
    /// Creates a geo-point from latitude and longitude in degrees.
    #[must_use]
    pub const fn new(lat: f64, lon: f64) -> Self {
        Self { lat, lon }
    }

    /// Java `GeoPoint.getLat()`.
    #[must_use]
    pub const fn get_lat(self) -> f64 {
        self.lat
    }

    /// Java `GeoPoint.getLon()`.
    #[must_use]
    pub const fn get_lon(self) -> f64 {
        self.lon
    }

    /// Java `GeoPoint.toString()`.
    #[must_use]
    pub fn to_text(self) -> String {
        format!(
            "{}, {}",
            java_double_to_string(self.lat),
            java_double_to_string(self.lon)
        )
    }

    /// Java `GeoPoint.getLat()` alias.
    #[must_use]
    pub const fn lat(self) -> f64 {
        self.lat
    }

    /// Java `GeoPoint.getLon()` alias.
    #[must_use]
    pub const fn lon(self) -> f64 {
        self.lon
    }
}

/// Zero-copy typed slice returned by a [`DocValuesProvider`].
#[derive(Debug, Clone, Copy)]
pub enum DocValuesRef<'a> {
    /// 32-bit integer doc values.
    Int(&'a [i32]),
    /// 64-bit long doc values.
    Long(&'a [i64]),
    /// 32-bit float doc values.
    Float(&'a [f32]),
    /// 64-bit double doc values.
    Double(&'a [f64]),
    /// Epoch-millisecond date doc values.
    DateMillis(&'a [i64]),
    /// Epoch-nanosecond date doc values.
    DateNanos(&'a [i64]),
    /// Unsigned 64-bit doc values.
    UnsignedLong(&'a [u64]),
    /// Boolean doc values.
    Boolean(&'a [bool]),
    /// Keyword doc values.
    Keyword(&'a [&'a str]),
    /// Binary doc values (`BytesRef`).
    Binary(&'a [&'a [u8]]),
    /// Geo-point doc values.
    GeoPoint(&'a [GeoPoint]),
    /// Text doc values (normally rejected before exposure).
    Text(&'a [&'a str]),
}

impl<'a> DocValuesRef<'a> {
    /// Returns `true` when the slice contains no values.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the number of values in the slice.
    #[must_use]
    pub fn len(self) -> usize {
        match self {
            Self::Int(values) => values.len(),
            Self::Long(values) => values.len(),
            Self::Float(values) => values.len(),
            Self::Double(values) => values.len(),
            Self::DateMillis(values) => values.len(),
            Self::DateNanos(values) => values.len(),
            Self::UnsignedLong(values) => values.len(),
            Self::Boolean(values) => values.len(),
            Self::Keyword(values) => values.len(),
            Self::Binary(values) => values.len(),
            Self::GeoPoint(values) => values.len(),
            Self::Text(values) => values.len(),
        }
    }
}

/// Index statistics the `score` context reads through `termFreq` and its siblings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermStatistic {
    /// Frequency of a term in the document being scored.
    TermFreq,
    /// Frequency of a term over all documents.
    TotalTermFreq,
    /// Term frequencies of a field over all documents.
    SumTotalTermFreq,
    /// Number of documents that hold a term.
    DocFreq,
    /// Document frequencies of a field over all its terms.
    SumDocFreq,
}

/// Provider of zero-copy per-document doc values for one document.
pub trait DocValuesProvider {
    /// Value of `statistic` for `field` (and `term` for the term statistics), or `None` when
    /// the provider has no index behind it.
    fn term_statistic(&self, statistic: TermStatistic, field: &str, term: &str) -> Option<i64> {
        let _ = (statistic, field, term);
        None
    }

    /// Index name used in OpenSearch fielddata-disabled diagnostics.
    fn index_name(&self) -> &str {
        "index"
    }

    /// Id of the document being scored, for `randomScore`.
    fn current_doc_id(&self) -> i64 {
        0
    }

    /// Shard number that the scored document lives in, for `randomScore`.
    fn shard_id(&self) -> i32 {
        0
    }

    /// Returns the mapping kind of `field`, or `None` when the field is absent.
    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind>;

    /// Returns borrowed doc values for `field`, or `None` when absent/empty.
    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>>;
}

/// A single doc value returned by [`ScriptDocValues`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DocValue<'a> {
    /// 32-bit integer.
    Int(i32),
    /// 64-bit long.
    Long(i64),
    /// 32-bit float.
    Float(f32),
    /// 64-bit double.
    Double(f64),
    /// Epoch-millisecond date.
    DateMillis(i64),
    /// Epoch-nanosecond date.
    DateNanos(i64),
    /// Unsigned 64-bit integer.
    UnsignedLong(u64),
    /// Boolean.
    Boolean(bool),
    /// Keyword string borrowed from the provider.
    Keyword(&'a str),
    /// Binary bytes borrowed from the provider.
    Binary(&'a [u8]),
    /// Geo-point.
    GeoPoint(GeoPoint),
}

impl<'a> DocValue<'a> {
    /// Returns numeric value as `f64` when numeric/date.
    #[must_use]
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(f64::from(v)),
            Self::Long(v) | Self::DateMillis(v) => Some(v as f64),
            Self::Float(v) => Some(f64::from(v)),
            Self::Double(v) => Some(v),
            Self::DateNanos(v) => Some(v as f64),
            Self::UnsignedLong(v) => Some(v as f64),
            Self::Boolean(_) | Self::Keyword(_) | Self::Binary(_) | Self::GeoPoint(_) => None,
        }
    }

    /// Returns integer value when integral/date.
    #[must_use]
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(i64::from(v)),
            Self::Long(v) | Self::DateMillis(v) | Self::DateNanos(v) => Some(v),
            Self::UnsignedLong(v) => i64::try_from(v).ok(),
            Self::Float(_)
            | Self::Double(_)
            | Self::Boolean(_)
            | Self::Keyword(_)
            | Self::Binary(_)
            | Self::GeoPoint(_) => None,
        }
    }

    /// Returns string value when keyword.
    #[must_use]
    pub const fn as_keyword(self) -> Option<&'a str> {
        match self {
            Self::Keyword(text) => Some(text),
            _ => None,
        }
    }

    /// Returns geo-point when this is a geo value.
    #[must_use]
    pub const fn as_geo_point(self) -> Option<GeoPoint> {
        match self {
            Self::GeoPoint(point) => Some(point),
            _ => None,
        }
    }
}

/// OpenSearch's fielddata-disabled `illegal_argument` message for a text field.
#[must_use]
pub fn fielddata_disabled_message(field: &str, index: &str) -> String {
    format!(
        "Fielddata is disabled on [{field}] in [{index}]. Text fields are not optimised for operations that require per-document field data like aggregations and sorting, so these operations are disabled by default. Please use a keyword field instead. Alternatively, set fielddata=true on [{field}] in order to load field data by uninverting the inverted index. Note that this can use significant memory."
    )
}

/// Iterator over the sorted-or-provider-order values of a [`ScriptDocValues`].
pub struct DocValuesIter<'a> {
    values: Option<DocValuesRef<'a>>,
    index: usize,
}

impl<'a> Iterator for DocValuesIter<'a> {
    type Item = DocValue<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let values = self.values?;
        let index = self.index;
        if index >= values.len() {
            return None;
        }
        self.index += 1;
        doc_value_at(values, index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self
            .values
            .map_or(0, |values| values.len().saturating_sub(self.index));
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for DocValuesIter<'_> {}

fn doc_value_at(values: DocValuesRef<'_>, index: usize) -> Option<DocValue<'_>> {
    Some(match values {
        DocValuesRef::Int(items) => DocValue::Int(*items.get(index)?),
        DocValuesRef::Long(items) => DocValue::Long(*items.get(index)?),
        DocValuesRef::Float(items) => DocValue::Float(*items.get(index)?),
        DocValuesRef::Double(items) => DocValue::Double(*items.get(index)?),
        DocValuesRef::DateMillis(items) => DocValue::DateMillis(*items.get(index)?),
        DocValuesRef::DateNanos(items) => DocValue::DateNanos(*items.get(index)?),
        DocValuesRef::UnsignedLong(items) => DocValue::UnsignedLong(*items.get(index)?),
        DocValuesRef::Boolean(items) => DocValue::Boolean(*items.get(index)?),
        DocValuesRef::Keyword(items) => DocValue::Keyword(items.get(index)?),
        DocValuesRef::Binary(items) => DocValue::Binary(items.get(index)?),
        DocValuesRef::GeoPoint(items) => DocValue::GeoPoint(*items.get(index)?),
        DocValuesRef::Text(items) => DocValue::Keyword(items.get(index)?),
    })
}

fn doc_value_equals(left: DocValue<'_>, right: DocValue<'_>) -> bool {
    if let (Some(a), Some(b)) = (left.as_i64(), right.as_i64()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (left.as_f64(), right.as_f64()) {
        return compare_f64(a, b) == 0;
    }
    match (left, right) {
        (DocValue::Boolean(a), DocValue::Boolean(b)) => a == b,
        (DocValue::Keyword(a), DocValue::Keyword(b)) => a == b,
        (DocValue::Binary(a), DocValue::Binary(b)) => a == b,
        (DocValue::GeoPoint(a), DocValue::GeoPoint(b)) => a.lat == b.lat && a.lon == b.lon,
        _ => false,
    }
}

/// Zero-copy, security-guarded `doc['field']` view for a single document.
pub struct ScriptDocValues<'a> {
    field: &'a str,
    kind: Option<DocValuesFieldKind>,
    values: Option<DocValuesRef<'a>>,
    security: &'a SecurityContext,
}

impl<'a> ScriptDocValues<'a> {
    /// Creates a guarded view over `field` for one document.
    ///
    /// * FLS-denied fields fail closed to an empty view (no provider values are
    ///   ever queried or borrowed).
    /// * Masked fields fail closed with a [`ScriptError::IllegalStateMessage`].
    /// * Text fields return [`ScriptError::IllegalArgumentMessage`] with the
    ///   exact OpenSearch fielddata-disabled diagnostic.
    pub fn new<P: DocValuesProvider + ?Sized>(
        provider: &'a P,
        field: &'a str,
        security: &'a SecurityContext,
    ) -> Result<Self, ScriptError> {
        if !security.is_field_allowed(field) {
            return Ok(Self {
                field,
                kind: None,
                values: None,
                security,
            });
        }
        if let Some(rule) = security.masking_rule_for(field) {
            return Err(ScriptError::IllegalStateMessage(format!(
                "Field [{field}] is masked by field-level security rule '{}' and its raw doc values are not accessible",
                rule.field_pattern
            )));
        }
        let Some(kind) = provider.field_kind(field) else {
            return Ok(Self {
                field,
                kind: None,
                values: None,
                security,
            });
        };
        if kind == DocValuesFieldKind::Text {
            return Err(ScriptError::IllegalArgumentMessage(
                fielddata_disabled_message(field, provider.index_name()),
            ));
        }
        let values = provider.field_values(field);
        Ok(Self {
            field,
            kind: Some(kind),
            values,
            security,
        })
    }

    /// Returns the accessed field name.
    #[must_use]
    pub const fn field(&self) -> &'a str {
        self.field
    }

    /// Returns the field kind, or `None` for FLS-denied/missing fields.
    #[must_use]
    pub const fn kind(&self) -> Option<DocValuesFieldKind> {
        self.kind
    }

    /// Returns the security context guarding this view.
    #[must_use]
    pub const fn security(&self) -> &'a SecurityContext {
        self.security
    }

    /// Returns the number of doc values (`doc[field].size()`).
    #[must_use]
    pub fn size(&self) -> usize {
        self.values.map_or(0, DocValuesRef::len)
    }

    /// Java `Collection.isEmpty()`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// Returns the raw borrowed slice descriptor when authorized.
    #[must_use]
    pub const fn raw_values(&self) -> Option<DocValuesRef<'a>> {
        self.values
    }

    /// Returns the underlying `int` slice when this field is `NumericInt`.
    #[must_use]
    pub fn as_ints(&self) -> Option<&'a [i32]> {
        match self.values? {
            DocValuesRef::Int(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying `long` slice when this field is `NumericLong`.
    #[must_use]
    pub fn as_longs(&self) -> Option<&'a [i64]> {
        match self.values? {
            DocValuesRef::Long(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying `float` slice when this field is `NumericFloat`.
    #[must_use]
    pub fn as_floats(&self) -> Option<&'a [f32]> {
        match self.values? {
            DocValuesRef::Float(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying `double` slice when this field is `NumericDouble`.
    #[must_use]
    pub fn as_doubles(&self) -> Option<&'a [f64]> {
        match self.values? {
            DocValuesRef::Double(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying date-millis slice when this field is `DateMillis`.
    #[must_use]
    pub fn as_date_millis(&self) -> Option<&'a [i64]> {
        match self.values? {
            DocValuesRef::DateMillis(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying date-nanos slice when this field is `DateNanos`.
    #[must_use]
    pub fn as_date_nanos(&self) -> Option<&'a [i64]> {
        match self.values? {
            DocValuesRef::DateNanos(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying unsigned slice when this field is `UnsignedLong`.
    #[must_use]
    pub fn as_unsigned_longs(&self) -> Option<&'a [u64]> {
        match self.values? {
            DocValuesRef::UnsignedLong(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying boolean slice when this field is `Boolean`.
    #[must_use]
    pub fn as_booleans(&self) -> Option<&'a [bool]> {
        match self.values? {
            DocValuesRef::Boolean(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying keyword slice when this field is `Keyword`.
    #[must_use]
    pub fn as_keywords(&self) -> Option<&'a [&'a str]> {
        match self.values? {
            DocValuesRef::Keyword(values) => Some(values),
            DocValuesRef::Text(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the underlying geo-point slice when this field is `GeoPoint`.
    #[must_use]
    pub fn as_geo_points(&self) -> Option<&'a [GeoPoint]> {
        match self.values? {
            DocValuesRef::GeoPoint(values) => Some(values),
            _ => None,
        }
    }

    /// Java `DocValues.get(int)` with bounds checking.
    pub fn get(&self, index: usize) -> Result<DocValue<'a>, ScriptError> {
        let values = self.values.ok_or(ScriptError::IndexOutOfBounds)?;
        if index >= values.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        doc_value_at(values, index).ok_or(ScriptError::IllegalState)
    }

    /// Returns an iterator over all values in provider order.
    pub fn iter(&self) -> DocValuesIter<'a> {
        DocValuesIter {
            values: self.values,
            index: 0,
        }
    }

    /// Materializes all values in provider order.
    #[must_use]
    pub fn to_vec(&self) -> Vec<DocValue<'a>> {
        self.iter().collect()
    }

    /// Java `DocValues.getValue()` / `doc[field].value`: returns the sorted
    /// minimum across multi-valued fields.
    pub fn value(&self) -> Result<DocValue<'a>, ScriptError> {
        let Some(values) = self.values else {
            return Err(ScriptError::IllegalStateMessage(
                EMPTY_FIELD_MESSAGE.to_owned(),
            ));
        };
        if values.is_empty() {
            return Err(ScriptError::IllegalStateMessage(
                EMPTY_FIELD_MESSAGE.to_owned(),
            ));
        }
        let kind = self.kind.ok_or(ScriptError::IllegalState)?;
        let value = match (kind, values) {
            (DocValuesFieldKind::NumericInt, DocValuesRef::Int(items)) => {
                DocValue::Int(*items.iter().min().ok_or(ScriptError::IllegalState)?)
            }
            (DocValuesFieldKind::NumericLong, DocValuesRef::Long(items)) => {
                DocValue::Long(*items.iter().min().ok_or(ScriptError::IllegalState)?)
            }
            (DocValuesFieldKind::NumericFloat, DocValuesRef::Float(items)) => {
                let mut best = *items.first().ok_or(ScriptError::IllegalState)?;
                for &candidate in &items[1..] {
                    if compare_f64(f64::from(candidate), f64::from(best)) < 0 {
                        best = candidate;
                    }
                }
                DocValue::Float(best)
            }
            (DocValuesFieldKind::NumericDouble, DocValuesRef::Double(items)) => {
                let mut best = *items.first().ok_or(ScriptError::IllegalState)?;
                for &candidate in &items[1..] {
                    if compare_f64(candidate, best) < 0 {
                        best = candidate;
                    }
                }
                DocValue::Double(best)
            }
            (DocValuesFieldKind::DateMillis, DocValuesRef::DateMillis(items)) => {
                DocValue::DateMillis(*items.iter().min().ok_or(ScriptError::IllegalState)?)
            }
            (DocValuesFieldKind::DateNanos, DocValuesRef::DateNanos(items)) => {
                DocValue::DateNanos(*items.iter().min().ok_or(ScriptError::IllegalState)?)
            }
            (DocValuesFieldKind::UnsignedLong, DocValuesRef::UnsignedLong(items)) => {
                DocValue::UnsignedLong(*items.iter().min().ok_or(ScriptError::IllegalState)?)
            }
            (DocValuesFieldKind::Boolean, DocValuesRef::Boolean(items)) => {
                let min = items.iter().copied().all(|value| value);
                DocValue::Boolean(min)
            }
            (DocValuesFieldKind::Keyword, DocValuesRef::Keyword(items)) => {
                let best = *items.iter().min().ok_or(ScriptError::IllegalState)?;
                DocValue::Keyword(best)
            }
            (DocValuesFieldKind::Binary, DocValuesRef::Binary(items)) => {
                let best = *items.iter().min().ok_or(ScriptError::IllegalState)?;
                DocValue::Binary(best)
            }
            (DocValuesFieldKind::GeoPoint, DocValuesRef::GeoPoint(items)) => {
                let mut best = *items.first().ok_or(ScriptError::IllegalState)?;
                for &candidate in &items[1..] {
                    let lat_cmp = compare_f64(candidate.lat, best.lat);
                    let ordering = if lat_cmp != 0 {
                        lat_cmp
                    } else {
                        compare_f64(candidate.lon, best.lon)
                    };
                    if ordering < 0 {
                        best = candidate;
                    }
                }
                DocValue::GeoPoint(best)
            }
            (DocValuesFieldKind::Text, _) => return Err(ScriptError::IllegalArgument),
            _ => return Err(ScriptError::TypeError),
        };
        Ok(value)
    }

    /// Java `DocValues.contains(Object)`.
    #[must_use]
    pub fn contains(&self, candidate: DocValue<'_>) -> bool {
        self.iter().any(|value| doc_value_equals(value, candidate))
    }

    /// Convenience `contains` for an integral candidate.
    #[must_use]
    pub fn contains_long(&self, candidate: i64) -> bool {
        self.contains(DocValue::Long(candidate))
    }

    /// Convenience `contains` for a floating-point candidate.
    #[must_use]
    pub fn contains_double(&self, candidate: f64) -> bool {
        self.contains(DocValue::Double(candidate))
    }

    /// Convenience `contains` for a keyword candidate.
    #[must_use]
    pub fn contains_keyword(&self, candidate: &str) -> bool {
        self.contains(DocValue::Keyword(candidate))
    }

    /// Name of the OpenSearch class behind the field, for messages.
    #[must_use]
    pub const fn class_name(&self) -> &'static str {
        match self.kind {
            Some(DocValuesFieldKind::NumericInt | DocValuesFieldKind::NumericLong) => {
                "org.opensearch.index.fielddata.ScriptDocValues.Longs"
            }
            Some(DocValuesFieldKind::NumericFloat | DocValuesFieldKind::NumericDouble) => {
                "org.opensearch.index.fielddata.ScriptDocValues.Doubles"
            }
            Some(DocValuesFieldKind::DateMillis | DocValuesFieldKind::DateNanos) => {
                "org.opensearch.index.fielddata.ScriptDocValues.Dates"
            }
            Some(DocValuesFieldKind::UnsignedLong) => {
                "org.opensearch.index.fielddata.ScriptDocValues.UnsignedLongs"
            }
            Some(DocValuesFieldKind::Boolean) => {
                "org.opensearch.index.fielddata.ScriptDocValues.Booleans"
            }
            Some(DocValuesFieldKind::Keyword | DocValuesFieldKind::Text) => {
                "org.opensearch.index.fielddata.ScriptDocValues.Strings"
            }
            Some(DocValuesFieldKind::Binary) => {
                "org.opensearch.index.fielddata.ScriptDocValues.BytesRefs"
            }
            Some(DocValuesFieldKind::GeoPoint) => {
                "org.opensearch.index.fielddata.ScriptDocValues.GeoPoints"
            }
            None => "org.opensearch.index.fielddata.ScriptDocValues",
        }
    }

    fn require_geo_points(&self) -> Result<&'a [GeoPoint], ScriptError> {
        let Some(values) = self.values else {
            return Err(ScriptError::IllegalStateMessage(
                EMPTY_FIELD_MESSAGE.to_owned(),
            ));
        };
        match values {
            DocValuesRef::GeoPoint(points) if !points.is_empty() => Ok(points),
            DocValuesRef::GeoPoint(_) => Err(ScriptError::IllegalStateMessage(
                EMPTY_FIELD_MESSAGE.to_owned(),
            )),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn min_geo_point(&self) -> Result<GeoPoint, ScriptError> {
        let points = self.require_geo_points()?;
        let value = self.value()?;
        match value {
            DocValue::GeoPoint(point) => Ok(point),
            _ => {
                // Fall back to deterministic minimum if kind metadata is absent.
                let mut best = points[0];
                for &candidate in &points[1..] {
                    let lat_cmp = compare_f64(candidate.lat, best.lat);
                    let ordering = if lat_cmp != 0 {
                        lat_cmp
                    } else {
                        compare_f64(candidate.lon, best.lon)
                    };
                    if ordering < 0 {
                        best = candidate;
                    }
                }
                Ok(best)
            }
        }
    }

    /// Java `GeoPoints.getLat()`.
    pub fn get_lat(&self) -> Result<f64, ScriptError> {
        Ok(self.min_geo_point()?.lat)
    }

    /// Java `GeoPoints.getLon()`.
    pub fn get_lon(&self) -> Result<f64, ScriptError> {
        Ok(self.min_geo_point()?.lon)
    }

    /// Java `GeoPoints.getLatitude()` alias.
    pub fn get_latitude(&self) -> Result<f64, ScriptError> {
        self.get_lat()
    }

    /// Java `GeoPoints.getLongitude()` alias.
    pub fn get_longitude(&self) -> Result<f64, ScriptError> {
        self.get_lon()
    }

    /// Java `GeoPoints.arcDistance(double lat, double lon)` using Lucene's
    /// Haversine formula and Earth mean radius (meters).
    pub fn arc_distance(&self, lat: f64, lon: f64) -> Result<f64, ScriptError> {
        let point = self.min_geo_point()?;
        Ok(haversin_meters(point.lat, point.lon, lat, lon))
    }

    /// Java `GeoPoints.arcDistanceWithDefault(double lat, double lon, double defaultValue)`.
    pub fn arc_distance_with_default(
        &self,
        lat: f64,
        lon: f64,
        default: f64,
    ) -> Result<f64, ScriptError> {
        if self.is_empty() {
            return Ok(default);
        }
        self.arc_distance(lat, lon)
    }

    /// Java `GeoPoints.geohashDistance(String)` in meters.
    pub fn geohash_distance(&self, hash: &str) -> Result<f64, ScriptError> {
        let corner = geohash_corner(hash)?;
        self.arc_distance(corner.lat, corner.lon)
    }

    /// Java `GeoPoints.planeDistance(double lat, double lon)` using Lucene's
    /// equirectangular approximation (meters).
    pub fn plane_distance(&self, lat: f64, lon: f64) -> Result<f64, ScriptError> {
        let point = self.min_geo_point()?;
        Ok(plane_distance_meters(point.lat, point.lon, lat, lon))
    }

    /// Java `GeoPoints.planeDistanceWithDefault(double lat, double lon, double defaultValue)`.
    pub fn plane_distance_with_default(
        &self,
        lat: f64,
        lon: f64,
        default: f64,
    ) -> Result<f64, ScriptError> {
        if self.is_empty() {
            return Ok(default);
        }
        self.plane_distance(lat, lon)
    }
}

/// The corner of a geohash cell with the lowest latitude and longitude, the point OpenSearch
/// measures the distance to. Characters after the twelfth do not count.
fn geohash_corner(hash: &str) -> Result<GeoPoint, ScriptError> {
    const SYMBOLS: &[u8; 32] = b"0123456789bcdefghjkmnpqrstuvwxyz";
    if hash.is_empty() {
        return Err(ScriptError::IllegalArgumentMessage(
            "empty geohash".to_owned(),
        ));
    }
    let mut low = [-180.0_f64, -90.0];
    let mut size = [360.0_f64, 180.0];
    let mut axis = 0;
    for (position, symbol) in hash.chars().enumerate() {
        let Some(bits) = SYMBOLS
            .iter()
            .position(|&known| char::from(known) == symbol)
        else {
            return Err(ScriptError::IllegalArgumentMessage(format!(
                "unsupported symbol [{symbol}] in geohash [{hash}]"
            )));
        };
        if position >= 12 {
            continue;
        }
        for bit in (0..5).rev() {
            size[axis] /= 2.0;
            if bits >> bit & 1 == 1 {
                low[axis] += size[axis];
            }
            axis ^= 1;
        }
    }
    Ok(GeoPoint::new(low[1], low[0]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{FieldMaskingRule, FlsPolicy, MaskingAlgorithm};

    struct SingleProvider {
        kind: DocValuesFieldKind,
        values: DocValuesRef<'static>,
    }

    impl DocValuesProvider for SingleProvider {
        fn index_name(&self) -> &str {
            "logs-2024"
        }

        fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
            (field == "f").then_some(self.kind)
        }

        fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
            (field == "f").then_some(self.values)
        }
    }

    #[test]
    fn value_uses_sorted_minimum_and_empty_errors() {
        let provider = SingleProvider {
            kind: DocValuesFieldKind::NumericLong,
            values: DocValuesRef::Long(&[9, 3, 7]),
        };
        let security = SecurityContext::unrestricted();
        let view = ScriptDocValues::new(&provider, "f", &security).expect("view");
        assert_eq!(view.value(), Ok(DocValue::Long(3)));
        assert_eq!(view.size(), 3);
        assert!(view.contains(DocValue::Long(7)));

        let empty = ScriptDocValues::new(&provider, "missing", &security).expect("view");
        assert!(empty.is_empty());
        assert!(matches!(
            empty.value(),
            Err(ScriptError::IllegalStateMessage(message)) if message == EMPTY_FIELD_MESSAGE
        ));
    }

    #[test]
    fn text_and_security_close_fail_closed() {
        let text = SingleProvider {
            kind: DocValuesFieldKind::Text,
            values: DocValuesRef::Text(&["secret"]),
        };
        let security = SecurityContext::unrestricted();
        let err = ScriptDocValues::new(&text, "f", &security)
            .err()
            .expect("text must error");
        assert!(matches!(err, ScriptError::IllegalArgumentMessage(_)));
        assert!(
            err.detail_message()
                .contains("Fielddata is disabled on [f] in [logs-2024]")
        );
        assert!(err.detail_message().contains("fielddata=true"));

        let denied_security =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["f".to_owned()]));
        let denied = ScriptDocValues::new(&text, "f", &denied_security).expect("empty view");
        assert!(denied.is_empty());
        assert!(denied.as_keywords().is_none());

        let masked_security = SecurityContext::unrestricted()
            .with_masking_rule(FieldMaskingRule::new("f", MaskingAlgorithm::Redact));
        assert!(matches!(
            ScriptDocValues::new(&text, "f", &masked_security),
            Err(ScriptError::IllegalStateMessage(_))
        ));
    }

    #[test]
    fn geo_distances_match_haversine_and_plane() {
        static POINTS: [GeoPoint; 1] = [GeoPoint::new(40.7128, -74.0060)];
        let provider = SingleProvider {
            kind: DocValuesFieldKind::GeoPoint,
            values: DocValuesRef::GeoPoint(&POINTS),
        };
        let security = SecurityContext::unrestricted();
        let view = ScriptDocValues::new(&provider, "f", &security).expect("view");
        assert_eq!(view.get_lat(), Ok(40.7128));
        assert_eq!(view.get_lon(), Ok(-74.0060));
        let distance = view.arc_distance(51.5074, -0.1278).expect("distance");
        assert!((distance - 5_570_222.0).abs() < 50_000.0);
        assert!(view.plane_distance(51.5074, -0.1278).expect("plane") > 5_000_000.0);
    }

    #[test]
    fn geohash_distance_is_measured_to_the_corner_of_the_cell() {
        static POINTS: [GeoPoint; 1] = [GeoPoint::new(9.999999990686774, -20.500000035390258)];
        let provider = SingleProvider {
            kind: DocValuesFieldKind::GeoPoint,
            values: DocValuesRef::GeoPoint(&POINTS),
        };
        let security = SecurityContext::unrestricted();
        let view = ScriptDocValues::new(&provider, "f", &security).expect("view");
        for (hash, meters) in [
            ("s", 2_525_713.642_409_306),
            ("sxk", 5_857_309.908_383_46),
            ("u33db2", 5_620_936.500_001_03),
            ("sxk8sxk8sxk8", 5_933_568.824_896_542),
            ("sxk8sxk8sxk8sxk", 5_933_568.824_896_542),
        ] {
            let found = view.geohash_distance(hash).expect("distance");
            assert!((found - meters).abs() < 1e-6, "{hash}: {found}");
        }
        for (hash, message) in [
            ("", "empty geohash"),
            ("a!", "unsupported symbol [a] in geohash [a!]"),
            ("SXK", "unsupported symbol [S] in geohash [SXK]"),
        ] {
            let error = view.geohash_distance(hash).expect_err("bad geohash");
            assert_eq!(error.detail_message(), message);
        }
    }
}
