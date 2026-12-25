//! Single-shard search response models.

use std::collections::BTreeMap;

use bytes::Bytes;
use quorix_query::TotalHits;
use serde::Serialize;

/// Typed sort value returned in OpenSearch `hit.sort` arrays and accepted by `search_after`.
#[derive(Debug, Clone, PartialEq)]
pub enum SortValue {
    /// Relevance score (`_score`).
    Score(f32),
    /// Shard-global document ordinal (`_doc`).
    Doc(u32),
    /// Cross-shard document ordinal (`_shard_doc`): `(shard_ordinal << 32) | doc`.
    ShardDoc(i64),
    /// Signed 64-bit integer (also used for `date` epoch millis).
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Double-precision floating point value.
    F64(f64),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 keyword string.
    Keyword(String),
    /// Missing value (serializes as JSON `null`).
    Missing,
}

impl SortValue {
    /// Returns `true` when this value represents a missing Doc Values entry.
    #[must_use]
    pub const fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }
}

impl Serialize for SortValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Score(v) => {
                if v.is_finite() {
                    serializer.serialize_f32(*v)
                } else {
                    serializer.serialize_none()
                }
            }
            Self::Doc(v) => serializer.serialize_u32(*v),
            Self::ShardDoc(v) => serializer.serialize_i64(*v),
            Self::I64(v) => serializer.serialize_i64(*v),
            Self::U64(v) => serializer.serialize_u64(*v),
            Self::F64(v) => {
                if v.is_finite() {
                    serializer.serialize_f64(*v)
                } else {
                    serializer.serialize_none()
                }
            }
            Self::Bool(v) => serializer.serialize_bool(*v),
            Self::Keyword(v) => serializer.serialize_str(v),
            Self::Missing => serializer.serialize_none(),
        }
    }
}

/// Typed field value returned in `hit.fields` for `docvalue_fields` / `stored_fields`.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// Signed 64-bit integer (also used for `date` epoch millis).
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Double-precision floating point value.
    F64(f64),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 keyword or string value.
    Keyword(String),
    /// Geographic point serialized as GeoJSON `{"coordinates":[lon,lat],"type":"Point"}`.
    GeoPoint {
        /// Latitude in degrees.
        lat: f64,
        /// Longitude in degrees.
        lon: f64,
    },
    /// Planar point serialized as GeoJSON `{"coordinates":[x,y],"type":"Point"}`.
    XyPoint {
        /// X coordinate.
        x: f64,
        /// Y coordinate.
        y: f64,
    },
    /// Nested array value (e.g., `constant_keyword` in `fields` API).
    Array(Vec<FieldValue>),
    /// Structured object value (e.g., `date_range`, `integer_range`, `geo_shape`).
    Object(BTreeMap<String, FieldValue>),
    /// Structured object value that keeps the order of its entries.
    Map(Vec<(String, FieldValue)>),
}

impl Serialize for FieldValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::I64(v) => serializer.serialize_i64(*v),
            Self::U64(v) => serializer.serialize_u64(*v),
            Self::F64(v) => {
                if v.is_finite() {
                    serializer.serialize_f64(*v)
                } else {
                    serializer.serialize_none()
                }
            }
            Self::Bool(v) => serializer.serialize_bool(*v),
            Self::Keyword(v) => serializer.serialize_str(v),
            Self::GeoPoint { lat, lon } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("coordinates", &[*lon, *lat])?;
                map.serialize_entry("type", "Point")?;
                map.end()
            }
            Self::XyPoint { x, y } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("coordinates", &[*x, *y])?;
                map.serialize_entry("type", "Point")?;
                map.end()
            }
            Self::Array(items) => items.serialize(serializer),
            Self::Object(map) => map.serialize(serializer),
            Self::Map(entries) => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

/// Recursive OpenSearch-compatible score explanation tree returned when `explain: true`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreExplanation {
    /// Numeric value computed at this node.
    pub value: f32,
    /// The value where Lucene explains a `long` or a `double`.
    pub exact: Option<ExactNumber>,
    /// Human-readable description of the scoring component.
    pub description: String,
    /// Child contribution nodes.
    pub details: Vec<ScoreExplanation>,
}

/// A number that a `float` cannot hold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum ExactNumber {
    /// A count, a date or a distance, printed without a fraction.
    Long(i64),
    /// A number with full precision.
    Double(f64),
}

impl ScoreExplanation {
    /// A node with a `float` value.
    #[must_use]
    pub fn new(value: f32, description: impl Into<String>, details: Vec<Self>) -> Self {
        Self {
            value,
            exact: None,
            description: description.into(),
            details,
        }
    }

    /// A node without details whose value is no `float`.
    #[must_use]
    pub fn exact(number: ExactNumber, description: impl Into<String>) -> Self {
        let value = match number {
            ExactNumber::Long(v) => v as f32,
            ExactNumber::Double(v) => v as f32,
        };
        Self {
            exact: Some(number),
            ..Self::new(value, description, Vec::new())
        }
    }
}

impl Serialize for ScoreExplanation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = serializer.serialize_struct("ScoreExplanation", 3)?;
        match &self.exact {
            Some(number) => st.serialize_field("value", number)?,
            None => st.serialize_field("value", &self.value)?,
        }
        st.serialize_field("description", &self.description)?;
        st.serialize_field("details", &self.details)?;
        st.end()
    }
}

/// Single hit returned by [`crate::LocalSearchCoordinator::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHitDocument {
    /// Target index name.
    pub index: String,
    /// Document `_id` resolved from Section 10 (`ID_PRIMARY_INDEX`).
    pub id: String,
    /// Relevance score (`None` when sorting by fields without `_score` and `track_scores == false`).
    pub score: Option<f32>,
    /// Segment ordinal within the shard's segment slice.
    pub segment_index: usize,
    /// Segment-local document ID.
    pub doc_id: u32,
    /// Projected UTF-8 JSON `_source` bytes (already filtered by `SourceFilter`, FLS, and masking).
    pub source: Option<Bytes>,
    /// Full security-projected `_source` kept for highlighting when the response omits or filters `_source`.
    pub full_source: Option<Bytes>,
    /// Sort values for this hit (empty when using default `_score DESC` without explicit `sort`).
    pub sort: Vec<SortValue>,
    /// Requested `docvalue_fields` / `stored_fields` entries.
    pub fields: BTreeMap<String, Vec<FieldValue>>,
    /// Score explanation when `explain: true`.
    pub explanation: Option<ScoreExplanation>,
}

/// Response returned by [`crate::LocalSearchCoordinator::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResponse {
    /// Elapsed wall-clock execution time in milliseconds.
    pub took_ms: u64,
    /// Whether the timeout stopped the search; the hits are then partial.
    pub timed_out: bool,
    /// Total matching hit count and relation (`eq` or `gte`).
    pub total_hits: TotalHits,
    /// Maximum relevance score among matching hits (`None` when omitted or no hits matched).
    pub max_score: Option<f32>,
    /// Winning page of hits (`from..from + size`).
    pub hits: Vec<SearchHitDocument>,
    /// Optional answer produced by the `retrieval_augmented_generation` response processor.
    pub rag_answer: Option<String>,
}

/// Response returned by [`crate::LocalSearchCoordinator::count`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CountResponse {
    /// Exact count of live, DLS-permitted matching documents.
    pub count: u64,
    /// Whether the count timed out.
    pub timed_out: bool,
}
