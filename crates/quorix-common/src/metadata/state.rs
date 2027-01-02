//! Canonical cluster metadata types, coarse CoW [`ClusterState`], deterministic
//! [`PutMappingDelta`] partial-apply, and pure state transition logic.

#![deny(unsafe_code)]

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use super::cluster::{
    ClusterNode, HISTORY_PLACEMENT_VERSION, IndexAllocation, LATEST_PLACEMENT_VERSION,
    PRIMARY_TERM_PLACEMENT_VERSION, RESIZE_OWNER_CUSTOM_KIND, RESIZE_OWNER_PLACEMENT_VERSION,
    ResizeOwner, SHARD_PLACEMENT_VERSION, STEP_ASIDE_PLACEMENT_VERSION, is_zero,
};

fn has_resize_marker_and_blocks(settings: &IndexSettings) -> bool {
    let is_true = |key: &str| {
        settings
            .extra
            .get(key)
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    };
    is_true("__quorix_resize_in_progress")
        && is_true("index.blocks.write")
        && is_true("index.blocks.read")
}
use super::templates::{
    AliasAction, AliasDefinition, ComponentTemplate, DataStreamMetadata, IndexTemplate,
    IngestPipelineMetadata, LegacyIndexTemplate, patterns_actually_overlap, wildcard_match,
};
use crate::CoarseMap;
use crate::error::{QuorixError, QuorixResult};
use crate::ids::{IndexUuid, NodeId, PrimaryTerm, ShardId};

/// Default OpenSearch `index.mapping.total_fields.limit`.
pub const DEFAULT_TOTAL_FIELDS_LIMIT: usize = 1_000;

/// Default OpenSearch `index.mapping.depth.limit`.
pub const DEFAULT_MAPPING_DEPTH_LIMIT: usize = 20;

/// Default OpenSearch `index.mapping.ignore_malformed`.
pub const DEFAULT_IGNORE_MALFORMED: bool = false;

/// Default OpenSearch `index.mapping.coerce`.
pub const DEFAULT_COERCE: bool = true;

/// Default index refresh interval in milliseconds (`1s`).
pub const DEFAULT_REFRESH_INTERVAL_MS: u64 = 1_000;

/// Default number of primary shards for newly created indices.
pub const DEFAULT_NUMBER_OF_SHARDS: u32 = 1;

/// Default number of replica shards per primary for newly created indices.
pub const DEFAULT_NUMBER_OF_REPLICAS: u32 = 1;

mod serde_arc_slice {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<T, S>(value: &Arc<[T]>, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Serialize,
        S: Serializer,
    {
        value.as_ref().serialize(serializer)
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Arc<[T]>, D::Error>
    where
        T: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Vec::<T>::deserialize(deserializer).map(Arc::from)
    }
}

/// Lifecycle state of a shard copy in [`ClusterState`] routing tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ShardState {
    /// Shard copy is initializing or recovering.
    Initializing,
    /// Shard copy is active and serving traffic.
    Started,
    /// Shard copy is actively relocating to another node.
    Relocating,
    /// Shard copy is not currently assigned to any node.
    Unassigned,
}

impl ShardState {
    /// Returns the canonical OpenSearch uppercase shard state string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Initializing => "INITIALIZING",
            Self::Started => "STARTED",
            Self::Relocating => "RELOCATING",
            Self::Unassigned => "UNASSIGNED",
        }
    }
}

impl fmt::Display for ShardState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Routing record for a single shard copy (primary or replica).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShardRouting {
    /// Owning index UUID.
    pub index_uuid: IndexUuid,
    /// Zero-based shard number within the index.
    pub shard_id: ShardId,
    /// `true` for the primary copy, `false` for replicas.
    pub primary: bool,
    /// Assigned cluster node ID, or `None` when unassigned.
    pub node_id: Option<NodeId>,
    /// Current lifecycle state of this shard copy.
    pub state: ShardState,
    /// Monotonically increasing primary term (`0` when unassigned).
    pub primary_term: PrimaryTerm,
}

pub(crate) fn sort_shards_canonically(shards: &mut [ShardRouting]) {
    shards.sort_by(|a, b| {
        (a.shard_id, !a.primary, &a.node_id, a.state, a.primary_term).cmp(&(
            b.shard_id,
            !b.primary,
            &b.node_id,
            b.state,
            b.primary_term,
        ))
    });
}

/// OpenSearch 3.10.1-aligned field mapping types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldType {
    /// Full-text analyzed string (`text`).
    Text,
    /// Exact-value keyword string (`keyword`).
    Keyword,
    /// Single constant keyword value (`constant_keyword`).
    ConstantKeyword,
    /// Wildcard-optimized string (`wildcard`).
    Wildcard,
    /// Space-optimized text without positions/norms (`match_only_text`).
    MatchOnlyText,
    /// FST completion suggester (`completion`).
    Completion,
    /// Prefix/infix autocomplete text (`search_as_you_type`).
    SearchAsYouType,
    /// Indexed token count of analyzed text (`token_count`).
    TokenCount,
    /// Signed 8-bit integer (`byte`).
    Byte,
    /// Signed 16-bit integer (`short`).
    Short,
    /// Signed 32-bit integer (`integer`).
    Integer,
    /// Signed 64-bit integer (`long`).
    Long,
    /// Unsigned 64-bit integer (`unsigned_long`).
    UnsignedLong,
    /// IEEE 754 16-bit float (`half_float`).
    HalfFloat,
    /// IEEE 754 32-bit float (`float`).
    Float,
    /// IEEE 754 64-bit float (`double`).
    Double,
    /// Fixed-scale decimal stored as integer (`scaled_float`).
    ScaledFloat,
    /// Boolean (`boolean`).
    Boolean,
    /// Timestamp (`date`).
    Date,
    /// Nanosecond-precision timestamp (`date_nanos`).
    DateNanos,
    /// 32-bit signed integer range (`integer_range`).
    IntegerRange,
    /// 32-bit floating-point range (`float_range`).
    FloatRange,
    /// 64-bit signed integer range (`long_range`).
    LongRange,
    /// 64-bit floating-point range (`double_range`).
    DoubleRange,
    /// Timestamp range (`date_range`).
    DateRange,
    /// IPv4/IPv6 address range (`ip_range`).
    IpRange,
    /// Nested JSON object (`object`).
    Object,
    /// Flattened object (`flat_object`, OpenSearch 3.10.1 name).
    FlatObject,
    /// Block-join nested object array (`nested`).
    Nested,
    /// Parent-child join relation (`join`).
    Join,
    /// Field alias (`alias`).
    Alias,
    /// IPv4 / IPv6 address (`ip`).
    Ip,
    /// Latitude/longitude point (`geo_point`).
    GeoPoint,
    /// GeoJSON shape (`geo_shape`).
    GeoShape,
    /// Cartesian 2D point (`xy_point`).
    XyPoint,
    /// Cartesian 2D shape (`xy_shape`).
    XyShape,
    /// Dense vector field (`knn_vector`).
    KnnVector,
    /// Sparse vector field (`sparse_vector`).
    SparseVector,
    /// Single numeric ranking feature (`rank_feature`).
    RankFeature,
    /// Map of numeric ranking features (`rank_features`).
    RankFeatures,
    /// Script-computed derived field (`derived`, OpenSearch 3.10.1 name).
    Derived,
    /// Neural-search managed semantic field (`semantic`).
    Semantic,
    /// Reverse percolator query field (`percolator`).
    Percolator,
    /// Base64-encoded binary blob (`binary`).
    Binary,
    /// Software version string (`version`).
    Version,
}

impl FieldType {
    /// Returns the canonical OpenSearch `type` string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Keyword => "keyword",
            Self::ConstantKeyword => "constant_keyword",
            Self::Wildcard => "wildcard",
            Self::MatchOnlyText => "match_only_text",
            Self::Completion => "completion",
            Self::SearchAsYouType => "search_as_you_type",
            Self::TokenCount => "token_count",
            Self::Byte => "byte",
            Self::Short => "short",
            Self::Integer => "integer",
            Self::Long => "long",
            Self::UnsignedLong => "unsigned_long",
            Self::HalfFloat => "half_float",
            Self::Float => "float",
            Self::Double => "double",
            Self::ScaledFloat => "scaled_float",
            Self::Boolean => "boolean",
            Self::Date => "date",
            Self::DateNanos => "date_nanos",
            Self::IntegerRange => "integer_range",
            Self::FloatRange => "float_range",
            Self::LongRange => "long_range",
            Self::DoubleRange => "double_range",
            Self::DateRange => "date_range",
            Self::IpRange => "ip_range",
            Self::Object => "object",
            Self::FlatObject => "flat_object",
            Self::Nested => "nested",
            Self::Join => "join",
            Self::Alias => "alias",
            Self::Ip => "ip",
            Self::GeoPoint => "geo_point",
            Self::GeoShape => "geo_shape",
            Self::XyPoint => "xy_point",
            Self::XyShape => "xy_shape",
            Self::KnnVector => "knn_vector",
            Self::SparseVector => "sparse_vector",
            Self::RankFeature => "rank_feature",
            Self::RankFeatures => "rank_features",
            Self::Derived => "derived",
            Self::Semantic => "semantic",
            Self::Percolator => "percolator",
            Self::Binary => "binary",
            Self::Version => "version",
        }
    }
}

impl fmt::Display for FieldType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenSearch 3.10.1 dynamic mapping mode (`true` | `false` | `"strict"`).
///
/// Deserializes JSON booleans `true`/`false` as well as case-sensitive strings `"true"`,
/// `"false"`, and `"strict"`. Serializes canonically as `"true"`, `"false"`, or `"strict"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum DynamicMappingMode {
    /// Dynamically infer and add unknown fields to the mapping (default).
    #[default]
    True,
    /// Ignore unknown fields for mapping/indexing while retaining them in `_source`.
    False,
    /// Reject documents introducing unknown fields with `400 strict_dynamic_mapping_exception`.
    Strict,
    /// Like `False`, but a field that a dynamic template matches is mapped.
    FalseAllowTemplates,
    /// Like `Strict`, but a field that a dynamic template matches is mapped.
    StrictAllowTemplates,
}

impl DynamicMappingMode {
    /// Returns the canonical OpenSearch string representation (`"true"`, `"false"`, `"strict"`).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::True => "true",
            Self::False => "false",
            Self::Strict => "strict",
            Self::FalseAllowTemplates => "false_allow_templates",
            Self::StrictAllowTemplates => "strict_allow_templates",
        }
    }
}

impl DynamicMappingMode {
    /// Whether a dynamic template can map a field this mode would otherwise refuse or ignore.
    #[must_use]
    pub const fn allows_templates(self) -> bool {
        matches!(self, Self::FalseAllowTemplates | Self::StrictAllowTemplates)
    }

    /// The mode that decides about one unmapped field; `template_matches` tells whether a
    /// dynamic template covers it.
    #[must_use]
    pub const fn resolved(self, template_matches: bool) -> Self {
        if self.allows_templates() && template_matches {
            Self::True
        } else {
            self
        }
    }
}

impl fmt::Display for DynamicMappingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for DynamicMappingMode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DynamicMappingMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DynamicMappingModeVisitor;

        impl de::Visitor<'_> for DynamicMappingModeVisitor {
            type Value = DynamicMappingMode;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    r#"boolean true/false or string "true", "false", "strict", "false_allow_templates" or "strict_allow_templates""#,
                )
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(if value {
                    DynamicMappingMode::True
                } else {
                    DynamicMappingMode::False
                })
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match value {
                    "true" => Ok(DynamicMappingMode::True),
                    "false" => Ok(DynamicMappingMode::False),
                    "strict" => Ok(DynamicMappingMode::Strict),
                    "false_allow_templates" => Ok(DynamicMappingMode::FalseAllowTemplates),
                    "strict_allow_templates" => Ok(DynamicMappingMode::StrictAllowTemplates),
                    other => Err(E::invalid_value(de::Unexpected::Str(other), &self)),
                }
            }
        }

        deserializer.deserialize_any(DynamicMappingModeVisitor)
    }
}

const fn default_true() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_true(value: &bool) -> bool {
    *value
}

const fn default_mapping_depth_limit() -> usize {
    DEFAULT_MAPPING_DEPTH_LIMIT
}

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct StringOrVecVisitor;

    impl<'de> de::Visitor<'de> for StringOrVecVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string or an array of strings")
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(vec![value.to_owned()])
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(vec![value])
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: de::SeqAccess<'de>,
        {
            let mut values = Vec::new();
            while let Some(elem) = seq.next_element::<String>()? {
                values.push(elem);
            }
            Ok(values)
        }
    }

    deserializer.deserialize_any(StringOrVecVisitor)
}

/// Canonical bit representation for `Option<f64>` (`-0.0` normalized to `+0.0`).
fn opt_f64_bits(v: Option<f64>) -> Option<u64> {
    v.map(|f| {
        if f == 0.0 {
            0.0_f64.to_bits()
        } else {
            f.to_bits()
        }
    })
}

/// OpenSearch 3.10.1 k-NN vector engine.
///
/// All engines execute natively on Quorix's Rust SIMD backend while preserving each engine's
/// exact OpenSearch 3.10.1 score transformation and Radial Search threshold semantics.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum KnnEngine {
    /// Lucene HNSW engine (`VectorSimilarityFunction`).
    Lucene,
    /// Faiss engine (OpenSearch 3.10.1 default).
    #[default]
    Faiss,
    /// Legacy NMSLIB engine (accepted by Quorix for drop-in application parity).
    Nmslib,
}

impl KnnEngine {
    /// Canonical lowercase OpenSearch engine identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lucene => "lucene",
            Self::Faiss => "faiss",
            Self::Nmslib => "nmslib",
        }
    }

    /// Parses an OpenSearch engine name (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("lucene") {
            Some(Self::Lucene)
        } else if value.eq_ignore_ascii_case("faiss") {
            Some(Self::Faiss)
        } else if value.eq_ignore_ascii_case("nmslib") {
            Some(Self::Nmslib)
        } else {
            None
        }
    }
}

impl fmt::Display for KnnEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenSearch 3.10.1 k-NN vector space type.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum KnnSpaceType {
    /// Squared Euclidean distance (`"l2"`).
    #[serde(rename = "l2")]
    #[default]
    L2,
    /// Cosine similarity (`"cosinesimil"`).
    #[serde(rename = "cosinesimil")]
    CosineSimil,
    /// Maximum inner product (`"innerproduct"`).
    #[serde(rename = "innerproduct")]
    InnerProduct,
    /// Packed binary Hamming distance (`"hamming"`).
    #[serde(rename = "hamming")]
    Hamming,
}

impl KnnSpaceType {
    /// Canonical lowercase OpenSearch space type identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::CosineSimil => "cosinesimil",
            Self::InnerProduct => "innerproduct",
            Self::Hamming => "hamming",
        }
    }

    /// Default OpenSearch space type for `data_type` (`hamming` for `binary`, else `l2`).
    #[must_use]
    pub const fn default_for_data_type(data_type: KnnDataType) -> Self {
        match data_type {
            KnnDataType::Binary => Self::Hamming,
            KnnDataType::Float | KnnDataType::Byte => Self::L2,
        }
    }

    /// Parses an OpenSearch space type name (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("l2") {
            Some(Self::L2)
        } else if value.eq_ignore_ascii_case("cosinesimil") {
            Some(Self::CosineSimil)
        } else if value.eq_ignore_ascii_case("innerproduct") {
            Some(Self::InnerProduct)
        } else if value.eq_ignore_ascii_case("hamming") {
            Some(Self::Hamming)
        } else {
            None
        }
    }
}

impl fmt::Display for KnnSpaceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenSearch 3.10.1 k-NN vector element data type.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum KnnDataType {
    /// 32-bit IEEE 754 float vectors (`"float"`, default).
    #[default]
    Float,
    /// Signed 8-bit integer vectors (`"byte"`, `-128..=127`).
    Byte,
    /// Packed binary bit vectors stored as signed bytes (`"binary"`, dimension multiple of 8).
    Binary,
}

impl KnnDataType {
    /// Canonical lowercase OpenSearch vector data type identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Byte => "byte",
            Self::Binary => "binary",
        }
    }

    /// Parses an OpenSearch vector data type name (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("float") {
            Some(Self::Float)
        } else if value.eq_ignore_ascii_case("byte") {
            Some(Self::Byte)
        } else if value.eq_ignore_ascii_case("binary") {
            Some(Self::Binary)
        } else {
            None
        }
    }
}

impl fmt::Display for KnnDataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Storage/execution mode for `knn_vector` fields.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum KnnVectorMode {
    /// Hot `in_memory` HNSW + quantized codes (`mmap` RAM).
    #[default]
    InMemory,
    /// Disk-backed DiskANN/Vamana `.qvec` (`O_DIRECT` + `io_uring`) + RAM RaBitQ codes.
    OnDisk,
}

impl KnnVectorMode {
    /// Canonical lowercase OpenSearch mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InMemory => "in_memory",
            Self::OnDisk => "on_disk",
        }
    }

    /// Parses an OpenSearch vector mode name (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("in_memory") {
            Some(Self::InMemory)
        } else if value.eq_ignore_ascii_case("on_disk") {
            Some(Self::OnDisk)
        } else {
            None
        }
    }
}

impl fmt::Display for KnnVectorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenSearch 3.10.1 compression level for `knn_vector` quantization.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum KnnCompressionLevel {
    /// `1x` — full FP32 vectors (default for `in_memory`).
    #[serde(rename = "1x")]
    #[default]
    X1,
    /// `2x` — IEEE 754 binary16 (FP16) compression.
    #[serde(rename = "2x")]
    X2,
    /// `4x` — 8-bit scalar quantization (SQ8).
    #[serde(rename = "4x")]
    X4,
    /// `8x` — 4-bit RaBitQ/OSQ quantization.
    #[serde(rename = "8x")]
    X8,
    /// `16x` — 2-bit RaBitQ/OSQ quantization.
    #[serde(rename = "16x")]
    X16,
    /// `32x` — 1-bit RaBitQ binary quantization (default for `on_disk`).
    #[serde(rename = "32x")]
    X32,
}

impl KnnCompressionLevel {
    /// Canonical OpenSearch compression level string (`"1x"`, `"2x"`, `"4x"`, `"8x"`, `"16x"`, `"32x"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X1 => "1x",
            Self::X2 => "2x",
            Self::X4 => "4x",
            Self::X8 => "8x",
            Self::X16 => "16x",
            Self::X32 => "32x",
        }
    }

    /// Parses an OpenSearch compression level string (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("1x") {
            Some(Self::X1)
        } else if value.eq_ignore_ascii_case("2x") {
            Some(Self::X2)
        } else if value.eq_ignore_ascii_case("4x") {
            Some(Self::X4)
        } else if value.eq_ignore_ascii_case("8x") {
            Some(Self::X8)
        } else if value.eq_ignore_ascii_case("16x") {
            Some(Self::X16)
        } else if value.eq_ignore_ascii_case("32x") {
            Some(Self::X32)
        } else {
            None
        }
    }

    /// Nominal compression factor (`1`, `2`, `4`, `8`, `16`, or `32`).
    #[must_use]
    pub const fn factor(self) -> u8 {
        match self {
            Self::X1 => 1,
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
            Self::X16 => 16,
            Self::X32 => 32,
        }
    }

    /// Canonical quantization scheme name corresponding to this compression level.
    ///
    /// - `32x` -> `"rabitq_1bit"` (1-bit RaBitQ)
    /// - `16x` -> `"rabitq_2bit"` (2-bit RaBitQ)
    /// - `8x`  -> `"rabitq_4bit"` (4-bit RaBitQ)
    /// - `4x`  -> `"sq8"` (8-bit scalar quantization)
    /// - `2x`  -> `"fp16"` (IEEE 754 binary16)
    /// - `1x`  -> `"fp32"` (full 32-bit float)
    #[must_use]
    pub const fn quantization_mode_name(self) -> &'static str {
        match self {
            Self::X32 => "rabitq_1bit",
            Self::X16 => "rabitq_2bit",
            Self::X8 => "rabitq_4bit",
            Self::X4 => "sq8",
            Self::X2 => "fp16",
            Self::X1 => "fp32",
        }
    }

    /// Bits per vector dimension for this compression level.
    #[must_use]
    pub const fn bits_per_dim(self) -> usize {
        match self {
            Self::X32 => 1,
            Self::X16 => 2,
            Self::X8 => 4,
            Self::X4 => 8,
            Self::X2 => 16,
            Self::X1 => 32,
        }
    }
}

impl fmt::Display for KnnCompressionLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Approximate/exact k-NN algorithm name inside `method.name`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum KnnMethodName {
    /// Hierarchical Navigable Small World graph (`"hnsw"`).
    #[default]
    Hnsw,
    /// Inverted File index (`"ivf"`).
    Ivf,
    /// Flat exact scan (`"flat"`).
    Flat,
}

impl KnnMethodName {
    /// Canonical lowercase OpenSearch method name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hnsw => "hnsw",
            Self::Ivf => "ivf",
            Self::Flat => "flat",
        }
    }

    /// Parses an OpenSearch k-NN method name (ASCII case-insensitive).
    #[must_use]
    pub fn from_str_name(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("hnsw") {
            Some(Self::Hnsw)
        } else if value.eq_ignore_ascii_case("ivf") {
            Some(Self::Ivf)
        } else if value.eq_ignore_ascii_case("flat") {
            Some(Self::Flat)
        } else {
            None
        }
    }
}

impl fmt::Display for KnnMethodName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional algorithm tuning parameters inside `method.parameters`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct KnnMethodParameters {
    /// Maximum bidirectional neighbors per node (`m`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m: Option<u32>,
    /// Candidate list size during graph construction (`ef_construction`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ef_construction: Option<u32>,
    /// Candidate list size during graph search (`ef_search`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ef_search: Option<u32>,
    /// Number of IVF Voronoi clusters (`nlist`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nlist: Option<u32>,
}

impl KnnMethodParameters {
    /// Returns `true` when no parameter was explicitly set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.m.is_none()
            && self.ef_construction.is_none()
            && self.ef_search.is_none()
            && self.nlist.is_none()
    }
}

/// OpenSearch `method` definition on a `knn_vector` field mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KnnMethodSpec {
    /// Algorithm name (`hnsw`, `ivf`, `flat`).
    pub name: KnnMethodName,
    /// Target engine semantics (`lucene`, `faiss`, `nmslib`).
    #[serde(default)]
    pub engine: KnnEngine,
    /// Optional space type specified inside `method.space_type`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_type: Option<KnnSpaceType>,
    /// Optional algorithm parameters (`m`, `ef_construction`, `ef_search`, `nlist`).
    #[serde(default, skip_serializing_if = "KnnMethodParameters::is_empty")]
    pub parameters: KnnMethodParameters,
}

/// Canonical OpenSearch 3.10.1 `knn_vector` field configuration persisted on [`FieldMapping`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KnnVectorConfig {
    /// Vector dimension (`1..=16_000`; multiple of 8 when `data_type == Binary`).
    pub dimension: u32,
    /// Vector element data type (`float`, `byte`, or `binary`).
    #[serde(default)]
    pub data_type: KnnDataType,
    /// Resolved distance/similarity space type (`l2`, `cosinesimil`, `innerproduct`, `hamming`).
    #[serde(default)]
    pub space_type: KnnSpaceType,
    /// Storage/execution mode (`in_memory` or `on_disk`).
    #[serde(default)]
    pub mode: KnnVectorMode,
    /// Optional compression level (`1x`, `2x`, `4x`, `8x`, `16x`, `32x`).
    ///
    /// Defaults to `None` when omitted for backward compatibility; use
    /// [`Self::effective_compression_level`] to resolve the active level (`32x` for `on_disk`,
    /// `1x` for `in_memory`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression_level: Option<KnnCompressionLevel>,
    /// Optional `method` specification (`engine`, `name`, `space_type`, `parameters`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<KnnMethodSpec>,
}

impl KnnVectorConfig {
    /// Returns the effective scoring engine (`method.engine`, defaulting to [`KnnEngine::Faiss`]).
    #[must_use]
    pub const fn effective_engine(&self) -> KnnEngine {
        match &self.method {
            Some(method) => method.engine,
            None => KnnEngine::Faiss,
        }
    }

    /// Returns the effective compression level (`32x` for `on_disk`, `1x` for `in_memory` when omitted).
    #[must_use]
    pub const fn effective_compression_level(&self) -> KnnCompressionLevel {
        match self.compression_level {
            Some(level) => level,
            None => match self.mode {
                KnnVectorMode::OnDisk => KnnCompressionLevel::X32,
                KnnVectorMode::InMemory => KnnCompressionLevel::X1,
            },
        }
    }
}

/// Relations of a `join` field: `(parent, children)` in the order of the mapping, the children of
/// a parent in the order OpenSearch lists them.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct JoinConfig {
    /// `eager_global_ordinals` of the field (default `true`).
    pub eager_global_ordinals: bool,
    /// `parent -> children`.
    pub relations: Vec<(String, Vec<String>)>,
}

impl Default for JoinConfig {
    fn default() -> Self {
        Self {
            eager_global_ordinals: true,
            relations: Vec::new(),
        }
    }
}

impl JoinConfig {
    /// Children of `parent`, if it is a parent relation.
    #[must_use]
    pub fn children_of(&self, parent: &str) -> Option<&[String]> {
        self.relations
            .iter()
            .find(|(p, _)| p == parent)
            .map(|(_, c)| c.as_slice())
    }

    /// Parent relation of `child`, if it is a child relation.
    #[must_use]
    pub fn parent_of(&self, child: &str) -> Option<&str> {
        self.relations
            .iter()
            .find(|(_, c)| c.iter().any(|n| n == child))
            .map(|(p, _)| p.as_str())
    }
}

/// Mapping definition for a single field and its canonical alphabetically ordered sub-fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldMapping {
    /// Field name (leaf segment name within its parent scope).
    pub name: String,
    /// OpenSearch field data type.
    pub field_type: FieldType,
    /// Whether the field is indexed for search.
    pub indexed: bool,
    /// Whether columnar doc values are stored.
    pub doc_values: bool,
    /// Whether the field value is individually stored.
    pub stored: bool,
    /// Whether multiple values have been observed for this field.
    pub multi_valued: bool,
    /// Optional UTF-16 code-unit cutoff for `keyword` fields (`ignore_above`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore_above: Option<u32>,
    /// Optional analyzer name for `text` fields (immutable once committed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyzer: Option<String>,
    /// Optional dynamic mapping override for `object` fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic: Option<DynamicMappingMode>,
    /// Optional object indexing toggle (`enabled: false` preserves `_source` only; immutable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Optional coercion toggle for numeric/boolean fields (defaults to `true` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coerce: Option<bool>,
    /// Optional malformed scalar tolerance toggle (defaults to `false` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore_malformed: Option<bool>,
    /// Optional positive finite scaling factor for `scaled_float` fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaling_factor: Option<f64>,
    /// Optional constant string value for `constant_keyword` fields (JSON `"value"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant_value: Option<String>,
    /// Optional concrete target field path for `alias` fields (JSON `"path"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias_path: Option<String>,
    /// Optional explicit OpenSearch `"store"` parameter (`None` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Optional user-defined metadata map (`"meta"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, String>>,
    /// Optional replacement value for explicit JSON `null` (`"null_value"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_value: Option<String>,
    /// Target field paths to copy this field's value into (`"copy_to"`).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_string_or_vec"
    )]
    pub copy_to: Vec<String>,
    /// Optional `knn_vector` mapping configuration (engine, space type, data type, mode, method).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knn: Option<KnnVectorConfig>,
    /// Relations of a `join` field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub join: Option<JoinConfig>,
    /// `include_in_parent` of a `nested` field (`None` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_in_parent: Option<bool>,
    /// `include_in_root` of a `nested` field (`None` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_in_root: Option<bool>,
    /// `disable_objects` of an `object` or `nested` field: paths below it are flat leaf names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disable_objects: Option<bool>,
    /// Multi-fields or nested child fields in canonical alphabetical order.
    #[serde(default)]
    pub sub_fields: BTreeMap<String, FieldMapping>,
}

impl FieldMapping {
    /// Constructs a [`FieldMapping`] with OpenSearch-aligned defaults for `field_type`.
    #[must_use]
    pub fn new(name: impl Into<String>, field_type: FieldType) -> Self {
        Self {
            name: name.into(),
            field_type,
            indexed: !matches!(
                field_type,
                FieldType::Binary | FieldType::Alias | FieldType::Derived
            ),
            doc_values: !matches!(
                field_type,
                FieldType::Text
                    | FieldType::MatchOnlyText
                    | FieldType::SearchAsYouType
                    | FieldType::Object
                    | FieldType::Nested
                    | FieldType::Binary
                    | FieldType::KnnVector
                    | FieldType::Percolator
                    | FieldType::Alias
                    | FieldType::Derived
                    | FieldType::ConstantKeyword
                    | FieldType::GeoShape
                    | FieldType::XyShape
                    | FieldType::RankFeature
                    | FieldType::RankFeatures
                    | FieldType::Semantic
            ),
            stored: false,
            multi_valued: false,
            ignore_above: None,
            analyzer: None,
            dynamic: None,
            enabled: None,
            coerce: None,
            ignore_malformed: None,
            scaling_factor: None,
            constant_value: None,
            alias_path: None,
            store: None,
            meta: None,
            null_value: None,
            copy_to: Vec::new(),
            knn: None,
            join: None,
            include_in_parent: None,
            include_in_root: None,
            disable_objects: None,
            sub_fields: BTreeMap::new(),
        }
    }

    /// Sets whether the field is indexed.
    #[must_use]
    pub const fn with_indexed(mut self, indexed: bool) -> Self {
        self.indexed = indexed;
        self
    }

    /// Sets whether columnar doc values are enabled.
    #[must_use]
    pub const fn with_doc_values(mut self, doc_values: bool) -> Self {
        self.doc_values = doc_values;
        self
    }

    /// Sets whether the field value is individually stored.
    #[must_use]
    pub const fn with_stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self.store = Some(stored);
        self
    }

    /// Sets the explicit `"store"` option and mirrors it onto `stored`.
    #[must_use]
    pub const fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self.stored = store;
        self
    }

    /// Sets whether the field is multi-valued.
    #[must_use]
    pub const fn with_multi_valued(mut self, multi_valued: bool) -> Self {
        self.multi_valued = multi_valued;
        self
    }

    /// Sets `ignore_above` for keyword fields.
    #[must_use]
    pub const fn with_ignore_above(mut self, ignore_above: u32) -> Self {
        self.ignore_above = Some(ignore_above);
        self
    }

    /// Sets the analyzer name for text fields.
    #[must_use]
    pub fn with_analyzer(mut self, analyzer: impl Into<String>) -> Self {
        self.analyzer = Some(analyzer.into());
        self
    }

    /// Sets the per-object dynamic mapping override.
    #[must_use]
    pub const fn with_dynamic(mut self, dynamic: DynamicMappingMode) -> Self {
        self.dynamic = Some(dynamic);
        self
    }

    /// Sets whether an object field is enabled for indexing.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = Some(enabled);
        self
    }

    /// Sets value coercion behavior for numeric/boolean fields.
    #[must_use]
    pub const fn with_coerce(mut self, coerce: bool) -> Self {
        self.coerce = Some(coerce);
        self
    }

    /// Sets whether malformed scalar values are ignored instead of rejected.
    #[must_use]
    pub const fn with_ignore_malformed(mut self, ignore_malformed: bool) -> Self {
        self.ignore_malformed = Some(ignore_malformed);
        self
    }

    /// Sets `scaling_factor` for `scaled_float` fields.
    #[must_use]
    pub const fn with_scaling_factor(mut self, scaling_factor: f64) -> Self {
        self.scaling_factor = Some(scaling_factor);
        self
    }

    /// Sets `constant_value` (JSON `"value"`) for `constant_keyword` fields.
    #[must_use]
    pub fn with_constant_value(mut self, value: impl Into<String>) -> Self {
        self.constant_value = Some(value.into());
        self
    }

    /// Sets `alias_path` (JSON `"path"`) for `alias` fields.
    #[must_use]
    pub fn with_alias_path(mut self, path: impl Into<String>) -> Self {
        self.alias_path = Some(path.into());
        self
    }

    /// Sets field metadata (`"meta"`).
    #[must_use]
    pub fn with_meta(mut self, meta: BTreeMap<String, String>) -> Self {
        self.meta = Some(meta);
        self
    }

    /// Sets `"null_value"` substitution string.
    #[must_use]
    pub fn with_null_value(mut self, null_value: impl Into<String>) -> Self {
        self.null_value = Some(null_value.into());
        self
    }

    /// Sets `"copy_to"` target field paths.
    #[must_use]
    pub fn with_copy_to(mut self, copy_to: Vec<String>) -> Self {
        self.copy_to = copy_to;
        self
    }

    /// Sets `knn_vector` configuration metadata.
    #[must_use]
    pub const fn with_knn(mut self, knn: KnnVectorConfig) -> Self {
        self.knn = Some(knn);
        self
    }

    /// Inserts or replaces a sub-field keyed by its canonical `name`.
    #[must_use]
    pub fn with_sub_field(mut self, sub_field: FieldMapping) -> Self {
        self.sub_fields.insert(sub_field.name.clone(), sub_field);
        self
    }

    /// Returns the total field count including this field and all nested sub-fields.
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.sub_fields
            .values()
            .fold(1usize, |acc, sub| acc.saturating_add(sub.field_count()))
    }
}

impl PartialEq for FieldMapping {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.field_type == other.field_type
            && self.indexed == other.indexed
            && self.doc_values == other.doc_values
            && self.stored == other.stored
            && self.multi_valued == other.multi_valued
            && self.ignore_above == other.ignore_above
            && self.analyzer == other.analyzer
            && self.dynamic == other.dynamic
            && self.enabled == other.enabled
            && self.coerce == other.coerce
            && self.ignore_malformed == other.ignore_malformed
            && opt_f64_bits(self.scaling_factor) == opt_f64_bits(other.scaling_factor)
            && self.constant_value == other.constant_value
            && self.alias_path == other.alias_path
            && self.store == other.store
            && self.meta == other.meta
            && self.null_value == other.null_value
            && self.copy_to == other.copy_to
            && self.knn == other.knn
            && self.join == other.join
            && self.sub_fields == other.sub_fields
    }
}

impl Eq for FieldMapping {}

impl PartialOrd for FieldMapping {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FieldMapping {
    fn cmp(&self, other: &Self) -> Ordering {
        self.name
            .cmp(&other.name)
            .then_with(|| self.field_type.cmp(&other.field_type))
            .then_with(|| self.indexed.cmp(&other.indexed))
            .then_with(|| self.doc_values.cmp(&other.doc_values))
            .then_with(|| self.stored.cmp(&other.stored))
            .then_with(|| self.multi_valued.cmp(&other.multi_valued))
            .then_with(|| self.ignore_above.cmp(&other.ignore_above))
            .then_with(|| self.analyzer.cmp(&other.analyzer))
            .then_with(|| self.dynamic.cmp(&other.dynamic))
            .then_with(|| self.enabled.cmp(&other.enabled))
            .then_with(|| self.coerce.cmp(&other.coerce))
            .then_with(|| self.ignore_malformed.cmp(&other.ignore_malformed))
            .then_with(|| {
                opt_f64_bits(self.scaling_factor).cmp(&opt_f64_bits(other.scaling_factor))
            })
            .then_with(|| self.constant_value.cmp(&other.constant_value))
            .then_with(|| self.alias_path.cmp(&other.alias_path))
            .then_with(|| self.store.cmp(&other.store))
            .then_with(|| self.meta.cmp(&other.meta))
            .then_with(|| self.null_value.cmp(&other.null_value))
            .then_with(|| self.copy_to.cmp(&other.copy_to))
            .then_with(|| self.knn.cmp(&other.knn))
            .then_with(|| self.join.cmp(&other.join))
            .then_with(|| self.sub_fields.cmp(&other.sub_fields))
    }
}

/// Ordered OpenSearch 3.10.1 dynamic template rule.
///
/// Evaluated in declaration order on newly discovered fields during dynamic mapping; the first
/// matching template wins.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DynamicTemplate {
    /// Template name (e.g., `"strings_as_keywords"`).
    pub name: String,
    /// Dynamic JSON type filter (`"string"`, `"long"`, `"double"`, `"boolean"`, `"date"`,
    /// `"object"`, or `"*"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_mapping_type: Option<String>,
    /// Pattern mode: `"simple"` wildcard (default) or `"regex"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_pattern: Option<String>,
    /// Pattern matched against the leaf field name (`"match"` in OpenSearch JSON).
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "match")]
    pub match_rule: Option<String>,
    /// Pattern that must NOT match the leaf field name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmatch: Option<String>,
    /// Pattern matched against the full dotted field path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_match: Option<String>,
    /// Pattern that must NOT match the full dotted field path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_unmatch: Option<String>,
    /// Template field mapping applied when this rule matches.
    pub mapping: FieldMapping,
    /// Optional raw `type` template string (e.g. `"{dynamic_type}"`) preserved for rendering and
    /// runtime substitution when `mapping.field_type` cannot represent a placeholder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mapping_type_template: Option<String>,
    /// Canonical JSON of the raw `mapping` object as provided, so readback preserves
    /// `type: object`, boolean `dynamic`, string `copy_to`, and placeholder keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_mapping_json: Option<String>,
}

/// Core per-index settings stored in [`IndexMetadata`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexSettings {
    /// Number of primary shards (immutable after index creation).
    pub number_of_shards: u32,
    /// Number of replica shards per primary.
    pub number_of_replicas: u32,
    /// Total routing slots (`routing_num_shards % routing_factor == 0`).
    pub routing_num_shards: u32,
    /// Multiplier mapping routing slots to primary shard IDs.
    pub routing_factor: u32,
    /// Maximum total mapped fields (including sub-fields).
    pub total_fields_limit: usize,
    /// Maximum mapping object nesting depth (`index.mapping.depth.limit`, default `20`).
    #[serde(default = "default_mapping_depth_limit")]
    pub mapping_depth_limit: usize,
    /// Index-level default for ignoring malformed field values (`index.mapping.ignore_malformed`).
    #[serde(default)]
    pub ignore_malformed: bool,
    /// Index-level default for coercing string/float values (`index.mapping.coerce`, default `true`).
    #[serde(default = "default_true")]
    pub coerce: bool,
    /// Target refresh interval in milliseconds.
    pub refresh_interval_ms: u64,
    /// Additional index settings in canonical sorted key order.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
}

impl IndexSettings {
    /// Builds [`IndexSettings`] with explicit primary and replica counts and canonical defaults.
    #[must_use]
    pub fn new(number_of_shards: u32, number_of_replicas: u32) -> Self {
        Self {
            number_of_shards,
            number_of_replicas,
            routing_num_shards: number_of_shards,
            routing_factor: 1,
            total_fields_limit: DEFAULT_TOTAL_FIELDS_LIMIT,
            mapping_depth_limit: DEFAULT_MAPPING_DEPTH_LIMIT,
            ignore_malformed: DEFAULT_IGNORE_MALFORMED,
            coerce: DEFAULT_COERCE,
            refresh_interval_ms: DEFAULT_REFRESH_INTERVAL_MS,
            extra: BTreeMap::new(),
        }
    }

    /// Validates shard count and Murmur3 routing invariants.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.number_of_shards == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "number_of_shards must be greater than zero".to_owned(),
            });
        }
        if self.mapping_depth_limit == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "index.mapping.depth.limit must be greater than zero".to_owned(),
            });
        }
        if self.routing_num_shards == 0 || self.routing_num_shards > i32::MAX as u32 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "routing_num_shards ({}) must be within 1..={}",
                    self.routing_num_shards,
                    i32::MAX
                ),
            });
        }
        if self.routing_factor == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "routing_factor must be greater than zero".to_owned(),
            });
        }
        if !self.routing_num_shards.is_multiple_of(self.routing_factor) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "routing_num_shards ({}) must be a multiple of routing_factor ({})",
                    self.routing_num_shards, self.routing_factor
                ),
            });
        }
        let derived_shards = self.routing_num_shards / self.routing_factor;
        if derived_shards != self.number_of_shards {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "routing_num_shards / routing_factor ({derived_shards}) must equal number_of_shards ({})",
                    self.number_of_shards
                ),
            });
        }
        Ok(())
    }
}

impl Default for IndexSettings {
    fn default() -> Self {
        Self::new(DEFAULT_NUMBER_OF_SHARDS, DEFAULT_NUMBER_OF_REPLICAS)
    }
}

/// Dynamic partial update to an index's [`IndexSettings`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IndexSettingsUpdate {
    /// Updated replica count per primary shard, if changed.
    pub number_of_replicas: Option<u32>,
    /// Updated `index.mapping.total_fields.limit`, if changed.
    pub total_fields_limit: Option<usize>,
    /// Updated `index.mapping.depth.limit`, if changed.
    #[serde(default)]
    pub mapping_depth_limit: Option<usize>,
    /// Updated `index.mapping.ignore_malformed`, if changed.
    #[serde(default)]
    pub ignore_malformed: Option<bool>,
    /// Updated `index.mapping.coerce`, if changed.
    #[serde(default)]
    pub coerce: Option<bool>,
    /// Updated refresh interval in milliseconds, if changed.
    pub refresh_interval_ms: Option<u64>,
    /// Extra setting mutations (`Some(value)` sets, `None` removes).
    #[serde(default)]
    pub extra: BTreeMap<String, Option<String>>,
}

impl IndexSettingsUpdate {
    /// Sets `number_of_replicas`.
    #[must_use]
    pub const fn with_number_of_replicas(mut self, number_of_replicas: u32) -> Self {
        self.number_of_replicas = Some(number_of_replicas);
        self
    }

    /// Sets `total_fields_limit`.
    #[must_use]
    pub const fn with_total_fields_limit(mut self, total_fields_limit: usize) -> Self {
        self.total_fields_limit = Some(total_fields_limit);
        self
    }

    /// Sets `refresh_interval_ms`.
    #[must_use]
    pub const fn with_refresh_interval_ms(mut self, refresh_interval_ms: u64) -> Self {
        self.refresh_interval_ms = Some(refresh_interval_ms);
        self
    }

    /// Inserts or updates an extra setting key.
    #[must_use]
    pub fn set_extra(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra.insert(key.into(), Some(value.into()));
        self
    }

    /// Marks an extra setting key for removal.
    #[must_use]
    pub fn remove_extra(mut self, key: impl Into<String>) -> Self {
        self.extra.insert(key.into(), None);
        self
    }
}

/// Versioned canonical index mapping stored in [`IndexMetadata`].
///
/// Fields are kept in a [`BTreeMap`] for deterministic alphabetical ordering and zero `HashMap`
/// iteration nondeterminism.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMapping {
    /// Monotonically increasing per-index mapping version (starts at `1`).
    pub version: u64,
    /// Dynamic mapping mode applied at the index root (`true`, `false`, or `"strict"`).
    #[serde(default)]
    pub dynamic: DynamicMappingMode,
    /// Whether dynamic ISO-8601 / default-format date detection is enabled (`true` by default).
    #[serde(default = "default_true")]
    pub date_detection: bool,
    /// Optional custom dynamic date formats overriding the OpenSearch default list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_date_formats: Option<Vec<String>>,
    /// Whether dynamic numeric string detection is enabled (`false` by default).
    #[serde(default)]
    pub numeric_detection: bool,
    /// Ordered dynamic templates evaluated on newly discovered fields (first match wins).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dynamic_templates: Vec<DynamicTemplate>,
    /// Whether `dynamic_templates` was explicitly set (so `[]` is rendered back).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dynamic_templates_explicit: bool,
    /// Whether `dynamic` was explicitly set (so `"true"` is rendered back).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dynamic_explicit: bool,
    /// Whether `_source` is kept (`_source.enabled`); `false` hides it from reads.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub source_enabled: bool,
    /// Field patterns kept in stored `_source` (`_source.includes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_includes: Vec<String>,
    /// Field patterns removed from stored `_source` (`_source.excludes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_excludes: Vec<String>,
    /// Whether `_field_names` is enabled (`_field_names.enabled`).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub field_names_enabled: bool,
    /// Optional canonical JSON of root `_meta`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_json: Option<String>,
    /// Whether every write and read must name a routing (`_routing.required`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub routing_required: bool,
    /// `disable_objects` at the root: every path is a flat leaf name.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_objects: bool,
    /// Top-level field mappings in canonical alphabetical order.
    #[serde(default)]
    pub fields: BTreeMap<String, FieldMapping>,
}

impl IndexMapping {
    /// Creates an empty mapping at version `1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            version: 1,
            dynamic: DynamicMappingMode::True,
            date_detection: true,
            dynamic_date_formats: None,
            numeric_detection: false,
            dynamic_templates: Vec::new(),
            dynamic_templates_explicit: false,
            dynamic_explicit: false,
            source_enabled: true,
            source_includes: Vec::new(),
            source_excludes: Vec::new(),
            field_names_enabled: true,
            meta_json: None,
            routing_required: false,
            disable_objects: false,
            fields: BTreeMap::new(),
        }
    }

    /// Sets the root dynamic mapping mode.
    #[must_use]
    pub const fn with_dynamic(mut self, dynamic: DynamicMappingMode) -> Self {
        self.dynamic = dynamic;
        self
    }

    /// Sets whether dynamic date detection is enabled.
    #[must_use]
    pub const fn with_date_detection(mut self, date_detection: bool) -> Self {
        self.date_detection = date_detection;
        self
    }

    /// Sets custom `dynamic_date_formats`.
    #[must_use]
    pub fn with_dynamic_date_formats(mut self, formats: Vec<String>) -> Self {
        self.dynamic_date_formats = Some(formats);
        self
    }

    /// Sets whether dynamic numeric detection is enabled.
    #[must_use]
    pub const fn with_numeric_detection(mut self, numeric_detection: bool) -> Self {
        self.numeric_detection = numeric_detection;
        self
    }

    /// Sets ordered `dynamic_templates`.
    #[must_use]
    pub fn with_dynamic_templates(mut self, templates: Vec<DynamicTemplate>) -> Self {
        self.dynamic_templates = templates;
        self
    }

    /// Replaces the field map while preserving `version` and dynamic settings.
    #[must_use]
    pub fn with_fields(mut self, fields: BTreeMap<String, FieldMapping>) -> Self {
        self.fields = fields;
        self
    }

    /// Returns the total number of mapped fields including all nested sub-fields.
    #[must_use]
    pub fn total_field_count(&self) -> usize {
        self.fields
            .values()
            .fold(0usize, |acc, field| acc.saturating_add(field.field_count()))
    }

    /// Looks up a field by exact top-level name.
    #[must_use]
    pub fn get_field(&self, name: &str) -> Option<&FieldMapping> {
        self.fields.get(name)
    }

    /// Looks up a field or sub-field by canonical dotted path (e.g., `"user.name.keyword"`).
    #[must_use]
    pub fn get_field_path(&self, dotted_path: &str) -> Option<&FieldMapping> {
        if dotted_path.is_empty() {
            return None;
        }
        if self.disable_objects {
            if let Some(flat) = self.fields.get(dotted_path) {
                return Some(flat);
            }
            if let Some((flat_name, sub_name)) = dotted_path.rsplit_once('.')
                && let Some(flat) = self.fields.get(flat_name)
            {
                return flat.sub_fields.get(sub_name);
            }
            return None;
        }
        if dotted_path.ends_with('.')
            && let Some(exact) = self.fields.get(dotted_path)
        {
            return Some(exact);
        }
        let mut segments = dotted_path.split('.');
        let first = segments.next()?;
        if first.is_empty() {
            return None;
        }
        let mut current = self.fields.get(first)?;
        let mut rest = dotted_path.get(first.len() + 1..).unwrap_or("");
        for seg in segments {
            if seg.is_empty() {
                return None;
            }
            if rest.ends_with('.')
                && let Some(exact) = current.sub_fields.get(rest)
            {
                return Some(exact);
            }
            if current.disable_objects == Some(true) {
                if let Some(flat) = current.sub_fields.get(rest) {
                    return Some(flat);
                }
                if let Some((flat_name, sub_name)) = rest.rsplit_once('.')
                    && let Some(flat) = current.sub_fields.get(flat_name)
                {
                    return flat.sub_fields.get(sub_name);
                }
                return None;
            }
            current = current.sub_fields.get(seg)?;
            rest = rest.split_once('.').map_or("", |(_, tail)| tail);
        }
        Some(current)
    }
}

impl Default for IndexMapping {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable per-index metadata snapshot shared via `Arc<IndexMetadata>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMetadata {
    /// Globally unique index UUID.
    pub uuid: IndexUuid,
    /// Canonical lowercase index name.
    pub name: String,
    /// Index settings.
    pub settings: IndexSettings,
    /// Canonical versioned field mapping.
    pub mapping: IndexMapping,
    /// Contiguous flat shard routing slice in canonical order.
    #[serde(with = "serde_arc_slice")]
    pub shards: Arc<[ShardRouting]>,
    /// Where the copies of this index (unit 0) live; `shards` is derived from it.
    #[serde(default)]
    pub allocation: IndexAllocation,
    /// Where the copies of units `1..n` live when the index is split; empty for a whole index.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_allocations: Vec<IndexAllocation>,
}

impl IndexMetadata {
    /// Returns `true` when each logical shard has its own allocation unit.
    #[must_use]
    pub fn is_split(&self) -> bool {
        !self.shard_allocations.is_empty()
    }

    /// Number of allocation units (`1` for a whole index, `1 + shard_allocations.len()` when split).
    #[must_use]
    pub fn unit_count(&self) -> u32 {
        u32::try_from(self.shard_allocations.len())
            .unwrap_or(u32::MAX)
            .saturating_add(1)
    }

    /// Returns the allocation of `unit` (`0` is [`Self::allocation`]).
    #[must_use]
    pub fn unit_allocation(&self, unit: u32) -> Option<&IndexAllocation> {
        if unit == 0 {
            Some(&self.allocation)
        } else {
            let idx = usize::try_from(unit - 1).ok()?;
            self.shard_allocations.get(idx)
        }
    }

    /// Returns a mutable reference to the allocation of `unit` (`0` is [`Self::allocation`]).
    pub fn unit_allocation_mut(&mut self, unit: u32) -> Option<&mut IndexAllocation> {
        if unit == 0 {
            Some(&mut self.allocation)
        } else {
            let idx = usize::try_from(unit - 1).ok()?;
            self.shard_allocations.get_mut(idx)
        }
    }

    /// Iterates `(unit, allocation)` in ascending unit order.
    pub fn unit_allocations(&self) -> impl Iterator<Item = (u32, &IndexAllocation)> {
        std::iter::once((0, &self.allocation)).chain(self.shard_allocations.iter().enumerate().map(
            |(i, alloc)| {
                (
                    u32::try_from(i).unwrap_or(u32::MAX).saturating_add(1),
                    alloc,
                )
            },
        ))
    }

    /// Copies all unit allocations into a `Vec` in ascending unit order.
    pub(crate) fn clone_unit_allocations(&self) -> Vec<IndexAllocation> {
        let mut all = Vec::with_capacity(1 + self.shard_allocations.len());
        all.push(self.allocation.clone());
        all.extend(self.shard_allocations.iter().cloned());
        all
    }

    /// Logical shards represented by one unit: `number_of_shards` for a whole index, `1` when split.
    #[must_use]
    pub fn unit_shards(&self, _unit: u32) -> u32 {
        if self.shard_allocations.is_empty() {
            self.settings.number_of_shards
        } else {
            1
        }
    }

    /// `index.routing_partition_size` parsed identically to `index_settings::limit`.
    #[must_use]
    pub fn routing_partition_size(&self) -> u32 {
        self.settings
            .extra
            .get("index.routing_partition_size")
            .or_else(|| self.settings.extra.get("routing_partition_size"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(1)
            .max(1)
    }

    /// How routing values map to logical shards for this index.
    #[must_use]
    pub fn shard_math(&self) -> crate::routing::ShardMath {
        let slots = self.settings.routing_num_shards.max(1);
        crate::routing::ShardMath {
            routing_num_shards: slots,
            routing_factor: self.settings.routing_factor.clamp(1, slots),
            partition_size: self.routing_partition_size(),
        }
    }

    /// Physical allocation unit for the document `(id, routing)`: `0` for a whole index,
    /// `ShardMath::doc_shard(id, routing)` for a split one.
    #[must_use]
    pub fn unit_of(&self, id: &str, routing: Option<&str>) -> u32 {
        if !self.is_split() {
            0
        } else {
            self.shard_math().doc_shard(id, routing)
        }
    }
}

/// Immutable cluster-wide metadata snapshot swapped atomically via `ArcSwap<ClusterState>`.
///
/// Uses coarse Copy-on-Write `Arc<CoarseMap<...>>` (`hashbrown::HashMap`) with zero `imbl` /
/// `MPL-2.0` dependencies.
#[derive(Clone, PartialEq, Eq)]
pub struct ClusterState {
    /// Cluster UUID.
    pub cluster_uuid: IndexUuid,
    /// Human-readable cluster name.
    pub cluster_name: String,
    /// Monotonically increasing cluster metadata version.
    pub state_version: u64,
    /// Rolling-upgrade cluster protocol version.
    pub cluster_version: u32,
    /// Monotonically increasing security epoch for FGAC / auth synchronization.
    pub security_epoch: u64,
    /// Coarse CoW map of index UUID to immutable [`IndexMetadata`].
    pub indices: Arc<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
    /// Coarse CoW secondary index mapping index name to [`IndexUuid`].
    pub indices_by_name: Arc<CoarseMap<String, IndexUuid>>,
    /// Coarse CoW map of component template name to [`ComponentTemplate`].
    pub component_templates: Arc<CoarseMap<String, Arc<ComponentTemplate>>>,
    /// Coarse CoW map of composable index template name to [`IndexTemplate`].
    pub index_templates: Arc<CoarseMap<String, Arc<IndexTemplate>>>,
    /// Coarse CoW map of legacy template name to [`LegacyIndexTemplate`].
    pub legacy_templates: Arc<CoarseMap<String, Arc<LegacyIndexTemplate>>>,
    /// Coarse CoW map of alias name to sorted map of `index_name -> AliasDefinition`.
    pub aliases: Arc<CoarseMap<String, Arc<BTreeMap<String, AliasDefinition>>>>,
    /// Coarse CoW map of data stream name to immutable [`DataStreamMetadata`].
    pub data_streams: Arc<CoarseMap<String, Arc<DataStreamMetadata>>>,
    /// Coarse CoW map of ingest pipeline ID to immutable [`IngestPipelineMetadata`].
    pub ingest_pipelines: Arc<CoarseMap<String, Arc<IngestPipelineMetadata>>>,
    /// Coarse CoW map of opaque durable configuration documents (stored scripts, search pipelines,
    /// persistent cluster settings, plugin and security state) keyed by `"{kind}/{id}"`; values
    /// are JSON text owned by the subsystem that wrote them.
    pub custom: Arc<CoarseMap<String, Arc<String>>>,
    /// Known nodes by id (sorted, so every replica iterates alike).
    pub nodes: Arc<BTreeMap<NodeId, Arc<ClusterNode>>>,
    /// Data nodes in the order in which they got data; wanted copies are a prefix of it.
    pub data_order: Arc<Vec<NodeId>>,
    /// How copies are placed: `0` as in 1.0.0, set by `SetPlacementVersion` when every node
    /// knows a newer way. It only grows.
    pub placement_version: u32,
}

impl std::fmt::Debug for ClusterState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct CustomSummary<'a>(&'a CoarseMap<String, Arc<String>>);
        impl std::fmt::Debug for CustomSummary<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let mut entries: Vec<(&str, usize)> =
                    self.0.iter().map(|(k, v)| (k.as_str(), v.len())).collect();
                entries.sort_unstable_by_key(|(k, _)| *k);
                let mut map = f.debug_map();
                for (k, len) in entries {
                    map.entry(&k, &format_args!("[{len} bytes]"));
                }
                map.finish()
            }
        }
        f.debug_struct("ClusterState")
            .field("cluster_uuid", &self.cluster_uuid)
            .field("cluster_name", &self.cluster_name)
            .field("state_version", &self.state_version)
            .field("cluster_version", &self.cluster_version)
            .field("security_epoch", &self.security_epoch)
            .field("indices_count", &self.indices.len())
            .field("component_templates_count", &self.component_templates.len())
            .field("index_templates_count", &self.index_templates.len())
            .field("legacy_templates_count", &self.legacy_templates.len())
            .field("aliases_count", &self.aliases.len())
            .field("data_streams_count", &self.data_streams.len())
            .field("ingest_pipelines_count", &self.ingest_pipelines.len())
            .field("custom", &CustomSummary(&self.custom))
            .field("nodes", &self.nodes)
            .field("data_order", &self.data_order)
            .field("placement_version", &self.placement_version)
            .finish()
    }
}

impl ClusterState {
    /// Constructs an empty initial [`ClusterState`] (`state_version = 0`, `cluster_version = 1`,
    /// `security_epoch = 0`).
    #[must_use]
    pub fn empty(cluster_uuid: IndexUuid, cluster_name: impl Into<String>) -> Self {
        Self {
            cluster_uuid,
            cluster_name: cluster_name.into(),
            state_version: 0,
            cluster_version: 1,
            security_epoch: 0,
            indices: Arc::new(CoarseMap::new()),
            indices_by_name: Arc::new(CoarseMap::new()),
            component_templates: Arc::new(CoarseMap::new()),
            index_templates: Arc::new(CoarseMap::new()),
            legacy_templates: Arc::new(CoarseMap::new()),
            aliases: Arc::new(CoarseMap::new()),
            data_streams: Arc::new(CoarseMap::new()),
            ingest_pipelines: Arc::new(CoarseMap::new()),
            custom: Arc::new(CoarseMap::new()),
            nodes: Arc::new(BTreeMap::new()),
            data_order: Arc::new(Vec::new()),
            placement_version: 0,
        }
    }

    /// Returns the JSON text of one custom durable document.
    #[must_use]
    pub fn custom_value(&self, kind: &str, id: &str) -> Option<&str> {
        self.custom.get(&custom_key(kind, id)).map(|v| v.as_str())
    }

    /// Iterates `(id, json)` pairs of one custom document kind in key order.
    pub fn custom_entries<'a>(&'a self, kind: &str) -> Vec<(&'a str, &'a str)> {
        let prefix = format!("{kind}/");
        let mut out: Vec<(&str, &str)> = self
            .custom
            .iter()
            .filter_map(|(k, v)| k.strip_prefix(prefix.as_str()).map(|id| (id, v.as_str())))
            .collect();
        out.sort_unstable_by_key(|(id, _)| *id);
        out
    }

    /// Looks up an ingest pipeline by exact ID.
    #[must_use]
    pub fn ingest_pipeline(&self, id: &str) -> Option<&Arc<IngestPipelineMetadata>> {
        self.ingest_pipelines.get(id)
    }

    /// Looks up a data stream by exact name.
    #[must_use]
    pub fn data_stream(&self, name: &str) -> Option<&Arc<DataStreamMetadata>> {
        self.data_streams.get(name)
    }

    /// Returns the data stream for which `backing_index` is the active write index.
    #[must_use]
    pub fn data_stream_for_write_index(
        &self,
        backing_index: &str,
    ) -> Option<&Arc<DataStreamMetadata>> {
        self.data_streams
            .values()
            .find(|ds| ds.current_write_index() == Some(backing_index))
    }

    /// Returns the data stream owning `backing_index` (write or historical read-only).
    #[must_use]
    pub fn data_stream_owning_backing_index(
        &self,
        backing_index: &str,
    ) -> Option<&Arc<DataStreamMetadata>> {
        self.data_streams
            .values()
            .find(|ds| ds.backing_indices.iter().any(|b| b == backing_index))
    }

    /// Looks up a component template by exact name.
    #[must_use]
    pub fn component_template(&self, name: &str) -> Option<&Arc<ComponentTemplate>> {
        self.component_templates.get(name)
    }

    /// Looks up a composable index template by exact name.
    #[must_use]
    pub fn index_template(&self, name: &str) -> Option<&Arc<IndexTemplate>> {
        self.index_templates.get(name)
    }

    /// Looks up a legacy index template by exact name.
    #[must_use]
    pub fn legacy_template(&self, name: &str) -> Option<&Arc<LegacyIndexTemplate>> {
        self.legacy_templates.get(name)
    }

    /// Looks up all index bindings for an alias name.
    #[must_use]
    pub fn alias(&self, name: &str) -> Option<&Arc<BTreeMap<String, AliasDefinition>>> {
        self.aliases.get(name)
    }

    /// Returns the unique write index for `alias` if one is designated via `is_write_index: true`.
    #[must_use]
    pub fn write_index_for_alias(&self, alias: &str) -> Option<&str> {
        let bindings = self.aliases.get(alias)?;
        let mut found: Option<&str> = None;
        for (index, def) in bindings.iter() {
            if def.is_write_index == Some(true) {
                if found.is_some() {
                    return None;
                }
                found = Some(index.as_str());
            }
        }
        if found.is_none() && bindings.len() == 1 {
            return bindings.keys().next().map(String::as_str);
        }
        found
    }

    /// Returns all aliases targeting `index_name` as `(alias_name, definition)` pairs sorted by alias name.
    #[must_use]
    pub fn aliases_for_index(&self, index_name: &str) -> BTreeMap<String, AliasDefinition> {
        let mut out = BTreeMap::new();
        for (alias_name, bindings) in self.aliases.iter() {
            if let Some(def) = bindings.get(index_name) {
                out.insert(alias_name.clone(), def.clone());
            }
        }
        out
    }

    /// Looks up index metadata by [`IndexUuid`].
    #[must_use]
    pub fn index_by_uuid(&self, uuid: &IndexUuid) -> Option<&Arc<IndexMetadata>> {
        self.indices.get(uuid)
    }

    /// Looks up index metadata by exact index name.
    #[must_use]
    pub fn index_by_name(&self, name: &str) -> Option<&Arc<IndexMetadata>> {
        let uuid = self.indices_by_name.get(name)?;
        self.indices.get(uuid)
    }

    /// Returns the contiguous shard routing table for `index_uuid`, if present.
    #[must_use]
    pub fn shard_routings(&self, index_uuid: &IndexUuid) -> Option<&[ShardRouting]> {
        self.indices
            .get(index_uuid)
            .map(|meta| meta.shards.as_ref())
    }

    /// Returns the number of live indices in this snapshot.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }
}

/// Atomic per-document group of field additions inside a [`PutMappingDelta`].
///
/// Either every field in a group satisfies schema compatibility and `total_fields_limit` and is
/// committed together, or the entire group is rejected with zero ghost fields leaked.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DocMappingGroup {
    /// Caller-assigned identifier for correlating rejections back to the originating document.
    pub doc_group_id: u32,
    /// Fields introduced or asserted by this document group (canonically sorted).
    pub fields: Vec<FieldMapping>,
}

impl DocMappingGroup {
    /// Creates a [`DocMappingGroup`] with its fields sorted canonically.
    #[must_use]
    pub fn new(doc_group_id: u32, mut fields: Vec<FieldMapping>) -> Self {
        fields.sort();
        Self {
            doc_group_id,
            fields,
        }
    }

    /// Sorts this group's fields in canonical order in place.
    pub fn canonicalize(&mut self) {
        self.fields.sort();
    }

    /// Returns a canonically sorted clone of this group.
    #[must_use]
    pub fn canonicalized(&self) -> Self {
        let mut cloned = self.clone();
        cloned.canonicalize();
        cloned
    }

    fn sorted_field_refs(&self) -> Vec<&FieldMapping> {
        let mut refs: Vec<&FieldMapping> = self.fields.iter().collect();
        refs.sort();
        refs
    }
}

impl Serialize for DocMappingGroup {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct CanonicalDocMappingGroup<'a> {
            doc_group_id: u32,
            fields: Vec<&'a FieldMapping>,
        }

        CanonicalDocMappingGroup {
            doc_group_id: self.doc_group_id,
            fields: self.sorted_field_refs(),
        }
        .serialize(serializer)
    }
}

/// Deterministic, canonically ordered mapping update delta.
///
/// Serialization always emits groups sorted by `(doc_group_id, sorted_fields)` and fields sorted
/// canonically regardless of caller construction or hash insertion order.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PutMappingDelta {
    /// Target index UUID.
    pub index_uuid: IndexUuid,
    /// Document mapping groups evaluated atomically per group.
    pub groups: Vec<DocMappingGroup>,
    /// Changes of the root of the mapping (`dynamic`, `dynamic_templates`, ...).
    #[serde(default)]
    pub root: Option<MappingRootUpdate>,
}

/// The parameters of the mapping root that a mapping update may change. A field that is `None`
/// stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappingRootUpdate {
    /// New `dynamic` mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic: Option<DynamicMappingMode>,
    /// New `date_detection`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date_detection: Option<bool>,
    /// New `numeric_detection`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_detection: Option<bool>,
    /// New `dynamic_date_formats`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_date_formats: Option<Vec<String>>,
    /// The complete `dynamic_templates` list after the update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_templates: Option<Vec<DynamicTemplate>>,
    /// Whether `dynamic_templates` was explicitly set by this update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_templates_explicit: Option<bool>,
    /// Whether `dynamic` was explicitly set by this update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_explicit: Option<bool>,
    /// New `_source.includes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_includes: Option<Vec<String>>,
    /// New `_source.excludes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_excludes: Option<Vec<String>>,
    /// New `_field_names.enabled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_names_enabled: Option<bool>,
    /// New canonical JSON of root `_meta`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_json: Option<String>,
    /// New `_routing.required`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_required: Option<bool>,
}

impl MappingRootUpdate {
    /// Whether applying this update changes `mapping`.
    #[must_use]
    pub fn changes(&self, mapping: &IndexMapping) -> bool {
        self.dynamic.is_some_and(|v| v != mapping.dynamic)
            || self
                .date_detection
                .is_some_and(|v| v != mapping.date_detection)
            || self
                .numeric_detection
                .is_some_and(|v| v != mapping.numeric_detection)
            || self
                .dynamic_date_formats
                .as_ref()
                .is_some_and(|v| mapping.dynamic_date_formats.as_ref() != Some(v))
            || self
                .dynamic_templates
                .as_ref()
                .is_some_and(|v| *v != mapping.dynamic_templates)
            || self
                .dynamic_templates_explicit
                .is_some_and(|v| v != mapping.dynamic_templates_explicit)
            || self
                .dynamic_explicit
                .is_some_and(|v| v != mapping.dynamic_explicit)
            || self
                .source_includes
                .as_ref()
                .is_some_and(|v| *v != mapping.source_includes)
            || self
                .source_excludes
                .as_ref()
                .is_some_and(|v| *v != mapping.source_excludes)
            || self
                .field_names_enabled
                .is_some_and(|v| v != mapping.field_names_enabled)
            || self
                .meta_json
                .as_ref()
                .is_some_and(|v| mapping.meta_json.as_ref() != Some(v))
            || self
                .routing_required
                .is_some_and(|v| v != mapping.routing_required)
    }
}

impl PutMappingDelta {
    /// Creates a canonically ordered [`PutMappingDelta`].
    #[must_use]
    pub fn new(index_uuid: IndexUuid, groups: Vec<DocMappingGroup>) -> Self {
        let mut delta = Self {
            index_uuid,
            groups,
            root: None,
        };
        delta.canonicalize();
        delta
    }

    /// Adds changes of the mapping root to this delta.
    #[must_use]
    pub fn with_root(mut self, root: MappingRootUpdate) -> Self {
        self.root = Some(root);
        self
    }

    /// Canonicalizes every group's field ordering and sorts groups deterministically in place.
    pub fn canonicalize(&mut self) {
        for group in &mut self.groups {
            group.canonicalize();
        }
        self.groups
            .sort_by(|a, b| (a.doc_group_id, &a.fields).cmp(&(b.doc_group_id, &b.fields)));
    }

    /// Returns a canonically ordered clone of this delta.
    #[must_use]
    pub fn canonicalized(&self) -> Self {
        let mut cloned = self.clone();
        cloned.canonicalize();
        cloned
    }

    /// Encodes this delta into deterministic canonical JSON bytes independent of input order.
    pub fn to_canonical_bytes(&self) -> QuorixResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize canonical PutMappingDelta: {err}"),
            caused_by: None,
        })
    }

    /// Decodes and canonicalizes a [`PutMappingDelta`] from bytes produced by
    /// [`Self::to_canonical_bytes`].
    pub fn from_canonical_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        let mut delta: Self =
            serde_json::from_slice(bytes).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to deserialize PutMappingDelta: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        delta.canonicalize();
        Ok(delta)
    }
}

impl Serialize for PutMappingDelta {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct CanonicalGroupRef<'a> {
            doc_group_id: u32,
            fields: Vec<&'a FieldMapping>,
        }

        #[derive(Serialize)]
        struct CanonicalPutMappingDelta<'a> {
            index_uuid: IndexUuid,
            groups: Vec<CanonicalGroupRef<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            root: Option<&'a MappingRootUpdate>,
        }

        let mut groups: Vec<CanonicalGroupRef<'_>> = self
            .groups
            .iter()
            .map(|group| CanonicalGroupRef {
                doc_group_id: group.doc_group_id,
                fields: group.sorted_field_refs(),
            })
            .collect();
        groups.sort_by(|a, b| (a.doc_group_id, &a.fields).cmp(&(b.doc_group_id, &b.fields)));

        CanonicalPutMappingDelta {
            index_uuid: self.index_uuid,
            groups,
            root: self.root.as_ref(),
        }
        .serialize(serializer)
    }
}

/// Reason a [`DocMappingGroup`] was atomically rejected during partial-apply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MappingRejectionReason {
    /// Incoming field conflicts with an existing or earlier intra-group field type.
    FieldTypeConflict {
        /// Dotted field path.
        field: String,
        /// Existing committed or staged field type.
        existing: FieldType,
        /// Conflicting incoming field type.
        incoming: FieldType,
    },
    /// Incoming field attempts to change immutable field parameters.
    IncompatibleParameters {
        /// Dotted field path.
        field: String,
        /// Human-readable description of the mismatched parameter.
        detail: String,
    },
    /// Committing the group would exceed `index.mapping.total_fields.limit`.
    TotalFieldsLimitExceeded {
        /// Configured field limit.
        limit: usize,
        /// Total committed field count prior to this group.
        current: usize,
        /// Projected total field count if this group were applied.
        attempted: usize,
    },
    /// Field name is empty or does not match its parent `sub_fields` map key.
    InvalidFieldName {
        /// Dotted field path.
        field: String,
        /// Human-readable validation detail.
        detail: String,
    },
}

impl fmt::Display for MappingRejectionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FieldTypeConflict {
                field,
                existing,
                incoming,
            } => write!(
                f,
                "mapper [{field}] cannot be changed from type [{existing}] to [{incoming}]"
            ),
            Self::IncompatibleParameters { field, detail } => {
                write!(f, "incompatible mapping parameters for [{field}]: {detail}")
            }
            Self::TotalFieldsLimitExceeded {
                limit,
                current,
                attempted,
            } => write!(
                f,
                "limit of total fields [{limit}] has been exceeded (current: {current}, attempted: {attempted})"
            ),
            Self::InvalidFieldName { field, detail } => {
                write!(f, "invalid field name [{field}]: {detail}")
            }
        }
    }
}

/// Rejection report for a single [`DocMappingGroup`] in [`ApplyOutcome`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappingGroupRejection {
    /// Identifier of the rejected document mapping group.
    pub doc_group_id: u32,
    /// Structured reason why the entire group was rejected.
    pub reason: MappingRejectionReason,
}

impl fmt::Display for MappingGroupRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "doc_group_id {}: {}", self.doc_group_id, self.reason)
    }
}

/// Returns `true` for the shared custom-state kinds that are mutated only on the leader and never
/// accepted as finished documents over peer delta RPCs.
#[must_use]
pub fn is_leader_only_custom_kind(kind: &str) -> bool {
    matches!(
        kind,
        "plugin_state"
            | "ml_state"
            | "security"
            | "sql_settings"
            | "query_datasource"
            | "snapshot_repository"
    )
}

/// State mutation submitted to [`crate::metadata::MetadataStore::apply_delta`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterStateDelta {
    /// Creates a new index with optional initial mapping and explicit shard routings.
    CreateIndex {
        /// Unique index UUID.
        uuid: IndexUuid,
        /// Lowercase OpenSearch index name.
        name: String,
        /// Index settings.
        settings: IndexSettings,
        /// Optional initial mapping (defaults to empty mapping at version `1`).
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional explicit shard routing entries (synthesized when empty).
        #[serde(default)]
        shards: Vec<ShardRouting>,
        /// Optional initial primary term per allocation unit (snapshot restore / takeover).
        /// Empty for normal creates so payloads match older versions.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Creates a new split index (per-shard allocation units) with `number_of_shards > 1`.
    /// Requires placement version 2 in a cluster.
    CreateSplitIndex {
        /// Unique index UUID.
        uuid: IndexUuid,
        /// Lowercase OpenSearch index name.
        name: String,
        /// Index settings (`number_of_shards >= 2`).
        settings: IndexSettings,
        /// Optional initial mapping (defaults to empty mapping at version `1`).
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional initial primary term per allocation unit (snapshot restore / takeover).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Deletes an existing index by UUID.
    DeleteIndex {
        /// Target index UUID.
        index_uuid: IndexUuid,
    },
    /// Applies a canonical partial-apply [`PutMappingDelta`].
    PutMappingDelta(PutMappingDelta),
    /// Updates dynamic settings (and reconciles replica routing counts if changed).
    UpdateSettings {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Dynamic settings update payload.
        update: IndexSettingsUpdate,
    },
    /// Advances `ClusterState::security_epoch` monotonically (`None` increments by `1`).
    AdvanceSecurityEpoch {
        /// Explicit target epoch (`> current`), or `None` to increment by `1`.
        new_epoch: Option<u64>,
    },
    /// Creates or replaces a reusable component template.
    PutComponentTemplate(ComponentTemplate),
    /// Deletes a component template (fails if referenced by any composable index template).
    DeleteComponentTemplate {
        /// Component template name.
        name: String,
    },
    /// Creates or replaces a composable index template.
    PutIndexTemplate(IndexTemplate),
    /// Deletes a composable index template.
    DeleteIndexTemplate {
        /// Composable index template name.
        name: String,
    },
    /// Creates or replaces a legacy index template.
    PutLegacyTemplate(LegacyIndexTemplate),
    /// Deletes a legacy index template.
    DeleteLegacyTemplate {
        /// Legacy template name.
        name: String,
    },
    /// Atomically applies a batch of alias `add`, `remove`, and `remove_index` actions.
    UpdateAliases {
        /// Ordered actions validated and committed atomically.
        actions: Vec<AliasAction>,
    },
    /// Creates a new data stream together with its initial backing index atomically.
    CreateDataStream {
        /// Data stream metadata (initial generation `1`, single backing index).
        data_stream: DataStreamMetadata,
        /// UUID of the initial backing index.
        backing_uuid: IndexUuid,
        /// Initial backing index settings.
        settings: IndexSettings,
        /// Initial backing index mapping.
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional explicit shard routings for the initial backing index.
        #[serde(default)]
        shards: Vec<ShardRouting>,
        /// Optional initial primary term per allocation unit (snapshot restore).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Creates a new data stream whose initial backing index uses per-shard allocation units.
    /// Requires `number_of_shards > 1` and placement version 2 in a cluster.
    CreateSplitDataStream {
        /// Data stream metadata (initial generation `1`, single backing index).
        data_stream: DataStreamMetadata,
        /// UUID of the initial backing index.
        backing_uuid: IndexUuid,
        /// Initial backing index settings (`number_of_shards >= 2`).
        settings: IndexSettings,
        /// Initial backing index mapping.
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional initial primary term per allocation unit (snapshot restore).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Atomically rolls over a data stream to a new backing index and increments `generation`.
    RolloverDataStream {
        /// Data stream name.
        name: String,
        /// Expected current generation for CAS fencing.
        expected_generation: u64,
        /// New backing index name.
        new_backing_index: String,
        /// UUID of the new backing index.
        new_backing_uuid: IndexUuid,
        /// New backing index settings.
        settings: IndexSettings,
        /// New backing index mapping.
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional explicit shard routings for the new backing index.
        #[serde(default)]
        shards: Vec<ShardRouting>,
        /// Optional initial primary term per allocation unit (snapshot restore).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Atomically rolls over a data stream to a split backing index (per-shard units).
    /// Requires `number_of_shards > 1` and placement version 2 in a cluster.
    RolloverSplitDataStream {
        /// Data stream name.
        name: String,
        /// Expected current generation for CAS fencing.
        expected_generation: u64,
        /// New backing index name.
        new_backing_index: String,
        /// UUID of the new backing index.
        new_backing_uuid: IndexUuid,
        /// New backing index settings (`number_of_shards >= 2`).
        settings: IndexSettings,
        /// New backing index mapping.
        #[serde(default)]
        mapping: IndexMapping,
        /// Optional initial primary term per allocation unit (snapshot restore).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        primary_terms: Vec<u64>,
    },
    /// Atomically deletes a data stream and all of its backing indices.
    DeleteDataStream {
        /// Data stream name.
        name: String,
    },
    /// Creates or replaces an ingest pipeline definition.
    PutIngestPipeline(IngestPipelineMetadata),
    /// Deletes an ingest pipeline by exact ID or wildcard pattern.
    DeleteIngestPipeline {
        /// Pipeline ID or wildcard pattern (`*`).
        id: String,
    },
    /// Creates or replaces one opaque durable configuration document.
    PutCustom {
        /// Document kind (for example `stored_script`); must not contain `/`.
        kind: String,
        /// Document identifier within the kind.
        id: String,
        /// JSON text of the document.
        value: String,
    },
    /// Removes one opaque durable configuration document (no-op when absent).
    DeleteCustom {
        /// Document kind.
        kind: String,
        /// Document identifier within the kind.
        id: String,
    },
    /// Atomically sets or removes a single key in `custom["cluster_settings"]["transient"]`
    /// without overwriting concurrent updates to other keys. Requires placement version 6.
    SetTransientClusterSetting {
        /// Setting key (for example `cluster.blocks.create_index`).
        key: String,
        /// JSON-encoded value to store, or `None` to remove the key from transient settings.
        value: Option<String>,
    },
    /// Atomically applies per-key persistent and transient cluster setting updates in a single
    /// state machine transition, validating shard limits and merged disk watermarks inside apply.
    /// Requires placement version 6.
    UpdateClusterSettings {
        /// Per-key persistent updates (`Some(json)` sets, `None` removes).
        persistent: Vec<(String, Option<String>)>,
        /// Per-key transient updates (`Some(json)` sets, `None` removes).
        transient: Vec<(String, Option<String>)>,
    },
    /// Names the cluster: replaces the nil uuid a new replicated state starts with. The same uuid
    /// again changes nothing; another one is refused, a cluster never changes its uuid.
    SetClusterUuid {
        /// The uuid of the cluster.
        cluster_uuid: IndexUuid,
    },
    /// Registers or updates a node and marks it present. Applying it again changes nothing.
    NodeJoined {
        /// Node description; `present` is forced to `true`.
        node: ClusterNode,
    },
    /// Marks a node absent and fails it over where needed. Applying it again changes nothing.
    NodeLeft {
        /// Node that left.
        node_id: NodeId,
    },
    /// Forgets an absent node: it leaves `data_order` and the node table so its copies are placed
    /// elsewhere. Rejected while the node is present or holds the only in-sync copy of an index;
    /// an unknown node is a no-op.
    NodeReleased {
        /// Node to release.
        node_id: NodeId,
    },
    /// Moves a recovered copy to `in_sync`. Rejected with a version conflict on a stale term.
    CopyStarted {
        /// Index of the copy.
        index_uuid: IndexUuid,
        /// Shard unit of the copy (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Node holding the copy.
        node_id: NodeId,
        /// Primary term the recovery ran against.
        primary_term: u64,
        /// The listing of the recovering copy the recovery belongs to; `None` from 1.0.0.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recovery_id: Option<u64>,
    },
    /// Removes a copy from `in_sync` (it recovers again when wanted). The primary cannot be
    /// failed. Rejected with a version conflict on a stale term.
    CopyFailed {
        /// Index of the copy.
        index_uuid: IndexUuid,
        /// Shard unit of the copy (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Node holding the copy.
        node_id: NodeId,
        /// Primary term of the writer that saw the failure.
        primary_term: u64,
    },
    /// Moves the copy of an index or shard unit from one node to another: the new node recovers
    /// it, then the old copy goes away (reroute `move`).
    MoveCopy {
        /// Index to move.
        index_uuid: IndexUuid,
        /// Shard unit to move (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Node that holds the copy now.
        from_node: NodeId,
        /// Node that gets the copy.
        to_node: NodeId,
    },
    /// Cancels a move that involves the node, as source or as target (reroute `cancel`).
    CancelMove {
        /// Index of the copy.
        index_uuid: IndexUuid,
        /// Shard unit of the move (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Node on either side of the move.
        node_id: NodeId,
    },
    /// Drops the source of a move whose target is in sync, and hands the primary over when the
    /// source holds it. Proposed by the primary, with its writes held.
    MoveFinished {
        /// Index of the move.
        index_uuid: IndexUuid,
        /// Shard unit of the move (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Primary term of the proposer.
        primary_term: u64,
        /// Node whose copy goes away.
        source: NodeId,
        /// Node that has the new copy.
        target: NodeId,
    },
    /// Lists the recovering copies of an index anew, so that late reports of their earlier
    /// recoveries are refused. Proposed by a primary before it writes again.
    RenewRecoveries {
        /// Index of the copies.
        index_uuid: IndexUuid,
        /// Shard unit of the copies (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Primary term of the proposer.
        primary_term: u64,
    },
    /// Switches the placement of copies to a newer version once every node knows it.
    SetPlacementVersion {
        /// Version to use from now on.
        version: u32,
        /// Every node the leader knows, all of which support the version.
        nodes: Vec<NodeId>,
    },
    /// Converts a whole index into one allocation unit per logical shard in place, keeping the
    /// same copies, primary, and primary term on every unit while marking every in-sync copy as
    /// converting until its files are ready on disk.
    ConvertLayout {
        /// Index to convert in place.
        index_uuid: IndexUuid,
        /// Expected primary term of unit `0` when the conversion was prepared.
        primary_term: u64,
    },
    /// Marks one node's local shard files ready after [`Self::ConvertLayout`].
    ConversionReady {
        /// Index whose local conversion finished on `node_id`.
        index_uuid: IndexUuid,
        /// Node whose files for units `0..N` are ready and open.
        node_id: NodeId,
    },
    /// Raises the primary term of a shard unit to at least `primary_term` when `node_id` is its
    /// current primary. Heals copies whose commit carries a higher term than cluster state.
    /// Requires placement version 3.
    RaisePrimaryTerm {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Shard unit (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Current primary proposing the raise.
        node_id: NodeId,
        /// Minimum primary term the unit must hold afterwards.
        primary_term: u64,
    },
    /// Moves primary ownership from `node_id` to an explicit in-sync `successor` in one atomic
    /// transition (raising `primary_term` by 1 and demoting `node_id` into `recovering`).
    /// Requires placement version 6.
    StepAsidePrimary {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Shard unit (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Current primary stepping aside.
        node_id: NodeId,
        /// Explicit in-sync copy promoted to primary.
        successor: NodeId,
        /// Term the stepping-aside primary currently serves.
        primary_term: u64,
    },
    /// Raises the monotone confirmed sequence-number lower bound (`history_floor`) for a shard
    /// unit (idempotent max). Cleared only by `allocate_stale_primary` with
    /// `accept_data_loss: true` (new `history_id`). Requires placement version 6.
    RaiseHistoryFloor {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Shard unit (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Primary term the shard currently serves.
        primary_term: u64,
        /// Minimum confirmed sequence number that a primary must reach before activating.
        floor: i64,
        /// Node that reported holding `floor`.
        holder: NodeId,
    },
    /// Allocates an unassigned replica of a shard unit onto `node_id` (reroute
    /// `allocate_replica`). Requires placement version 4.
    AllocateReplica {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Shard unit (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Data node receiving the replica copy.
        node_id: NodeId,
    },
    /// Force-allocates an unassigned primary of a shard unit onto `node_id` with a new primary
    /// term and history (reroute `allocate_stale_primary` / `allocate_empty_primary`).
    /// Requires placement version 4.
    AllocatePrimary {
        /// Target index UUID.
        index_uuid: IndexUuid,
        /// Shard unit (`0` for a whole index).
        #[serde(default, skip_serializing_if = "is_zero")]
        shard: u32,
        /// Data node receiving the primary copy.
        node_id: NodeId,
        /// `true` for `allocate_empty_primary`, `false` for `allocate_stale_primary`.
        empty: bool,
        /// Must be `true`; refused otherwise without changing state.
        accept_data_loss: bool,
        /// When `true`, leaves replica slots unassigned so a following `AllocateReplica` in the
        /// same reroute request can place them.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        defer_replicas: bool,
    },
    /// Applies several reroute commands (`MoveCopy`, `CancelMove`, `AllocateReplica`,
    /// `AllocatePrimary`) atomically in one cluster state transition. Requires placement version 4.
    RerouteBatch {
        /// Reroute commands executed in order; if any fails, nothing changes.
        commands: Vec<ClusterStateDelta>,
    },
    /// Rolls a failed [`Self::ConvertLayout`] back to a whole index when no copy finished
    /// converting yet.
    RollbackConvertLayout {
        /// Index to roll back to a whole layout.
        index_uuid: IndexUuid,
        /// Expected primary term of unit `0` when the conversion started.
        primary_term: u64,
    },
    /// Creates an index target for `_shrink`, `_split`, or `_clone` and records its owner in
    /// `ClusterState::custom` in the same transition.
    CreateResizeTarget {
        /// Target index UUID.
        uuid: IndexUuid,
        /// Target index name.
        name: String,
        /// Target index settings (carrying temporary resize blocks and marker).
        settings: IndexSettings,
        /// Target index mapping.
        #[serde(default)]
        mapping: IndexMapping,
        /// Whether to create a split layout (`number_of_shards > 1` with per-shard units).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        split: bool,
        /// Owner running the copy operation.
        owner: ResizeOwner,
    },
    /// Atomically applies final resize settings (removing temporary blocks/marker) and clears the
    /// `resize_owner/{target_uuid}` record.
    FinishResize {
        /// Target index UUID.
        target_uuid: IndexUuid,
        /// Final settings update lifting temporary resize blocks/marker.
        update: IndexSettingsUpdate,
    },
    /// Removes an unfinished resize target only if its owner entry still matches
    /// `(owner_node_id, owner_process_id)` and the unfinished marker and both blocks are present.
    /// When `require_owner_absent` is `true`, the owner process must also no longer be present
    /// in the cluster (used by the leader orphan sweep).
    RemoveResizeTarget {
        /// Target index UUID.
        target_uuid: IndexUuid,
        /// Expected owner node ID.
        owner_node_id: NodeId,
        /// Expected owner ephemeral process ID.
        owner_process_id: String,
        /// When `true`, refuse if the owner process is still present in the cluster.
        require_owner_absent: bool,
    },
}

impl std::fmt::Debug for ClusterStateDelta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PutCustom { kind, id, value } => f
                .debug_struct("PutCustom")
                .field("kind", kind)
                .field("id", id)
                .field("value", &format_args!("[{} bytes]", value.len()))
                .finish(),
            Self::DeleteCustom { kind, id } => f
                .debug_struct("DeleteCustom")
                .field("kind", kind)
                .field("id", id)
                .finish(),
            other => f
                .debug_struct("ClusterStateDelta")
                .field("kind", &other.variant_name())
                .finish(),
        }
    }
}

impl ClusterStateDelta {
    /// Returns the short variant name for diagnostics without printing document payloads.
    #[must_use]
    pub const fn variant_name(&self) -> &'static str {
        match self {
            Self::CreateIndex { .. } => "CreateIndex",
            Self::CreateSplitIndex { .. } => "CreateSplitIndex",
            Self::DeleteIndex { .. } => "DeleteIndex",
            Self::PutMappingDelta(_) => "PutMappingDelta",
            Self::UpdateSettings { .. } => "UpdateSettings",
            Self::AdvanceSecurityEpoch { .. } => "AdvanceSecurityEpoch",
            Self::PutComponentTemplate(_) => "PutComponentTemplate",
            Self::DeleteComponentTemplate { .. } => "DeleteComponentTemplate",
            Self::PutIndexTemplate(_) => "PutIndexTemplate",
            Self::DeleteIndexTemplate { .. } => "DeleteIndexTemplate",
            Self::PutLegacyTemplate(_) => "PutLegacyTemplate",
            Self::DeleteLegacyTemplate { .. } => "DeleteLegacyTemplate",
            Self::UpdateAliases { .. } => "UpdateAliases",
            Self::CreateDataStream { .. } => "CreateDataStream",
            Self::CreateSplitDataStream { .. } => "CreateSplitDataStream",
            Self::RolloverDataStream { .. } => "RolloverDataStream",
            Self::RolloverSplitDataStream { .. } => "RolloverSplitDataStream",
            Self::DeleteDataStream { .. } => "DeleteDataStream",
            Self::PutIngestPipeline(_) => "PutIngestPipeline",
            Self::DeleteIngestPipeline { .. } => "DeleteIngestPipeline",
            Self::PutCustom { .. } => "PutCustom",
            Self::DeleteCustom { .. } => "DeleteCustom",
            Self::SetTransientClusterSetting { .. } => "SetTransientClusterSetting",
            Self::UpdateClusterSettings { .. } => "UpdateClusterSettings",
            Self::SetClusterUuid { .. } => "SetClusterUuid",
            Self::NodeJoined { .. } => "NodeJoined",
            Self::NodeLeft { .. } => "NodeLeft",
            Self::NodeReleased { .. } => "NodeReleased",
            Self::CopyStarted { .. } => "CopyStarted",
            Self::CopyFailed { .. } => "CopyFailed",
            Self::MoveCopy { .. } => "MoveCopy",
            Self::CancelMove { .. } => "CancelMove",
            Self::MoveFinished { .. } => "MoveFinished",
            Self::RenewRecoveries { .. } => "RenewRecoveries",
            Self::SetPlacementVersion { .. } => "SetPlacementVersion",
            Self::ConvertLayout { .. } => "ConvertLayout",
            Self::ConversionReady { .. } => "ConversionReady",
            Self::RaisePrimaryTerm { .. } => "RaisePrimaryTerm",
            Self::StepAsidePrimary { .. } => "StepAsidePrimary",
            Self::RaiseHistoryFloor { .. } => "RaiseHistoryFloor",
            Self::AllocateReplica { .. } => "AllocateReplica",
            Self::AllocatePrimary { .. } => "AllocatePrimary",
            Self::RerouteBatch { .. } => "RerouteBatch",
            Self::RollbackConvertLayout { .. } => "RollbackConvertLayout",
            Self::CreateResizeTarget { .. } => "CreateResizeTarget",
            Self::FinishResize { .. } => "FinishResize",
            Self::RemoveResizeTarget { .. } => "RemoveResizeTarget",
        }
    }

    /// Returns `true` when applying the delta a second time (after a lost answer) succeeds
    /// without changing the state again.
    ///
    /// Not repeat-safe: deletes (the second one is "not found"), alias actions, security epoch
    /// bumps (`None` bumps again, `Some` must strictly increase) and index template removal.
    /// Creates are repeat-safe because a second create with the same uuid and name is a no-op.
    #[must_use]
    pub fn is_repeat_safe(&self) -> bool {
        !matches!(
            self,
            Self::DeleteIndex { .. }
                | Self::FinishResize { .. }
                | Self::RemoveResizeTarget { .. }
                | Self::AdvanceSecurityEpoch { .. }
                | Self::DeleteComponentTemplate { .. }
                | Self::DeleteIndexTemplate { .. }
                | Self::DeleteLegacyTemplate { .. }
                | Self::UpdateAliases { .. }
                | Self::DeleteDataStream { .. }
                | Self::DeleteIngestPipeline { .. }
                | Self::MoveCopy { .. }
                | Self::CancelMove { .. }
                | Self::MoveFinished { .. }
                | Self::SetPlacementVersion { .. }
                | Self::ConvertLayout { .. }
                | Self::AllocateReplica { .. }
                | Self::AllocatePrimary { .. }
                | Self::RerouteBatch { .. }
                | Self::StepAsidePrimary { .. }
        )
    }

    /// Returns `true` when the delta can change what the planner decides for indices it does not
    /// name: indices that appear or vanish, data streams whose backing indices change, settings
    /// of an index, settings of the cluster.
    fn changes_placement(&self) -> bool {
        match self {
            Self::CreateIndex { .. }
            | Self::CreateSplitIndex { .. }
            | Self::CreateResizeTarget { .. }
            | Self::DeleteIndex { .. }
            | Self::RemoveResizeTarget { .. }
            | Self::UpdateSettings { .. }
            | Self::FinishResize { .. }
            | Self::CreateDataStream { .. }
            | Self::CreateSplitDataStream { .. }
            | Self::RolloverDataStream { .. }
            | Self::RolloverSplitDataStream { .. }
            | Self::DeleteDataStream { .. } => true,
            Self::PutCustom { kind, .. } | Self::DeleteCustom { kind, .. } => {
                kind == "cluster_settings"
                    || kind == super::allocation_rules::DISK_USAGE_CUSTOM_KIND
            }
            Self::SetTransientClusterSetting { key, .. } => {
                key != super::allocation_rules::CLUSTER_CREATE_INDEX_BLOCK
            }
            Self::UpdateClusterSettings {
                persistent,
                transient,
            } => persistent
                .iter()
                .chain(transient.iter())
                .any(|(k, _)| k != super::allocation_rules::CLUSTER_CREATE_INDEX_BLOCK),
            _ => false,
        }
    }

    /// Minimum placement version a node must support to apply this delta.
    #[must_use]
    pub fn required_placement_version(&self) -> Option<u32> {
        match self {
            Self::SetPlacementVersion { version, .. } => Some(*version),
            Self::RaisePrimaryTerm { .. } => Some(PRIMARY_TERM_PLACEMENT_VERSION),
            Self::StepAsidePrimary { .. } => Some(STEP_ASIDE_PLACEMENT_VERSION),
            Self::RaiseHistoryFloor { .. } => Some(LATEST_PLACEMENT_VERSION),
            Self::CreateResizeTarget { .. }
            | Self::FinishResize { .. }
            | Self::RemoveResizeTarget { .. } => Some(RESIZE_OWNER_PLACEMENT_VERSION),
            Self::AllocateReplica { .. }
            | Self::AllocatePrimary { .. }
            | Self::RerouteBatch { .. } => Some(HISTORY_PLACEMENT_VERSION),
            Self::CreateIndex { primary_terms, .. }
            | Self::CreateSplitIndex { primary_terms, .. }
            | Self::CreateDataStream { primary_terms, .. }
            | Self::CreateSplitDataStream { primary_terms, .. }
            | Self::RolloverDataStream { primary_terms, .. }
            | Self::RolloverSplitDataStream { primary_terms, .. }
                if !primary_terms.is_empty() =>
            {
                Some(PRIMARY_TERM_PLACEMENT_VERSION)
            }
            Self::ConvertLayout { .. }
            | Self::ConversionReady { .. }
            | Self::RollbackConvertLayout { .. }
            | Self::CreateSplitIndex { .. }
            | Self::CreateSplitDataStream { .. }
            | Self::RolloverSplitDataStream { .. } => Some(SHARD_PLACEMENT_VERSION),
            _ => None,
        }
    }

    /// Encodes this delta into deterministic canonical JSON bytes.
    pub fn to_canonical_bytes(&self) -> QuorixResult<Vec<u8>> {
        let result = match self {
            Self::CreateIndex {
                uuid,
                name,
                settings,
                mapping,
                shards,
                primary_terms,
            } => {
                let mut sorted_shards = shards.clone();
                sort_shards_canonically(&mut sorted_shards);
                let canonical = Self::CreateIndex {
                    uuid: *uuid,
                    name: name.clone(),
                    settings: settings.clone(),
                    mapping: mapping.clone(),
                    shards: sorted_shards,
                    primary_terms: primary_terms.clone(),
                };
                serde_json::to_vec(&canonical)
            }
            _ => serde_json::to_vec(self),
        };
        result.map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize canonical ClusterStateDelta: {err}"),
            caused_by: None,
        })
    }
}

/// Committed Raft leader identity observed when a leader synchronized state before a write.
///
/// Carried only in memory so RaftCore can reject a write whose leader term changed (including
/// `A -> B -> A` re-election) before appending anything to the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaderStamp {
    /// Raft term of the committed leader.
    pub term: u64,
    /// Raft node id of the committed leader.
    pub node_id: u64,
}

/// Result returned when applying a [`ClusterStateDelta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyOutcome {
    /// Resulting `ClusterState::state_version`.
    pub state_version: u64,
    /// Target index mapping version after apply, when relevant to the delta.
    pub mapping_version: Option<u64>,
    /// Resulting `ClusterState::security_epoch`.
    pub security_epoch: u64,
    /// Document mapping groups atomically rejected during [`ClusterStateDelta::PutMappingDelta`].
    pub rejected_groups: Vec<MappingGroupRejection>,
}

/// Output of a validated pure transition on [`ClusterState`].
#[derive(Debug, Clone)]
pub struct StateTransition {
    /// State after the delta.
    pub next_state: ClusterState,
    /// Canonical form of the delta, the one to log.
    pub canonical_delta: ClusterStateDelta,
    /// Result handed to the writer.
    pub outcome: ApplyOutcome,
    /// `false` when the delta changed nothing (no version bump, nothing to log).
    pub mutated: bool,
}

impl ClusterState {
    /// Validates and computes the next [`ClusterState`] without performing any I/O.
    ///
    /// This is the only implementation of the state machine; every store calls it.
    pub fn apply_delta_pure(&self, delta: ClusterStateDelta) -> QuorixResult<StateTransition> {
        let replan = delta.changes_placement();
        let mut transition = self.apply_delta_inner(delta)?;
        if transition.mutated {
            if replan {
                transition.next_state = transition.next_state.clone().replanned();
            }
            transition.next_state.stamp_recoveries();
        }
        Ok(transition)
    }

    fn apply_delta_inner(&self, delta: ClusterStateDelta) -> QuorixResult<StateTransition> {
        match delta {
            ClusterStateDelta::CreateIndex {
                uuid,
                name,
                settings,
                mapping,
                shards,
                primary_terms,
            } => self.apply_create_index_with_layout(
                uuid,
                name,
                settings,
                mapping,
                shards,
                false,
                primary_terms,
            ),
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name,
                settings,
                mapping,
                primary_terms,
            } => self.apply_create_index_with_layout(
                uuid,
                name,
                settings,
                mapping,
                Vec::new(),
                true,
                primary_terms,
            ),
            ClusterStateDelta::DeleteIndex { index_uuid } => self.apply_delete_index(index_uuid),
            ClusterStateDelta::PutMappingDelta(put) => self.apply_put_mapping(put),
            ClusterStateDelta::UpdateSettings { index_uuid, update } => {
                self.apply_update_settings(index_uuid, update)
            }
            ClusterStateDelta::AdvanceSecurityEpoch { new_epoch } => {
                self.apply_advance_security_epoch(new_epoch)
            }
            ClusterStateDelta::PutComponentTemplate(template) => {
                self.apply_put_component_template(template)
            }
            ClusterStateDelta::DeleteComponentTemplate { name } => {
                self.apply_delete_component_template(name)
            }
            ClusterStateDelta::PutIndexTemplate(template) => {
                self.apply_put_index_template(template)
            }
            ClusterStateDelta::DeleteIndexTemplate { name } => {
                self.apply_delete_index_template(name)
            }
            ClusterStateDelta::PutLegacyTemplate(template) => {
                self.apply_put_legacy_template(template)
            }
            ClusterStateDelta::DeleteLegacyTemplate { name } => {
                self.apply_delete_legacy_template(name)
            }
            ClusterStateDelta::UpdateAliases { actions } => self.apply_update_aliases(actions),
            ClusterStateDelta::CreateDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                shards: _,
                primary_terms,
            } => self.apply_create_data_stream_with_layout(
                data_stream,
                backing_uuid,
                settings,
                mapping,
                false,
                primary_terms,
            ),
            ClusterStateDelta::CreateSplitDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                primary_terms,
            } => self.apply_create_data_stream_with_layout(
                data_stream,
                backing_uuid,
                settings,
                mapping,
                true,
                primary_terms,
            ),
            ClusterStateDelta::RolloverDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                shards: _,
                primary_terms,
            } => self.apply_rollover_data_stream_with_layout(
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                false,
                primary_terms,
            ),
            ClusterStateDelta::RolloverSplitDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                primary_terms,
            } => self.apply_rollover_data_stream_with_layout(
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                true,
                primary_terms,
            ),
            ClusterStateDelta::DeleteDataStream { name } => self.apply_delete_data_stream(name),
            ClusterStateDelta::PutIngestPipeline(pipeline) => {
                self.apply_put_ingest_pipeline(pipeline)
            }
            ClusterStateDelta::DeleteIngestPipeline { id } => self.apply_delete_ingest_pipeline(id),
            ClusterStateDelta::PutCustom { kind, id, value } => {
                self.apply_put_custom(kind, id, value)
            }
            ClusterStateDelta::DeleteCustom { kind, id } => self.apply_delete_custom(kind, id),
            ClusterStateDelta::SetTransientClusterSetting { key, value } => {
                self.apply_set_transient_cluster_setting(key, value)
            }
            ClusterStateDelta::UpdateClusterSettings {
                persistent,
                transient,
            } => self.apply_update_cluster_settings(persistent, transient),
            ClusterStateDelta::NodeJoined { node } => self.apply_node_joined(node),
            ClusterStateDelta::NodeLeft { node_id } => self.apply_node_left(node_id),
            ClusterStateDelta::SetClusterUuid { cluster_uuid } => {
                self.apply_set_cluster_uuid(cluster_uuid)
            }
            ClusterStateDelta::NodeReleased { node_id } => self.apply_node_released(node_id),
            ClusterStateDelta::CopyStarted {
                index_uuid,
                shard,
                node_id,
                primary_term,
                recovery_id,
            } => self.apply_copy_event(index_uuid, shard, node_id, primary_term, true, recovery_id),
            ClusterStateDelta::CopyFailed {
                index_uuid,
                shard,
                node_id,
                primary_term,
            } => self.apply_copy_event(index_uuid, shard, node_id, primary_term, false, None),
            ClusterStateDelta::MoveCopy {
                index_uuid,
                shard,
                from_node,
                to_node,
            } => self.apply_move_copy(index_uuid, shard, from_node, to_node),
            ClusterStateDelta::CancelMove {
                index_uuid,
                shard,
                node_id,
            } => self.apply_cancel_move(index_uuid, shard, node_id),
            ClusterStateDelta::MoveFinished {
                index_uuid,
                shard,
                primary_term,
                source,
                target,
            } => self.apply_move_finished(index_uuid, shard, primary_term, source, target),
            ClusterStateDelta::RenewRecoveries {
                index_uuid,
                shard,
                primary_term,
            } => self.apply_renew_recoveries(index_uuid, shard, primary_term),
            ClusterStateDelta::SetPlacementVersion { version, nodes } => {
                self.apply_set_placement_version(version, nodes)
            }
            ClusterStateDelta::ConvertLayout {
                index_uuid,
                primary_term,
            } => self.apply_convert_layout(index_uuid, primary_term),
            ClusterStateDelta::ConversionReady {
                index_uuid,
                node_id,
            } => self.apply_conversion_ready(index_uuid, node_id),
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid,
                shard,
                node_id,
                primary_term,
            } => self.apply_raise_primary_term(index_uuid, shard, node_id, primary_term),
            ClusterStateDelta::StepAsidePrimary {
                index_uuid,
                shard,
                node_id,
                successor,
                primary_term,
            } => self.apply_step_aside_primary(index_uuid, shard, node_id, successor, primary_term),
            ClusterStateDelta::RaiseHistoryFloor {
                index_uuid,
                shard,
                primary_term,
                floor,
                holder,
            } => self.apply_raise_history_floor(index_uuid, shard, primary_term, floor, holder),
            ClusterStateDelta::AllocateReplica {
                index_uuid,
                shard,
                node_id,
            } => self.apply_allocate_replica(index_uuid, shard, node_id),
            ClusterStateDelta::AllocatePrimary {
                index_uuid,
                shard,
                node_id,
                empty,
                accept_data_loss,
                defer_replicas,
            } => self.apply_allocate_primary(
                index_uuid,
                shard,
                node_id,
                empty,
                accept_data_loss,
                defer_replicas,
            ),
            ClusterStateDelta::RerouteBatch { commands } => self.apply_reroute_batch(commands),
            ClusterStateDelta::RollbackConvertLayout {
                index_uuid,
                primary_term,
            } => self.apply_rollback_convert_layout(index_uuid, primary_term),
            ClusterStateDelta::CreateResizeTarget {
                uuid,
                name,
                settings,
                mapping,
                split,
                owner,
            } => self.apply_create_resize_target(uuid, name, settings, mapping, split, owner),
            ClusterStateDelta::FinishResize {
                target_uuid,
                update,
            } => self.apply_finish_resize(target_uuid, update),
            ClusterStateDelta::RemoveResizeTarget {
                target_uuid,
                owner_node_id,
                owner_process_id,
                require_owner_absent,
            } => self.apply_remove_resize_target(
                target_uuid,
                owner_node_id,
                owner_process_id,
                require_owner_absent,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_create_index_with_layout(
        &self,
        uuid: IndexUuid,
        name: String,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        shards: Vec<ShardRouting>,
        force_split: bool,
        primary_terms: Vec<u64>,
    ) -> QuorixResult<StateTransition> {
        validate_index_name(&name)?;
        settings.validate()?;
        self.validate_primary_terms(&name, &settings, force_split, &primary_terms)?;
        if force_split {
            if settings.number_of_shards <= 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split index [{name}] requires number_of_shards > 1, got {}",
                        settings.number_of_shards
                    ),
                });
            }
            if self.is_clustered_state() && self.placement_version < SHARD_PLACEMENT_VERSION {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split index [{name}] requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                        self.placement_version
                    ),
                });
            }
        }

        if let Some(existing_uuid) = self.indices_by_name.get(&name) {
            if *existing_uuid == uuid {
                // The same create sent again after a lost answer.
                let delta = if force_split {
                    ClusterStateDelta::CreateSplitIndex {
                        uuid,
                        name,
                        settings,
                        mapping,
                        primary_terms,
                    }
                } else {
                    ClusterStateDelta::CreateIndex {
                        uuid,
                        name,
                        settings,
                        mapping,
                        shards: Vec::new(),
                        primary_terms,
                    }
                };
                return Ok(self.unchanged_transition(delta));
            }
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: name.clone(),
                index_uuid: Some(existing_uuid.to_string()),
                reason: format!("index [{name}/{existing_uuid}] already exists"),
            });
        }
        if self.placement_version >= super::cluster::INDEX_BALANCE_PLACEMENT_VERSION
            && super::allocation_rules::cluster_create_index_block(self).0
        {
            return Err(QuorixError::ClusterBlock {
                reason: "blocked by: [FORBIDDEN/10/cluster create-index blocked (api)];".to_owned(),
                index: None,
            });
        }

        if self.aliases.contains_key(&name) {
            return Err(QuorixError::InvalidIndexName {
                reason: format!("Invalid index name [{name}], already exists as alias"),
                index: name,
            });
        }
        if self.data_streams.contains_key(&name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: name.clone(),
                index_uuid: None,
                reason: format!("a data stream with name [{name}] already exists"),
            });
        }
        if let Some(existing_meta) = self.indices.get(&uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: existing_meta.name.clone(),
                index_uuid: Some(uuid.to_string()),
                reason: format!(
                    "index UUID [{uuid}] already exists for index [{}]",
                    existing_meta.name
                ),
            });
        }

        for (key, field) in &mapping.fields {
            validate_mapping_entry(key, field, key, false).map_err(|reason| {
                QuorixError::MapperParsing {
                    reason: reason.to_string(),
                    index: Some(name.clone()),
                    caused_by: None,
                }
            })?;
        }
        let field_count = mapping.total_field_count();
        if field_count > settings.total_fields_limit {
            return Err(QuorixError::MapperParsing {
                reason: MappingRejectionReason::TotalFieldsLimitExceeded {
                    limit: settings.total_fields_limit,
                    current: 0,
                    attempted: field_count,
                }
                .to_string(),
                index: Some(name),
                caused_by: None,
            });
        }
        mapping.version = mapping.version.max(1);

        {
            for shard in &shards {
                if shard.index_uuid != uuid {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "shard routing index_uuid [{}] does not match created index [{uuid}]",
                            shard.index_uuid
                        ),
                    });
                }
                if shard.shard_id.as_u32() >= settings.number_of_shards {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "shard_id {} is out of range for number_of_shards {}",
                            shard.shard_id, settings.number_of_shards
                        ),
                    });
                }
            }
        }

        let mapping_version = mapping.version;
        let meta = self.new_index_metadata_with_layout(
            uuid,
            name.clone(),
            settings.clone(),
            mapping.clone(),
            force_split,
            &primary_terms,
        );

        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        next_indices.insert(uuid, meta);
        next_by_name.insert(name.clone(), uuid);

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::new(next_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let outcome = ApplyOutcome {
            state_version: next_state_version,
            mapping_version: Some(mapping_version),
            security_epoch: self.security_epoch,
            rejected_groups: Vec::new(),
        };

        let canonical_delta = if force_split {
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name,
                settings,
                mapping,
                primary_terms,
            }
        } else {
            ClusterStateDelta::CreateIndex {
                uuid,
                name,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            }
        };
        Ok(StateTransition {
            next_state,
            canonical_delta,
            outcome,
            mutated: true,
        })
    }

    fn apply_create_resize_target(
        &self,
        uuid: IndexUuid,
        name: String,
        settings: IndexSettings,
        mapping: IndexMapping,
        split: bool,
        owner: ResizeOwner,
    ) -> QuorixResult<StateTransition> {
        if self.is_clustered_state() && self.placement_version < RESIZE_OWNER_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "CreateResizeTarget requires placement version [{RESIZE_OWNER_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        if !has_resize_marker_and_blocks(&settings) {
            return Err(QuorixError::IllegalArgument {
                reason: "resize target must carry __quorix_resize_in_progress, index.blocks.write, and index.blocks.read"
                    .to_owned(),
            });
        }
        if owner.target_uuid != uuid {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "resize owner target_uuid [{}] does not match created index [{uuid}]",
                    owner.target_uuid
                ),
            });
        }
        if owner.owner_process_id.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "resize owner process_id must not be empty".to_owned(),
            });
        }
        if (self.is_clustered_state() || self.nodes.contains_key(&owner.owner_node_id))
            && !self
                .nodes
                .get(&owner.owner_node_id)
                .is_some_and(|node| node.present && node.process_id == owner.owner_process_id)
        {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "resize owner [{}] (process [{}]) is not present in committed cluster state; retry once joined",
                    owner.owner_node_id, owner.owner_process_id
                ),
            });
        }
        if !self.indices.contains_key(&owner.source_uuid) {
            return Err(QuorixError::IndexNotFound {
                index: owner.source_uuid.to_string(),
                index_uuid: Some(owner.source_uuid.to_string()),
            });
        }
        let owner_json = serde_json::to_string(&owner).map_err(|err| QuorixError::Internal {
            reason: format!("failed to encode resize owner: {err}"),
            caused_by: None,
        })?;
        let mut transition = self.apply_create_index_with_layout(
            uuid,
            name.clone(),
            settings.clone(),
            mapping.clone(),
            Vec::new(),
            split,
            Vec::new(),
        )?;
        let key = custom_key(RESIZE_OWNER_CUSTOM_KIND, &uuid.to_hyphenated_string());
        if transition.mutated {
            let mut next_custom = (*transition.next_state.custom).clone();
            next_custom.insert(key, Arc::new(owner_json));
            transition.next_state.custom = Arc::new(next_custom);
        }
        transition.canonical_delta = ClusterStateDelta::CreateResizeTarget {
            uuid,
            name,
            settings,
            mapping,
            split,
            owner,
        };
        Ok(transition)
    }

    fn apply_finish_resize(
        &self,
        target_uuid: IndexUuid,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<StateTransition> {
        if self.is_clustered_state() && self.placement_version < RESIZE_OWNER_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "FinishResize requires placement version [{RESIZE_OWNER_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let key = custom_key(
            RESIZE_OWNER_CUSTOM_KIND,
            &target_uuid.to_hyphenated_string(),
        );
        let Some(raw) = self.custom.get(&key) else {
            return Err(QuorixError::IllegalState {
                reason: format!("resize operation for target [{target_uuid}] has already ended"),
            });
        };
        let owner: ResizeOwner =
            serde_json::from_str(raw).map_err(|err| QuorixError::IllegalState {
                reason: format!("invalid resize owner record for target [{target_uuid}]: {err}"),
            })?;
        if !self.indices.contains_key(&owner.source_uuid) {
            return Err(QuorixError::IndexNotFound {
                index: owner.source_uuid.to_string(),
                index_uuid: Some(owner.source_uuid.to_string()),
            });
        }
        let mut transition = self.apply_update_settings_inner(target_uuid, update.clone(), true)?;
        let mut next_custom = (*transition.next_state.custom).clone();
        next_custom.remove(&key);
        transition.next_state.custom = Arc::new(next_custom);
        if !transition.mutated {
            let next_state_version = self.next_state_version()?;
            transition.next_state.state_version = next_state_version;
            transition.outcome.state_version = next_state_version;
            transition.mutated = true;
        }
        transition.canonical_delta = ClusterStateDelta::FinishResize {
            target_uuid,
            update,
        };
        Ok(transition)
    }

    fn apply_remove_resize_target(
        &self,
        target_uuid: IndexUuid,
        owner_node_id: NodeId,
        owner_process_id: String,
        require_owner_absent: bool,
    ) -> QuorixResult<StateTransition> {
        if self.is_clustered_state() && self.placement_version < RESIZE_OWNER_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "RemoveResizeTarget requires placement version [{RESIZE_OWNER_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        if owner_process_id.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "resize owner process_id must not be empty".to_owned(),
            });
        }
        let key = custom_key(
            RESIZE_OWNER_CUSTOM_KIND,
            &target_uuid.to_hyphenated_string(),
        );
        let Some(raw) = self.custom.get(&key) else {
            return Err(QuorixError::IllegalState {
                reason: format!("no active resize owner recorded for target [{target_uuid}]"),
            });
        };
        let owner: ResizeOwner =
            serde_json::from_str(raw).map_err(|err| QuorixError::IllegalState {
                reason: format!("invalid resize owner record for target [{target_uuid}]: {err}"),
            })?;
        if owner.target_uuid != target_uuid
            || owner.owner_node_id != owner_node_id
            || owner.owner_process_id != owner_process_id
        {
            return Err(QuorixError::IllegalState {
                reason: format!("resize owner mismatch for target [{target_uuid}]"),
            });
        }
        if require_owner_absent
            && self
                .nodes
                .get(&owner.owner_node_id)
                .is_some_and(|node| node.present && node.process_id == owner.owner_process_id)
        {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "resize owner [{}] (process [{}]) is still active for target [{target_uuid}]",
                    owner.owner_node_id, owner.owner_process_id
                ),
            });
        }
        if let Some(meta) = self.indices.get(&target_uuid)
            && !has_resize_marker_and_blocks(&meta.settings)
        {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "refusing to remove target [{}/{}]: missing unfinished resize marker or blocks",
                    meta.name, target_uuid
                ),
            });
        }

        let mut next_custom = (*self.custom).clone();
        next_custom.remove(&key);
        let (next_indices, next_by_name, next_aliases) = if self.indices.contains_key(&target_uuid)
        {
            self.remove_index_from_maps(target_uuid)?
        } else {
            (
                Arc::clone(&self.indices),
                Arc::clone(&self.indices_by_name),
                Arc::clone(&self.aliases),
            )
        };
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: next_state_version,
            indices: next_indices,
            indices_by_name: next_by_name,
            aliases: next_aliases,
            custom: Arc::new(next_custom),
            ..self.clone()
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::RemoveResizeTarget {
                target_uuid,
                owner_node_id,
                owner_process_id,
                require_owner_absent,
            },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    #[allow(clippy::type_complexity)]
    fn remove_index_from_maps(
        &self,
        index_uuid: IndexUuid,
    ) -> QuorixResult<(
        Arc<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
        Arc<CoarseMap<String, IndexUuid>>,
        Arc<CoarseMap<String, Arc<BTreeMap<String, AliasDefinition>>>>,
    )> {
        let Some(existing) = self.indices.get(&index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: index_uuid.to_string(),
                index_uuid: Some(index_uuid.to_string()),
            });
        };
        if let Some(ds) = self.data_stream_for_write_index(&existing.name) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot delete index [{}], it is the write index of data stream [{}]",
                    existing.name, ds.name
                ),
            });
        }
        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        next_indices.remove(&index_uuid);
        next_by_name.remove(&existing.name);

        let mut next_aliases = (*self.aliases).clone();
        let empty_aliases: Vec<String> = next_aliases
            .iter_mut()
            .filter_map(|(alias_name, bindings)| {
                if bindings.contains_key(&existing.name) {
                    let mut updated = (**bindings).clone();
                    updated.remove(&existing.name);
                    if updated.is_empty() {
                        return Some(alias_name.clone());
                    }
                    *bindings = Arc::new(updated);
                }
                None
            })
            .collect();
        for alias_name in empty_aliases {
            next_aliases.remove(&alias_name);
        }
        Ok((
            Arc::new(next_indices),
            Arc::new(next_by_name),
            Arc::new(next_aliases),
        ))
    }

    fn apply_delete_index(&self, index_uuid: IndexUuid) -> QuorixResult<StateTransition> {
        let (next_indices, next_by_name, next_aliases) = self.remove_index_from_maps(index_uuid)?;
        let owner_key = custom_key(RESIZE_OWNER_CUSTOM_KIND, &index_uuid.to_hyphenated_string());
        let next_custom = if self.custom.contains_key(&owner_key) {
            let mut next = (*self.custom).clone();
            next.remove(&owner_key);
            Arc::new(next)
        } else {
            Arc::clone(&self.custom)
        };

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: next_indices,
            indices_by_name: next_by_name,
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: next_aliases,
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: next_custom,
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let outcome = ApplyOutcome {
            state_version: next_state_version,
            mapping_version: None,
            security_epoch: self.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteIndex { index_uuid },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_mapping(&self, mut put: PutMappingDelta) -> QuorixResult<StateTransition> {
        let Some(existing_meta) = self.indices.get(&put.index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: put.index_uuid.to_string(),
                index_uuid: Some(put.index_uuid.to_string()),
            });
        };

        put.canonicalize();

        let mut accepted_fields = existing_meta.mapping.fields.clone();
        let mut current_total = existing_meta.mapping.total_field_count();
        let limit = existing_meta.settings.total_fields_limit;
        let mut any_mutated = false;
        let mut rejected_groups = Vec::new();

        for group in &put.groups {
            match stage_mapping_group(group, &accepted_fields, current_total, limit) {
                Ok((staged, added_count, group_mutated)) => {
                    for (name, field) in staged {
                        accepted_fields.insert(name, field);
                    }
                    current_total = current_total.saturating_add(added_count);
                    any_mutated |= group_mutated;
                }
                Err(reason) => {
                    rejected_groups.push(MappingGroupRejection {
                        doc_group_id: group.doc_group_id,
                        reason,
                    });
                }
            }
        }

        let root = put
            .root
            .as_ref()
            .filter(|root| root.changes(&existing_meta.mapping));
        any_mutated |= root.is_some();

        if !any_mutated {
            let outcome = ApplyOutcome {
                state_version: self.state_version,
                mapping_version: Some(existing_meta.mapping.version),
                security_epoch: self.security_epoch,
                rejected_groups,
            };
            return Ok(StateTransition {
                next_state: self.clone(),
                canonical_delta: ClusterStateDelta::PutMappingDelta(put),
                outcome,
                mutated: false,
            });
        }

        let next_mapping_version =
            existing_meta
                .mapping
                .version
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "mapping_version overflow for index [{}]",
                        existing_meta.name
                    ),
                })?;

        let updated_meta = Arc::new(IndexMetadata {
            uuid: existing_meta.uuid,
            name: existing_meta.name.clone(),
            settings: existing_meta.settings.clone(),
            mapping: IndexMapping {
                version: next_mapping_version,
                dynamic: root
                    .and_then(|r| r.dynamic)
                    .unwrap_or(existing_meta.mapping.dynamic),
                date_detection: root
                    .and_then(|r| r.date_detection)
                    .unwrap_or(existing_meta.mapping.date_detection),
                dynamic_date_formats: root
                    .and_then(|r| r.dynamic_date_formats.clone())
                    .or_else(|| existing_meta.mapping.dynamic_date_formats.clone()),
                numeric_detection: root
                    .and_then(|r| r.numeric_detection)
                    .unwrap_or(existing_meta.mapping.numeric_detection),
                dynamic_templates: root
                    .and_then(|r| r.dynamic_templates.clone())
                    .unwrap_or_else(|| existing_meta.mapping.dynamic_templates.clone()),
                dynamic_templates_explicit: root
                    .and_then(|r| r.dynamic_templates_explicit)
                    .unwrap_or(existing_meta.mapping.dynamic_templates_explicit),
                dynamic_explicit: root
                    .and_then(|r| r.dynamic_explicit)
                    .unwrap_or(existing_meta.mapping.dynamic_explicit),
                source_enabled: existing_meta.mapping.source_enabled,
                source_includes: root
                    .and_then(|r| r.source_includes.clone())
                    .unwrap_or_else(|| existing_meta.mapping.source_includes.clone()),
                source_excludes: root
                    .and_then(|r| r.source_excludes.clone())
                    .unwrap_or_else(|| existing_meta.mapping.source_excludes.clone()),
                field_names_enabled: root
                    .and_then(|r| r.field_names_enabled)
                    .unwrap_or(existing_meta.mapping.field_names_enabled),
                meta_json: root
                    .and_then(|r| r.meta_json.clone())
                    .or_else(|| existing_meta.mapping.meta_json.clone()),
                routing_required: root
                    .and_then(|r| r.routing_required)
                    .unwrap_or(existing_meta.mapping.routing_required),
                disable_objects: existing_meta.mapping.disable_objects,
                fields: accepted_fields,
            },
            shards: Arc::clone(&existing_meta.shards),
            allocation: existing_meta.allocation.clone(),
            shard_allocations: existing_meta.shard_allocations.clone(),
        });

        let mut next_indices = (*self.indices).clone();
        next_indices.insert(put.index_uuid, updated_meta);

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let outcome = ApplyOutcome {
            state_version: next_state_version,
            mapping_version: Some(next_mapping_version),
            security_epoch: self.security_epoch,
            rejected_groups,
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::PutMappingDelta(put),
            outcome,
            mutated: true,
        })
    }

    fn apply_update_settings(
        &self,
        index_uuid: IndexUuid,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<StateTransition> {
        self.apply_update_settings_inner(index_uuid, update, false)
    }

    fn apply_update_settings_inner(
        &self,
        index_uuid: IndexUuid,
        update: IndexSettingsUpdate,
        allow_resize_blocks: bool,
    ) -> QuorixResult<StateTransition> {
        let Some(existing_meta) = self.indices.get(&index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: index_uuid.to_string(),
                index_uuid: Some(index_uuid.to_string()),
            });
        };
        if !allow_resize_blocks {
            let owner_key =
                custom_key(RESIZE_OWNER_CUSTOM_KIND, &index_uuid.to_hyphenated_string());
            if self.custom.contains_key(&owner_key)
                && update.extra.keys().any(|k| {
                    matches!(
                        k.as_str(),
                        "index.blocks.write" | "index.blocks.read" | "__quorix_resize_in_progress"
                    )
                })
            {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "cannot modify resize blocks on index [{}] while resize operation is in progress",
                        existing_meta.name
                    ),
                });
            }
        }

        let mut next_settings = existing_meta.settings.clone();
        let old_replicas = next_settings.number_of_replicas;
        if let Some(replicas) = update.number_of_replicas {
            next_settings.number_of_replicas = replicas;
        }
        if let Some(limit) = update.total_fields_limit {
            next_settings.total_fields_limit = limit;
        }
        if let Some(depth_limit) = update.mapping_depth_limit {
            next_settings.mapping_depth_limit = depth_limit;
        }
        if let Some(ignore_malformed) = update.ignore_malformed {
            next_settings.ignore_malformed = ignore_malformed;
        }
        if let Some(coerce) = update.coerce {
            next_settings.coerce = coerce;
        }
        if let Some(refresh_ms) = update.refresh_interval_ms {
            next_settings.refresh_interval_ms = refresh_ms;
        }
        for (key, value) in &update.extra {
            match value {
                Some(v) => {
                    next_settings.extra.insert(key.clone(), v.clone());
                }
                None => {
                    next_settings.extra.remove(key);
                }
            }
        }
        next_settings.validate()?;

        let (planned_settings, allocation, shard_allocations, routing) =
            self.replan_index(existing_meta, next_settings.clone());
        next_settings = planned_settings;
        let next_shards: Arc<[ShardRouting]> = if allocation == existing_meta.allocation
            && shard_allocations == existing_meta.shard_allocations
            && next_settings.number_of_replicas == old_replicas
        {
            Arc::clone(&existing_meta.shards)
        } else {
            Arc::from(routing.as_slice())
        };

        let updated_meta = Arc::new(IndexMetadata {
            uuid: existing_meta.uuid,
            name: existing_meta.name.clone(),
            settings: next_settings,
            mapping: existing_meta.mapping.clone(),
            shards: next_shards,
            allocation,
            shard_allocations,
        });

        let mut next_indices = (*self.indices).clone();
        next_indices.insert(index_uuid, updated_meta);

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let outcome = ApplyOutcome {
            state_version: next_state_version,
            mapping_version: Some(existing_meta.mapping.version),
            security_epoch: self.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::UpdateSettings { index_uuid, update },
            outcome,
            mutated: true,
        })
    }

    fn apply_advance_security_epoch(
        &self,
        new_epoch: Option<u64>,
    ) -> QuorixResult<StateTransition> {
        let target =
            match new_epoch {
                Some(epoch) => epoch,
                None => self.security_epoch.checked_add(1).ok_or_else(|| {
                    QuorixError::IllegalArgument {
                        reason: "security_epoch overflow".to_owned(),
                    }
                })?,
            };
        if target <= self.security_epoch {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "security_epoch must strictly increase (current: {}, requested: {target})",
                    self.security_epoch
                ),
            });
        }

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: target,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let outcome = ApplyOutcome {
            state_version: next_state_version,
            mapping_version: None,
            security_epoch: target,
            rejected_groups: Vec::new(),
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::AdvanceSecurityEpoch {
                new_epoch: Some(target),
            },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_component_template(
        &self,
        template: ComponentTemplate,
    ) -> QuorixResult<StateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "component template name must not be empty".to_owned(),
            });
        }
        let mut next = (*self.component_templates).clone();
        next.insert(template.name.clone(), Arc::new(template.clone()));
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::new(next),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::PutComponentTemplate(template),
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_component_template(&self, name: String) -> QuorixResult<StateTransition> {
        if !self.component_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "component_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("component template [{name}] missing"),
            });
        }
        let mut users: Vec<String> = self
            .index_templates
            .iter()
            .filter(|(_, tpl)| tpl.composed_of.iter().any(|c| c == &name))
            .map(|(tpl_name, _)| tpl_name.clone())
            .collect();
        if !users.is_empty() {
            users.sort();
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "component templates [{name}] cannot be removed as they are still in use by index templates [{}]",
                    users.join(", ")
                ),
            });
        }
        let mut next = (*self.component_templates).clone();
        next.remove(&name);
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::new(next),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteComponentTemplate { name },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_put_index_template(&self, template: IndexTemplate) -> QuorixResult<StateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "index template name must not be empty".to_owned(),
            });
        }
        for pattern in &template.index_patterns {
            if pattern.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "index template [{}] contains an empty index_pattern",
                        template.name
                    ),
                });
            }
        }
        let missing: Vec<&str> = template
            .composed_of
            .iter()
            .filter(|component| !self.component_templates.contains_key(*component))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index_template [{name}] invalid, cause [index template [{name}] specifies component templates [{}] that do not exist]",
                    missing.join(", "),
                    name = template.name
                ),
            });
        }
        let same_priority: Vec<(&String, &Arc<IndexTemplate>)> = self
            .index_templates
            .iter()
            .filter(|(name, other)| {
                *name != &template.name
                    && other.priority == template.priority
                    && patterns_actually_overlap(&template.index_patterns, &other.index_patterns)
            })
            .collect();
        if !same_priority.is_empty() {
            let mut names: Vec<&str> = same_priority
                .iter()
                .map(|(name, _)| name.as_str())
                .collect();
            names.sort_unstable();
            let patterns: Vec<String> = names
                .iter()
                .filter_map(|name| self.index_templates.get(*name))
                .zip(&names)
                .map(|(other, name)| format!("{name} => [{}]", other.index_patterns.join(", ")))
                .collect();
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index template [{}] has index patterns [{}] matching patterns from existing templates [{}] with patterns ({}) that have the same priority [{}], multiple index templates may not match during index creation, please use a different priority",
                    template.name,
                    template.index_patterns.join(", "),
                    names.join(","),
                    patterns.join(","),
                    template.priority
                ),
            });
        }

        let mut next = (*self.index_templates).clone();
        next.insert(template.name.clone(), Arc::new(template.clone()));
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::new(next),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::PutIndexTemplate(template),
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_index_template(&self, name: String) -> QuorixResult<StateTransition> {
        if !self.index_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "index_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("index template [{name}] missing"),
            });
        }
        let streams: Vec<&str> = self
            .data_streams
            .values()
            .filter(|ds| ds.template == name)
            .map(|ds| ds.name.as_str())
            .collect();
        if !streams.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unable to remove composable templates [{name}] as they are in use by a data streams [{}]",
                    streams.join(", ")
                ),
            });
        }
        let mut next = (*self.index_templates).clone();
        next.remove(&name);
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::new(next),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteIndexTemplate { name },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_put_legacy_template(
        &self,
        template: LegacyIndexTemplate,
    ) -> QuorixResult<StateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "legacy index template name must not be empty".to_owned(),
            });
        }
        if template.index_patterns.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "legacy index template [{}] must specify at least one index_pattern",
                    template.name
                ),
            });
        }
        let mut next = (*self.legacy_templates).clone();
        next.insert(template.name.clone(), Arc::new(template.clone()));
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::new(next),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::PutLegacyTemplate(template),
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_legacy_template(&self, name: String) -> QuorixResult<StateTransition> {
        if !self.legacy_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "index_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("index_template_missing_exception: [{name}] missing"),
            });
        }
        let mut next = (*self.legacy_templates).clone();
        next.remove(&name);
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::new(next),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteLegacyTemplate { name },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_update_aliases(&self, actions: Vec<AliasAction>) -> QuorixResult<StateTransition> {
        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        let mut next_aliases: BTreeMap<String, BTreeMap<String, AliasDefinition>> = self
            .aliases
            .iter()
            .map(|(k, v)| (k.clone(), (**v).clone()))
            .collect();

        let mut touched_aliases = std::collections::BTreeSet::new();

        let mut next_custom = (*self.custom).clone();
        let mut custom_changed = false;
        for action in &actions {
            match action {
                AliasAction::Add {
                    index,
                    alias,
                    definition,
                } => {
                    validate_alias_name(alias)?;
                    if !next_by_name.contains_key(index) {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    }
                    if next_by_name.contains_key(alias) {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "alias [{alias}] cannot be created because an index with the same name already exists"
                            ),
                        });
                    }
                    if self.data_streams.contains_key(alias) {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "alias [{alias}] cannot be created because a data stream with the same name already exists"
                            ),
                        });
                    }
                    next_aliases
                        .entry(alias.clone())
                        .or_default()
                        .insert(index.clone(), definition.clone());
                    touched_aliases.insert(alias.clone());
                }
                AliasAction::Remove { index, alias } => {
                    if !next_by_name.contains_key(index) {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    }
                    let removed = next_aliases
                        .get_mut(alias)
                        .and_then(|bindings| bindings.remove(index))
                        .is_some();
                    if !removed {
                        return Err(QuorixError::ResourceNotFound {
                            resource_type: "alias".to_owned(),
                            resource_id: alias.clone(),
                            reason: format!("alias [{alias}] missing for index [{index}]"),
                        });
                    }
                    if next_aliases.get(alias).is_some_and(BTreeMap::is_empty) {
                        next_aliases.remove(alias);
                    }
                    touched_aliases.insert(alias.clone());
                }
                AliasAction::RemoveIndex { index } => {
                    if let Some(ds) = self.data_stream_for_write_index(index) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "cannot delete index [{index}], it is the write index of data stream [{}]",
                                ds.name
                            ),
                        });
                    }
                    let Some(uuid) = next_by_name.remove(index) else {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    };
                    next_indices.remove(&uuid);
                    let owner_key =
                        custom_key(RESIZE_OWNER_CUSTOM_KIND, &uuid.to_hyphenated_string());
                    if next_custom.remove(&owner_key).is_some() {
                        custom_changed = true;
                    }
                    let empty: Vec<String> = next_aliases
                        .iter_mut()
                        .filter_map(|(alias_name, bindings)| {
                            bindings.remove(index);
                            if bindings.is_empty() {
                                Some(alias_name.clone())
                            } else {
                                None
                            }
                        })
                        .collect();
                    for alias_name in empty {
                        next_aliases.remove(&alias_name);
                    }
                }
            }
        }

        // Enforce at most one `is_write_index: true` per touched alias.
        for alias_name in &touched_aliases {
            if let Some(bindings) = next_aliases.get(alias_name) {
                let write_indices: Vec<&str> = bindings
                    .iter()
                    .filter_map(|(idx, def)| {
                        (def.is_write_index == Some(true)).then_some(idx.as_str())
                    })
                    .collect();
                if write_indices.len() > 1 {
                    return Err(QuorixError::IllegalState {
                        reason: format!(
                            "alias [{alias_name}] has more than one write index [{}]",
                            write_indices.join(",")
                        ),
                    });
                }
            }
        }

        let mut aliases_cow = CoarseMap::with_capacity(next_aliases.len());
        for (alias_name, bindings) in next_aliases {
            aliases_cow.insert(alias_name, Arc::new(bindings));
        }

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::new(next_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::new(aliases_cow),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: if custom_changed {
                Arc::new(next_custom)
            } else {
                Arc::clone(&self.custom)
            },
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::UpdateAliases { actions },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_create_data_stream_with_layout(
        &self,
        data_stream: DataStreamMetadata,
        backing_uuid: IndexUuid,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        force_split: bool,
        primary_terms: Vec<u64>,
    ) -> QuorixResult<StateTransition> {
        validate_index_name(&data_stream.name)?;
        self.validate_primary_terms(&data_stream.name, &settings, force_split, &primary_terms)?;
        if force_split {
            if settings.number_of_shards <= 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split data stream [{}] requires number_of_shards > 1, got {}",
                        data_stream.name, settings.number_of_shards
                    ),
                });
            }
            if self.is_clustered_state() && self.placement_version < SHARD_PLACEMENT_VERSION {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split data stream [{}] requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                        data_stream.name, self.placement_version
                    ),
                });
            }
        }
        if let Some(existing) = self.data_streams.get(&data_stream.name) {
            let backing_matches = data_stream.backing_indices.len() == 1
                && existing.backing_indices.first() == data_stream.backing_indices.first()
                && self
                    .indices
                    .get(&backing_uuid)
                    .is_some_and(|m| Some(&m.name) == data_stream.backing_indices.first());
            if backing_matches {
                // The same create sent again after a lost answer.
                let delta = if force_split {
                    ClusterStateDelta::CreateSplitDataStream {
                        data_stream,
                        backing_uuid,
                        settings,
                        mapping,
                        primary_terms,
                    }
                } else {
                    ClusterStateDelta::CreateDataStream {
                        data_stream,
                        backing_uuid,
                        settings,
                        mapping,
                        shards: Vec::new(),
                        primary_terms,
                    }
                };
                return Ok(self.unchanged_transition(delta));
            }
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "data_stream".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: None,
                reason: format!("data_stream [{}] already exists", data_stream.name),
            });
        }
        if self.indices_by_name.contains_key(&data_stream.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&data_stream.name)
                    .map(ToString::to_string),
                reason: format!("an index with name [{}] already exists", data_stream.name),
            });
        }
        if self.aliases.contains_key(&data_stream.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: None,
                reason: format!("an alias with name [{}] already exists", data_stream.name),
            });
        }
        if data_stream.backing_indices.len() != 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "new data stream [{}] must have exactly 1 initial backing index",
                    data_stream.name
                ),
            });
        }
        let backing_name = data_stream.backing_indices[0].clone();
        validate_index_name(&backing_name)?;
        settings.validate()?;
        if self.indices_by_name.contains_key(&backing_name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: backing_name.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&backing_name)
                    .map(ToString::to_string),
                reason: format!("backing index [{backing_name}] already exists"),
            });
        }
        if self.indices.contains_key(&backing_uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: backing_name.clone(),
                index_uuid: Some(backing_uuid.to_string()),
                reason: format!("backing index UUID [{backing_uuid}] already exists"),
            });
        }
        for (key, field) in &mapping.fields {
            validate_mapping_entry(key, field, key, false).map_err(|reason| {
                QuorixError::MapperParsing {
                    reason: reason.to_string(),
                    index: Some(backing_name.clone()),
                    caused_by: None,
                }
            })?;
        }
        mapping.version = mapping.version.max(1);

        let mapping_version = mapping.version;
        let meta = self.new_index_metadata_with_layout(
            backing_uuid,
            backing_name.clone(),
            settings.clone(),
            mapping.clone(),
            force_split,
            &primary_terms,
        );

        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        let mut next_ds = (*self.data_streams).clone();
        next_indices.insert(backing_uuid, meta);
        next_by_name.insert(backing_name, backing_uuid);
        next_ds.insert(data_stream.name.clone(), Arc::new(data_stream.clone()));

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::new(next_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::new(next_ds),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let canonical_delta = if force_split {
            ClusterStateDelta::CreateSplitDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                primary_terms,
            }
        } else {
            ClusterStateDelta::CreateDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            }
        };
        Ok(StateTransition {
            next_state,
            canonical_delta,
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: Some(mapping_version),
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_rollover_data_stream_with_layout(
        &self,
        name: String,
        expected_generation: u64,
        new_backing_index: String,
        new_backing_uuid: IndexUuid,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        force_split: bool,
        primary_terms: Vec<u64>,
    ) -> QuorixResult<StateTransition> {
        self.validate_primary_terms(&new_backing_index, &settings, force_split, &primary_terms)?;
        if force_split {
            if settings.number_of_shards <= 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split data stream rollover [{name}] requires number_of_shards > 1, got {}",
                        settings.number_of_shards
                    ),
                });
            }
            if self.is_clustered_state() && self.placement_version < SHARD_PLACEMENT_VERSION {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "split data stream rollover [{name}] requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                        self.placement_version
                    ),
                });
            }
        }
        let Some(existing_ds) = self.data_streams.get(&name) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.clone(),
                reason: format!("no such data stream [{name}]"),
            });
        };
        let target_generation = expected_generation.checked_add(1);
        let uuid_matches = self
            .indices
            .get(&new_backing_uuid)
            .is_some_and(|m| m.name == new_backing_index);
        let matches_latest = target_generation == Some(existing_ds.generation)
            && existing_ds.current_write_index() == Some(new_backing_index.as_str())
            && uuid_matches;
        // Gate earlier-generation replay on placement version 4 so older nodes never diverge.
        let matches_earlier = (!self.is_clustered_state()
            || self.placement_version >= HISTORY_PLACEMENT_VERSION)
            && uuid_matches
            && target_generation.is_some_and(|target| {
                existing_ds.generation > target
                    && existing_ds
                        .generation
                        .checked_sub(target)
                        .and_then(|offset| usize::try_from(offset).ok())
                        .and_then(|offset| {
                            existing_ds
                                .backing_indices
                                .len()
                                .checked_sub(offset.checked_add(1)?)
                        })
                        .and_then(|idx| existing_ds.backing_indices.get(idx))
                        .is_some_and(|name| name == &new_backing_index)
            });
        if matches_latest || matches_earlier {
            // The same rollover sent again after a lost answer.
            let delta = if force_split {
                ClusterStateDelta::RolloverSplitDataStream {
                    name,
                    expected_generation,
                    new_backing_index,
                    new_backing_uuid,
                    settings,
                    mapping,
                    primary_terms,
                }
            } else {
                ClusterStateDelta::RolloverDataStream {
                    name,
                    expected_generation,
                    new_backing_index,
                    new_backing_uuid,
                    settings,
                    mapping,
                    shards: Vec::new(),
                    primary_terms,
                }
            };
            return Ok(self.unchanged_transition(delta));
        }
        if existing_ds.generation != expected_generation {
            let current_write_index = existing_ds
                .current_write_index()
                .unwrap_or_default()
                .to_owned();
            return Err(QuorixError::StaleWriteIndex {
                data_stream: name,
                expected_generation,
                current_generation: existing_ds.generation,
                current_write_index,
            });
        }
        validate_index_name(&new_backing_index)?;
        settings.validate()?;
        if self.indices_by_name.contains_key(&new_backing_index) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: new_backing_index.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&new_backing_index)
                    .map(ToString::to_string),
                reason: format!("backing index [{new_backing_index}] already exists"),
            });
        }
        if self.indices.contains_key(&new_backing_uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: new_backing_index.clone(),
                index_uuid: Some(new_backing_uuid.to_string()),
                reason: format!("backing index UUID [{new_backing_uuid}] already exists"),
            });
        }
        let next_gen =
            existing_ds
                .generation
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("data stream [{name}] generation overflow"),
                })?;

        mapping.version = mapping.version.max(1);

        let mapping_version = mapping.version;
        let meta = self.new_index_metadata_with_layout(
            new_backing_uuid,
            new_backing_index.clone(),
            settings.clone(),
            mapping.clone(),
            force_split,
            &primary_terms,
        );

        let mut updated_ds = (**existing_ds).clone();
        updated_ds.generation = next_gen;
        updated_ds.backing_indices.push(new_backing_index.clone());

        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        let mut next_ds = (*self.data_streams).clone();
        next_indices.insert(new_backing_uuid, meta);
        next_by_name.insert(new_backing_index.clone(), new_backing_uuid);
        next_ds.insert(name.clone(), Arc::new(updated_ds));

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::new(next_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::new(next_ds),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        let canonical_delta = if force_split {
            ClusterStateDelta::RolloverSplitDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                primary_terms,
            }
        } else {
            ClusterStateDelta::RolloverDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            }
        };
        Ok(StateTransition {
            next_state,
            canonical_delta,
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: Some(mapping_version),
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_data_stream(&self, name: String) -> QuorixResult<StateTransition> {
        let Some(existing_ds) = self.data_streams.get(&name) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.clone(),
                reason: format!("no such data stream [{name}]"),
            });
        };

        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        let mut next_aliases = (*self.aliases).clone();
        let mut next_ds = (*self.data_streams).clone();
        let mut next_custom = (*self.custom).clone();
        let mut custom_changed = false;

        for backing_name in &existing_ds.backing_indices {
            if let Some(uuid) = next_by_name.remove(backing_name) {
                next_indices.remove(&uuid);
                let owner_key = custom_key(RESIZE_OWNER_CUSTOM_KIND, &uuid.to_hyphenated_string());
                if next_custom.remove(&owner_key).is_some() {
                    custom_changed = true;
                }
            }
            let empty_aliases: Vec<String> = next_aliases
                .iter_mut()
                .filter_map(|(alias_name, bindings)| {
                    if bindings.contains_key(backing_name) {
                        let mut updated = (**bindings).clone();
                        updated.remove(backing_name);
                        if updated.is_empty() {
                            return Some(alias_name.clone());
                        }
                        *bindings = Arc::new(updated);
                    }
                    None
                })
                .collect();
            for alias_name in empty_aliases {
                next_aliases.remove(&alias_name);
            }
        }
        next_ds.remove(&name);

        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(next_indices),
            indices_by_name: Arc::new(next_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::new(next_aliases),
            data_streams: Arc::new(next_ds),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: if custom_changed {
                Arc::new(next_custom)
            } else {
                Arc::clone(&self.custom)
            },
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };

        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteDataStream { name },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_put_ingest_pipeline(
        &self,
        pipeline: IngestPipelineMetadata,
    ) -> QuorixResult<StateTransition> {
        if pipeline.id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "ingest pipeline id must not be empty".to_owned(),
            });
        }
        let mut next = (*self.ingest_pipelines).clone();
        next.insert(pipeline.id.clone(), Arc::new(pipeline.clone()));
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::new(next),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::PutIngestPipeline(pipeline),
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_ingest_pipeline(&self, id: String) -> QuorixResult<StateTransition> {
        let is_wildcard = id.contains('*');
        let matched: Vec<String> = self
            .ingest_pipelines
            .keys()
            .filter(|k| {
                if is_wildcard {
                    wildcard_match(&id, k)
                } else {
                    k.as_str() == id
                }
            })
            .cloned()
            .collect();
        // The lone `*` may find nothing, as in OpenSearch.
        if matched.is_empty() && id != "*" {
            return Err(QuorixError::ResourceNotFound {
                resource_type: String::new(),
                resource_id: id.clone(),
                reason: format!("pipeline [{id}] is missing"),
            });
        }
        let mut next = (*self.ingest_pipelines).clone();
        for key in matched {
            next.remove(&key);
        }
        let next_state_version = self.next_state_version()?;
        let next_state = ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: next_state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::new(next),
            custom: Arc::clone(&self.custom),
            nodes: Arc::clone(&self.nodes),
            data_order: Arc::clone(&self.data_order),
            placement_version: self.placement_version,
        };
        Ok(StateTransition {
            next_state,
            canonical_delta: ClusterStateDelta::DeleteIngestPipeline { id },
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_put_custom(
        &self,
        kind: String,
        id: String,
        value: String,
    ) -> QuorixResult<StateTransition> {
        if kind.is_empty() || kind.contains('/') || id.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "custom state kind must be non-empty without '/' and id must not be empty"
                    .to_owned(),
            });
        }
        if kind == RESIZE_OWNER_CUSTOM_KIND {
            return Err(QuorixError::IllegalArgument {
                reason: "resize_owner records can only be changed by resize state deltas"
                    .to_owned(),
            });
        }
        let key = custom_key(&kind, &id);
        if self.custom.get(&key).is_some_and(|old| **old == value) {
            return Ok(
                self.unchanged_transition(ClusterStateDelta::AdvanceSecurityEpoch {
                    new_epoch: None,
                }),
            );
        }
        let mut next = (*self.custom).clone();
        next.insert(key, Arc::new(value.clone()));
        self.custom_transition(next, ClusterStateDelta::PutCustom { kind, id, value })
    }

    fn apply_set_cluster_uuid(&self, cluster_uuid: IndexUuid) -> QuorixResult<StateTransition> {
        let delta = ClusterStateDelta::SetClusterUuid { cluster_uuid };
        if cluster_uuid.is_nil() {
            return Err(QuorixError::IllegalArgument {
                reason: "the cluster uuid must not be nil".to_owned(),
            });
        }
        if self.cluster_uuid == cluster_uuid {
            return Ok(self.unchanged_transition(delta));
        }
        if !self.cluster_uuid.is_nil() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "the cluster already has the uuid [{}]",
                    self.cluster_uuid.to_hyphenated_string()
                ),
            });
        }
        let next_state_version = self.next_state_version()?;
        let mut next_state = self.clone();
        next_state.state_version = next_state_version;
        next_state.cluster_uuid = cluster_uuid;
        Ok(StateTransition {
            next_state,
            canonical_delta: delta,
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_delete_custom(&self, kind: String, id: String) -> QuorixResult<StateTransition> {
        if kind == RESIZE_OWNER_CUSTOM_KIND {
            return Err(QuorixError::IllegalArgument {
                reason: "resize_owner records can only be changed by resize state deltas"
                    .to_owned(),
            });
        }
        let key = custom_key(&kind, &id);
        if self.custom.get(&key).is_none() {
            return Ok(
                self.unchanged_transition(ClusterStateDelta::AdvanceSecurityEpoch {
                    new_epoch: None,
                }),
            );
        }
        let mut next = (*self.custom).clone();
        next.remove(&key);
        self.custom_transition(next, ClusterStateDelta::DeleteCustom { kind, id })
    }

    fn apply_set_transient_cluster_setting(
        &self,
        key: String,
        value: Option<String>,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < super::cluster::INDEX_BALANCE_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "SetTransientClusterSetting requires placement version [{}], current is [{}]",
                    super::cluster::INDEX_BALANCE_PLACEMENT_VERSION,
                    self.placement_version
                ),
            });
        }
        let custom_k = custom_key("cluster_settings", "transient");
        let mut settings: BTreeMap<String, String> = self
            .custom
            .get(&custom_k)
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default();
        let changed = match &value {
            Some(v) => settings.insert(key.clone(), v.clone()).as_deref() != Some(v.as_str()),
            None => settings.remove(&key).is_some(),
        };
        if !changed {
            return Ok(
                self.unchanged_transition(ClusterStateDelta::AdvanceSecurityEpoch {
                    new_epoch: None,
                }),
            );
        }
        let mut next = (*self.custom).clone();
        if settings.is_empty() {
            next.remove(&custom_k);
        } else {
            let encoded =
                serde_json::to_string(&settings).map_err(|err| QuorixError::IllegalArgument {
                    reason: format!("cannot encode transient cluster settings: {err}"),
                })?;
            next.insert(custom_k, Arc::new(encoded));
        }
        self.custom_transition(
            next,
            ClusterStateDelta::SetTransientClusterSetting { key, value },
        )
    }

    fn apply_update_cluster_settings(
        &self,
        persistent_ops: Vec<(String, Option<String>)>,
        transient_ops: Vec<(String, Option<String>)>,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < super::cluster::INDEX_BALANCE_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "UpdateClusterSettings requires placement version [{}], current is [{}]",
                    super::cluster::INDEX_BALANCE_PLACEMENT_VERSION,
                    self.placement_version
                ),
            });
        }
        let p_key = custom_key("cluster_settings", "persistent");
        let t_key = custom_key("cluster_settings", "transient");
        let parse = |k: &str| -> BTreeMap<String, String> {
            self.custom
                .get(k)
                .and_then(|raw| serde_json::from_str(raw).ok())
                .unwrap_or_default()
        };
        let mut next_p = parse(&p_key);
        let mut next_t = parse(&t_key);
        let mut p_changed = false;
        let mut t_changed = false;
        for (k, v) in &persistent_ops {
            let changed = match v {
                Some(val) => next_p.insert(k.clone(), val.clone()).as_deref() != Some(val.as_str()),
                None => next_p.remove(k).is_some(),
            };
            p_changed |= changed;
        }
        for (k, v) in &transient_ops {
            let changed = match v {
                Some(val) => next_t.insert(k.clone(), val.clone()).as_deref() != Some(val.as_str()),
                None => next_t.remove(k).is_some(),
            };
            t_changed |= changed;
        }
        let wm_keys = [
            super::allocation_rules::DISK_WATERMARK_LOW,
            super::allocation_rules::DISK_WATERMARK_HIGH,
            super::allocation_rules::DISK_WATERMARK_FLOOD_STAGE,
        ];
        let wm_touched = persistent_ops
            .iter()
            .chain(transient_ops.iter())
            .any(|(k, _)| wm_keys.contains(&k.as_str()));
        super::allocation_rules::validate_cluster_settings_maps(&next_p, &next_t, wm_touched)
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        if !p_changed && !t_changed {
            return Ok(
                self.unchanged_transition(ClusterStateDelta::AdvanceSecurityEpoch {
                    new_epoch: None,
                }),
            );
        }
        let mut next = (*self.custom).clone();
        if p_changed {
            let encoded =
                serde_json::to_string(&next_p).map_err(|err| QuorixError::IllegalArgument {
                    reason: format!("cannot encode persistent cluster settings: {err}"),
                })?;
            next.insert(p_key, Arc::new(encoded));
        }
        if t_changed {
            if next_t.is_empty() {
                next.remove(&t_key);
            } else {
                let encoded =
                    serde_json::to_string(&next_t).map_err(|err| QuorixError::IllegalArgument {
                        reason: format!("cannot encode transient cluster settings: {err}"),
                    })?;
                next.insert(t_key, Arc::new(encoded));
            }
        }
        self.custom_transition(
            next,
            ClusterStateDelta::UpdateClusterSettings {
                persistent: persistent_ops,
                transient: transient_ops,
            },
        )
    }

    fn custom_transition(
        &self,
        next: CoarseMap<String, Arc<String>>,
        canonical_delta: ClusterStateDelta,
    ) -> QuorixResult<StateTransition> {
        let next_state_version = self.next_state_version()?;
        let mut next_state = self.clone();
        next_state.state_version = next_state_version;
        next_state.custom = Arc::new(next);
        Ok(StateTransition {
            next_state,
            canonical_delta,
            outcome: ApplyOutcome {
                state_version: next_state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    pub(crate) fn next_state_version(&self) -> QuorixResult<u64> {
        self.state_version
            .checked_add(1)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "ClusterState state_version overflow".to_owned(),
            })
    }
}

/// Builds the `custom` map key for a `(kind, id)` pair.
#[must_use]
pub fn custom_key(kind: &str, id: &str) -> String {
    format!("{kind}/{id}")
}

/// Alias names follow the rules of index names, except that upper case letters are allowed.
///
/// # Errors
/// The rule that `alias` breaks.
pub fn validate_alias_name(alias: &str) -> QuorixResult<()> {
    let invalid = |reason: String| {
        Err(QuorixError::ResourceAlreadyExists {
            resource_type: "index_or_alias".to_owned(),
            resource_id: alias.to_owned(),
            index_uuid: None,
            reason: format!("__invalid_alias_name__: Invalid alias name [{alias}]: {reason}"),
        })
    };
    if alias.chars().any(|ch| {
        matches!(
            ch,
            ' ' | '"' | '*' | '\\' | '<' | '|' | ',' | '>' | '/' | '?'
        )
    }) {
        return invalid(
            "must not contain the following characters [ , \", *, \\, <, |, ,, >, /, ?]".to_owned(),
        );
    }
    if alias.is_empty() {
        return invalid("must not be empty".to_owned());
    }
    if alias.contains('#') {
        return invalid("must not contain '#'".to_owned());
    }
    if alias.contains(':') {
        return invalid("must not contain ':'".to_owned());
    }
    if alias.starts_with(['_', '-', '+']) {
        return invalid("must not start with '_', '-', or '+'".to_owned());
    }
    if alias.len() > 255 {
        return invalid(format!("index name is too long, ({} > 255)", alias.len()));
    }
    if alias == "." || alias == ".." {
        return invalid("must not be '.' or '..'".to_owned());
    }
    Ok(())
}

fn validate_index_name(name: &str) -> QuorixResult<()> {
    let invalid = |reason: &str| {
        Err(QuorixError::InvalidIndexName {
            index: name.to_owned(),
            reason: format!("Invalid index name [{name}], {reason}"),
        })
    };

    if name.is_empty() {
        return invalid("must not be empty");
    }
    if name.len() > 255 {
        return invalid("must not be longer than 255 bytes");
    }
    if name == "." || name == ".." {
        return invalid("must not be '.' or '..'");
    }
    if name.starts_with(['-', '_', '+']) {
        return invalid("must not start with '_', '-', or '+'");
    }
    for ch in name.chars() {
        if ch.is_ascii_uppercase() || ch.is_uppercase() {
            return invalid("must be lowercase");
        }
        if matches!(
            ch,
            '\\' | '/' | '*' | '?' | '"' | '<' | '>' | '|' | ',' | '#' | ':'
        ) || ch.is_whitespace()
            || ch.is_ascii_control()
        {
            return invalid(&format!("must not contain invalid character '{ch}'"));
        }
    }
    Ok(())
}

fn validate_mapping_entry(
    key: &str,
    field: &FieldMapping,
    path: &str,
    allow_empty: bool,
) -> Result<(), MappingRejectionReason> {
    if !allow_empty && (key.is_empty() || field.name.is_empty()) {
        return Err(MappingRejectionReason::InvalidFieldName {
            field: path.to_owned(),
            detail: "field name must not be empty".to_owned(),
        });
    }
    if key != field.name {
        return Err(MappingRejectionReason::InvalidFieldName {
            field: path.to_owned(),
            detail: format!(
                "sub_fields map key [{key}] does not match field.name [{}]",
                field.name
            ),
        });
    }
    let child_allow_empty = !matches!(field.field_type, FieldType::Object | FieldType::Nested);
    for (sub_key, sub_field) in &field.sub_fields {
        let sub_path = format!("{path}.{sub_key}");
        validate_mapping_entry(sub_key, sub_field, &sub_path, child_allow_empty)?;
    }
    Ok(())
}

/// Stages one document mapping group onto the accepted fields; all-or-nothing per group.
///
/// Returns the staged fields, the number of added fields and whether anything changed.
pub fn stage_mapping_group(
    group: &DocMappingGroup,
    accepted_fields: &BTreeMap<String, FieldMapping>,
    current_total: usize,
    limit: usize,
) -> Result<(BTreeMap<String, FieldMapping>, usize, bool), MappingRejectionReason> {
    let mut staged: BTreeMap<String, FieldMapping> = BTreeMap::new();
    let mut added_count = 0usize;
    let mut group_mutated = false;

    for incoming in &group.fields {
        validate_mapping_entry(&incoming.name, incoming, &incoming.name, false)?;

        let baseline = staged
            .get(&incoming.name)
            .or_else(|| accepted_fields.get(&incoming.name));

        let (merged, added, mutated) = merge_field_mapping(baseline, incoming, &incoming.name)?;
        let projected_total = current_total
            .saturating_add(added_count)
            .saturating_add(added);
        if added > 0 && projected_total > limit {
            return Err(MappingRejectionReason::TotalFieldsLimitExceeded {
                limit,
                current: current_total,
                attempted: projected_total,
            });
        }
        added_count = added_count.saturating_add(added);
        group_mutated |= mutated;
        staged.insert(incoming.name.clone(), merged);
    }

    Ok((staged, added_count, group_mutated))
}

fn merge_field_mapping(
    baseline: Option<&FieldMapping>,
    incoming: &FieldMapping,
    path: &str,
) -> Result<(FieldMapping, usize, bool), MappingRejectionReason> {
    let Some(existing) = baseline else {
        return Ok((incoming.clone(), incoming.field_count(), true));
    };

    if existing.field_type != incoming.field_type {
        return Err(MappingRejectionReason::FieldTypeConflict {
            field: path.to_owned(),
            existing: existing.field_type,
            incoming: incoming.field_type,
        });
    }
    if existing.indexed != incoming.indexed {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "indexed cannot change from {} to {}",
                existing.indexed, incoming.indexed
            ),
        });
    }
    if existing.doc_values != incoming.doc_values {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "doc_values cannot change from {} to {}",
                existing.doc_values, incoming.doc_values
            ),
        });
    }
    if existing.stored != incoming.stored {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "stored cannot change from {} to {}",
                existing.stored, incoming.stored
            ),
        });
    }

    if let Some(incoming_analyzer) = incoming.analyzer.as_deref() {
        let existing_effective = existing.analyzer.as_deref().unwrap_or("standard");
        if existing_effective != incoming_analyzer {
            return Err(MappingRejectionReason::IncompatibleParameters {
                field: path.to_owned(),
                detail: format!(
                    "analyzer cannot change from [{existing_effective}] to [{incoming_analyzer}]"
                ),
            });
        }
    }
    if let Some(incoming_enabled) = incoming.enabled {
        let existing_effective = existing.enabled.unwrap_or(true);
        if existing_effective != incoming_enabled {
            return Err(MappingRejectionReason::IncompatibleParameters {
                field: path.to_owned(),
                detail: format!(
                    "enabled cannot change from {existing_effective} to {incoming_enabled}"
                ),
            });
        }
    }
    if let Some(incoming_sf) = incoming.scaling_factor
        && let Some(existing_sf) = existing.scaling_factor
        && opt_f64_bits(Some(existing_sf)) != opt_f64_bits(Some(incoming_sf))
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("scaling_factor cannot change from {existing_sf} to {incoming_sf}"),
        });
    }
    if let Some(incoming_cv) = incoming.constant_value.as_deref()
        && let Some(existing_cv) = existing.constant_value.as_deref()
        && existing_cv != incoming_cv
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("value cannot change from [{existing_cv}] to [{incoming_cv}]"),
        });
    }
    if existing.field_type != FieldType::Alias
        && let Some(incoming_ap) = incoming.alias_path.as_deref()
        && let Some(existing_ap) = existing.alias_path.as_deref()
        && existing_ap != incoming_ap
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("path cannot change from [{existing_ap}] to [{incoming_ap}]"),
        });
    }

    if let Some(flag) = incoming.disable_objects
        && flag != existing.disable_objects.unwrap_or(false)
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: "the [disable_objects] setting is immutable after index creation".to_owned(),
        });
    }

    for (name, incoming_flag, existing_flag) in [
        (
            "include_in_parent",
            incoming.include_in_parent,
            existing.include_in_parent,
        ),
        (
            "include_in_root",
            incoming.include_in_root,
            existing.include_in_root,
        ),
    ] {
        if let Some(flag) = incoming_flag
            && flag != existing_flag.unwrap_or(false)
        {
            return Err(MappingRejectionReason::IncompatibleParameters {
                field: path.to_owned(),
                detail: format!(
                    "the [{name}] parameter can't be updated on a nested object mapping"
                ),
            });
        }
    }

    let mut merged = existing.clone();
    let mut added_count = 0usize;
    let mut mutated = false;

    if incoming.multi_valued && !merged.multi_valued {
        merged.multi_valued = true;
        mutated = true;
    }
    if let Some(ignore_above) = incoming.ignore_above
        && merged.ignore_above != Some(ignore_above)
    {
        merged.ignore_above = Some(ignore_above);
        mutated = true;
    }
    if let Some(dynamic) = incoming.dynamic
        && merged.dynamic != Some(dynamic)
    {
        merged.dynamic = Some(dynamic);
        mutated = true;
    }
    if matches!(
        merged.field_type,
        FieldType::Byte
            | FieldType::Short
            | FieldType::Integer
            | FieldType::Long
            | FieldType::UnsignedLong
            | FieldType::HalfFloat
            | FieldType::Float
            | FieldType::Double
            | FieldType::ScaledFloat
    ) {
        if merged.coerce != incoming.coerce {
            merged.coerce = incoming.coerce;
            mutated = true;
        }
        if merged.ignore_malformed != incoming.ignore_malformed {
            merged.ignore_malformed = incoming.ignore_malformed;
            mutated = true;
        }
    } else if matches!(merged.field_type, FieldType::Date | FieldType::DateNanos) {
        if merged.ignore_malformed != incoming.ignore_malformed {
            merged.ignore_malformed = incoming.ignore_malformed;
            mutated = true;
        }
    } else {
        if let Some(coerce) = incoming.coerce
            && merged.coerce != Some(coerce)
        {
            merged.coerce = Some(coerce);
            mutated = true;
        }
        if let Some(ignore_malformed) = incoming.ignore_malformed
            && merged.ignore_malformed != Some(ignore_malformed)
        {
            merged.ignore_malformed = Some(ignore_malformed);
            mutated = true;
        }
    }
    if let Some(sf) = incoming.scaling_factor
        && opt_f64_bits(merged.scaling_factor) != opt_f64_bits(Some(sf))
    {
        merged.scaling_factor = Some(sf);
        mutated = true;
    }
    if let Some(cv) = incoming.constant_value.as_ref()
        && merged.constant_value.as_ref() != Some(cv)
    {
        merged.constant_value = Some(cv.clone());
        mutated = true;
    }
    if let Some(ap) = incoming.alias_path.as_ref()
        && merged.alias_path.as_ref() != Some(ap)
    {
        merged.alias_path = Some(ap.clone());
        mutated = true;
    }
    if let Some(store) = incoming.store
        && merged.store != Some(store)
    {
        merged.store = Some(store);
        mutated = true;
    }
    if let Some(meta) = incoming.meta.as_ref() {
        if merged.meta.as_ref() != Some(meta) {
            merged.meta = Some(meta.clone());
            mutated = true;
        }
    } else if matches!(
        merged.field_type,
        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
    ) && let Some(existing_meta) = merged.meta.as_mut()
    {
        let r1 = existing_meta.remove("__quorix_search_analyzer").is_some();
        let r2 = existing_meta
            .remove("__quorix_search_quote_analyzer")
            .is_some();
        if r1 || r2 {
            if existing_meta.is_empty() {
                merged.meta = None;
            }
            mutated = true;
        }
    }
    if let Some(nv) = incoming.null_value.as_ref()
        && merged.null_value.as_ref() != Some(nv)
    {
        merged.null_value = Some(nv.clone());
        mutated = true;
    }
    if !incoming.copy_to.is_empty() && merged.copy_to != incoming.copy_to {
        merged.copy_to.clone_from(&incoming.copy_to);
        mutated = true;
    }
    if let Some(inc_knn) = incoming.knn {
        match merged.knn {
            Some(ex_knn) if ex_knn != inc_knn => {
                return Err(MappingRejectionReason::IncompatibleParameters {
                    field: path.to_owned(),
                    detail: format!("knn_vector configuration cannot change for [{path}]"),
                });
            }
            Some(_) => {}
            None => {
                merged.knn = Some(inc_knn);
                mutated = true;
            }
        }
    }

    if let Some(join) = incoming.join.as_ref()
        && merged.join.as_ref() != Some(join)
    {
        merged.join = Some(join.clone());
        mutated = true;
    }

    for (sub_name, sub_incoming) in &incoming.sub_fields {
        let sub_path = format!("{path}.{sub_name}");
        let sub_baseline = merged.sub_fields.get(sub_name);
        let (sub_merged, sub_added, sub_mutated) =
            merge_field_mapping(sub_baseline, sub_incoming, &sub_path)?;
        if sub_mutated {
            merged.sub_fields.insert(sub_name.clone(), sub_merged);
            added_count = added_count.saturating_add(sub_added);
            mutated = true;
        }
    }

    Ok((merged, added_count, mutated))
}

#[cfg(test)]
mod unit_of_tests {
    use super::*;

    #[test]
    fn unit_of_returns_zero_for_whole_and_shard_math_for_split() {
        let mut meta = IndexMetadata {
            uuid: IndexUuid::from_bytes([2; 16]),
            name: "docs".to_owned(),
            settings: IndexSettings::new(4, 0),
            mapping: IndexMapping::default(),
            shards: Arc::from([]),
            allocation: IndexAllocation::default(),
            shard_allocations: Vec::new(),
        };
        assert_eq!(meta.unit_of("doc-a", None), 0);
        assert_eq!(meta.unit_of("doc-a", Some("tenant-1")), 0);

        meta.shard_allocations = vec![
            IndexAllocation::default(),
            IndexAllocation::default(),
            IndexAllocation::default(),
        ];
        assert_eq!(
            meta.unit_of("doc-a", Some("tenant-1")),
            meta.shard_math().doc_shard("doc-a", Some("tenant-1"))
        );
        meta.settings
            .extra
            .insert("index.routing_partition_size".to_owned(), "2".to_owned());
        assert_eq!(meta.routing_partition_size(), 2);
        assert_eq!(
            meta.unit_of("doc-a", Some("tenant-1")),
            meta.shard_math().doc_shard("doc-a", Some("tenant-1"))
        );
    }

    #[test]
    fn cluster_state_and_delta_debug_omit_custom_payloads() {
        let mut state = ClusterState::empty(IndexUuid::from_bytes([9; 16]), "dbg-cluster");
        let secret = "super-sensitive-custom-payload";
        let delta = ClusterStateDelta::PutCustom {
            kind: "ml_state".to_owned(),
            id: "all".to_owned(),
            value: secret.to_owned(),
        };
        let delta_dbg = format!("{delta:?}");
        assert!(
            !delta_dbg.contains(secret),
            "delta Debug leaked payload: {delta_dbg}"
        );
        assert!(delta_dbg.contains("bytes]"));

        state = state.apply_delta_pure(delta).expect("apply").next_state;
        let state_dbg = format!("{state:?}");
        assert!(
            !state_dbg.contains(secret),
            "state Debug leaked payload: {state_dbg}"
        );
        assert!(state_dbg.contains("ml_state/all"));
        assert!(state_dbg.contains("bytes]"));
    }
}
