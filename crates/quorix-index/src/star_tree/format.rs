//! Section 11 (`STAR_TREE`) binary format, Protobuf header, and 32-byte `StarTreeNode`
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::error::Error;
use std::fmt;
use std::mem::{offset_of, size_of};

use prost::Message;
use quorix_common::QuorixError;
use quorix_storage::crc32c;
use xxhash_rust::xxh3::xxh3_64;

use crate::mapping::days_from_civil;

/// 4-byte magic identifier starting every Section 11 (`STAR_TREE`) payload (`*b"QST1"`).
pub const STAR_TREE_MAGIC: [u8; 4] = *b"QST1";

/// Active binary format version for Section 11 (`STAR_TREE`).
pub const STAR_TREE_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of the Section 11 framing header (`64 B`).
pub const STAR_TREE_SECTION_HEADER_LEN: usize = 64;

/// Fixed byte length of the trailing `XXH3-64` checksum (`8 B`).
pub const STAR_TREE_TRAILER_LEN: usize = 8;

/// Cache-line alignment in bytes for node and columnar metric arrays (`64 B`).
pub const STAR_TREE_ALIGN: usize = 64;

/// Default maximum documents per leaf node.
pub const DEFAULT_STAR_TREE_MAX_LEAF_DOCS: u32 = 10_000;

/// Default name assigned to an unnamed star-tree index.
pub const DEFAULT_STAR_TREE_NAME: &str = "_star_tree";

/// Sentinel `dimension_ord` value marking a `STAR(*)` roll-up node.
pub const STAR_NODE_ORD: u32 = u32::MAX;

/// Sentinel child/doc index marking no children or no associated agg doc.
pub const STAR_TREE_NONE_IDX: u32 = u32::MAX;

/// `StarTreeNode::node_type` for regular dimension-value internal nodes.
pub const STAR_TREE_NODE_DEFAULT: u8 = 0;

/// `StarTreeNode::node_type` for wildcard `STAR(*)` roll-up nodes.
pub const STAR_TREE_NODE_STAR: u8 = 1;

/// `StarTreeNode::node_type` for leaf nodes.
pub const STAR_TREE_NODE_LEAF: u8 = 2;

/// Fixed byte size of [`StarTreeNode`].
pub const STAR_TREE_NODE_LEN: usize = 32;

const HEADER_CRC_PREFIX_LEN: usize = 60;

/// Flat 32-byte `#[repr(C)]` node stored contiguously in Section 11.
///
/// For nodes with children `[first_child_idx..=last_child_idx]`, real dimension children are
/// sorted by ascending `dimension_ord` for O(log fanout) binary search. When a `STAR(*)` child
/// exists for the split dimension, it is always placed at `last_child_idx` with
/// `dimension_ord == STAR_NODE_ORD` (`u32::MAX`) so `STAR(*)` lookup is O(1).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StarTreeNode {
    /// Index into `ordered_dimensions` that this node's value belongs to (or `u16::MAX` for root).
    pub dimension_id: u16,
    /// Node kind: `0 = DEFAULT`, `1 = STAR(*)`, `2 = LEAF`.
    pub node_type: u8,
    /// Reserved zero byte for forward compatibility.
    pub reserved: u8,
    /// Sorted dictionary ordinal for this node's dimension value (`u32::MAX` for `STAR(*)`).
    pub dimension_ord: u32,
    /// First child index (inclusive), or [`STAR_TREE_NONE_IDX`] if no children.
    pub first_child_idx: u32,
    /// Last child index (inclusive), or [`STAR_TREE_NONE_IDX`] if no children.
    pub last_child_idx: u32,
    /// Raw leaf range start doc ID (inclusive).
    pub start_doc_id: u32,
    /// Raw leaf range end doc ID (exclusive).
    pub end_doc_id: u32,
    /// Pre-aggregated star-doc ID indexing `StarTreeMetrics` columns.
    pub agg_doc_id: u32,
    /// Reserved zero padding keeping the struct exactly 32 bytes.
    pub pad: u32,
}

const _: () = {
    assert!(size_of::<StarTreeNode>() == STAR_TREE_NODE_LEN);
    assert!(offset_of!(StarTreeNode, dimension_id) == 0);
    assert!(offset_of!(StarTreeNode, node_type) == 2);
    assert!(offset_of!(StarTreeNode, reserved) == 3);
    assert!(offset_of!(StarTreeNode, dimension_ord) == 4);
    assert!(offset_of!(StarTreeNode, first_child_idx) == 8);
    assert!(offset_of!(StarTreeNode, last_child_idx) == 12);
    assert!(offset_of!(StarTreeNode, start_doc_id) == 16);
    assert!(offset_of!(StarTreeNode, end_doc_id) == 20);
    assert!(offset_of!(StarTreeNode, agg_doc_id) == 24);
    assert!(offset_of!(StarTreeNode, pad) == 28);
};

impl StarTreeNode {
    /// Returns `true` when this node is a `STAR(*)` roll-up node.
    #[inline]
    #[must_use]
    pub const fn is_star(&self) -> bool {
        self.node_type == STAR_TREE_NODE_STAR
    }

    /// Returns `true` when this node is a leaf node.
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.node_type == STAR_TREE_NODE_LEAF
    }

    /// Returns `true` when this node has child nodes.
    #[inline]
    #[must_use]
    pub const fn has_children(&self) -> bool {
        self.first_child_idx != STAR_TREE_NONE_IDX && self.last_child_idx != STAR_TREE_NONE_IDX
    }

    /// Encodes this node into its exact 32-byte Little-Endian wire representation.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; STAR_TREE_NODE_LEN] {
        let mut out = [0u8; STAR_TREE_NODE_LEN];
        out[0..2].copy_from_slice(&self.dimension_id.to_le_bytes());
        out[2] = self.node_type;
        out[3] = self.reserved;
        out[4..8].copy_from_slice(&self.dimension_ord.to_le_bytes());
        out[8..12].copy_from_slice(&self.first_child_idx.to_le_bytes());
        out[12..16].copy_from_slice(&self.last_child_idx.to_le_bytes());
        out[16..20].copy_from_slice(&self.start_doc_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.end_doc_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.agg_doc_id.to_le_bytes());
        out[28..32].copy_from_slice(&self.pad.to_le_bytes());
        out
    }

    /// Decodes a 32-byte Little-Endian slice into a [`StarTreeNode`].
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8; STAR_TREE_NODE_LEN]) -> Self {
        Self {
            dimension_id: u16::from_le_bytes([bytes[0], bytes[1]]),
            node_type: bytes[2],
            reserved: bytes[3],
            dimension_ord: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            first_child_idx: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            last_child_idx: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            start_doc_id: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            end_doc_id: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            agg_doc_id: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            pad: u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
        }
    }
}

/// Dimension data type supported in `ordered_dimensions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum StarTreeDimensionKind {
    /// Keyword/string dimension sorted lexicographically.
    Keyword = 0,
    /// Signed 64-bit integer dimension.
    Numeric = 1,
    /// UTC epoch-millisecond date dimension bucketed to a [`DateCalendarGranularity`].
    Date = 2,
}

impl StarTreeDimensionKind {
    /// Converts a wire discriminant into a [`StarTreeDimensionKind`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Keyword),
            1 => Some(Self::Numeric),
            2 => Some(Self::Date),
            _ => None,
        }
    }
}

/// Calendar rounding granularity for date dimensions inside a star-tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum DateCalendarGranularity {
    /// Calendar year boundary (`YYYY-01-01T00:00:00Z`).
    Year = 1,
    /// Calendar quarter boundary (`Q1=Jan, Q2=Apr, Q3=Jul, Q4=Oct`).
    Quarter = 2,
    /// Calendar month boundary (`YYYY-MM-01T00:00:00Z`).
    Month = 3,
    /// UTC day boundary (`86_400_000 ms`).
    Day = 4,
    /// UTC hour boundary (`3_600_000 ms`).
    Hour = 5,
    /// UTC minute boundary (`60_000 ms`).
    Minute = 6,
}

impl DateCalendarGranularity {
    /// Converts a wire discriminant into a [`DateCalendarGranularity`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Year),
            2 => Some(Self::Quarter),
            3 => Some(Self::Month),
            4 => Some(Self::Day),
            5 => Some(Self::Hour),
            6 => Some(Self::Minute),
            _ => None,
        }
    }

    /// Canonical OpenSearch calendar interval string (`"year"`, `"quarter"`, `"month"`,
    /// `"day"`, `"hour"`, `"minute"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Quarter => "quarter",
            Self::Month => "month",
            Self::Day => "day",
            Self::Hour => "hour",
            Self::Minute => "minute",
        }
    }

    /// Floors a UTC epoch-millisecond timestamp to the start of its calendar bucket.
    #[must_use]
    pub fn floor_epoch_ms(self, epoch_ms: i64) -> i64 {
        const MS_PER_MINUTE: i64 = 60_000;
        const MS_PER_HOUR: i64 = 3_600_000;
        const MS_PER_DAY: i64 = 86_400_000;

        match self {
            Self::Minute => epoch_ms.div_euclid(MS_PER_MINUTE) * MS_PER_MINUTE,
            Self::Hour => epoch_ms.div_euclid(MS_PER_HOUR) * MS_PER_HOUR,
            Self::Day => epoch_ms.div_euclid(MS_PER_DAY) * MS_PER_DAY,
            Self::Month | Self::Quarter | Self::Year => {
                let days = epoch_ms.div_euclid(MS_PER_DAY);
                let (year, month, _day) = civil_from_days(days);
                let floored_month = match self {
                    Self::Year => 1,
                    Self::Quarter => ((month - 1) / 3) * 3 + 1,
                    Self::Month => month,
                    _ => unreachable!(),
                };
                days_from_civil(year, floored_month, 1) * MS_PER_DAY
            }
        }
    }
}

/// Converts days since Unix epoch (1970-01-01) to Gregorian `(year, month, day)`.
///
/// Howard Hinnant's branchless civil date algorithm (inverse of [`days_from_civil`]).
#[must_use]
pub const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// Supported pre-aggregated metric types inside Section 11 (`STAR_TREE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum StarTreeMetricKind {
    /// Total document count (`_doc_count`).
    Count = 1,
    /// Sum of numeric field values.
    Sum = 2,
    /// Minimum numeric field value.
    Min = 3,
    /// Maximum numeric field value.
    Max = 4,
    /// Average of numeric field values (`sum / count`).
    Avg = 5,
    /// Non-null value count for a numeric field.
    ValueCount = 6,
}

impl StarTreeMetricKind {
    /// Converts a wire discriminant into a [`StarTreeMetricKind`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Count),
            2 => Some(Self::Sum),
            3 => Some(Self::Min),
            4 => Some(Self::Max),
            5 => Some(Self::Avg),
            6 => Some(Self::ValueCount),
            _ => None,
        }
    }
}

/// Protobuf-encoded dimension specification inside [`StarTreeHeader`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct StarTreeDimensionSpec {
    /// Dimension field name (e.g., `"status"`, `"region"`, `"@timestamp"`).
    #[prost(string, tag = "1")]
    pub field: String,
    /// Dimension kind discriminant (`0=Keyword`, `1=Numeric`, `2=Date`).
    #[prost(uint32, tag = "2")]
    pub kind: u32,
    /// Optional calendar granularity discriminant for date dimensions.
    #[prost(uint32, optional, tag = "3")]
    pub date_granularity: Option<u32>,
}

impl StarTreeDimensionSpec {
    /// Creates a keyword dimension spec.
    #[must_use]
    pub fn keyword(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            kind: StarTreeDimensionKind::Keyword as u32,
            date_granularity: None,
        }
    }

    /// Creates a numeric dimension spec.
    #[must_use]
    pub fn numeric(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            kind: StarTreeDimensionKind::Numeric as u32,
            date_granularity: None,
        }
    }

    /// Creates a date dimension spec rounded to `granularity`.
    #[must_use]
    pub fn date(field: impl Into<String>, granularity: DateCalendarGranularity) -> Self {
        Self {
            field: field.into(),
            kind: StarTreeDimensionKind::Date as u32,
            date_granularity: Some(granularity as u32),
        }
    }

    /// Returns the typed [`StarTreeDimensionKind`].
    #[must_use]
    pub fn dimension_kind(&self) -> Option<StarTreeDimensionKind> {
        u8::try_from(self.kind)
            .ok()
            .and_then(StarTreeDimensionKind::from_u8)
    }

    /// Returns the typed [`DateCalendarGranularity`] if this is a date dimension.
    #[must_use]
    pub fn calendar_granularity(&self) -> Option<DateCalendarGranularity> {
        self.date_granularity
            .and_then(DateCalendarGranularity::from_u32)
    }
}

/// Protobuf-encoded metric specification inside [`StarTreeHeader`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct StarTreeMetricSpec {
    /// Numeric field name whose values are pre-aggregated.
    #[prost(string, tag = "1")]
    pub field: String,
    /// List of [`StarTreeMetricKind`] discriminants pre-aggregated for this field.
    #[prost(uint32, repeated, tag = "2")]
    pub metrics: Vec<u32>,
}

impl StarTreeMetricSpec {
    /// Creates a metric spec enabling all standard metrics (`count`, `sum`, `min`, `max`, `avg`,
    /// `value_count`) for `field`.
    #[must_use]
    pub fn all_for(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            metrics: vec![
                StarTreeMetricKind::Count as u32,
                StarTreeMetricKind::Sum as u32,
                StarTreeMetricKind::Min as u32,
                StarTreeMetricKind::Max as u32,
                StarTreeMetricKind::Avg as u32,
                StarTreeMetricKind::ValueCount as u32,
            ],
        }
    }

    /// Creates a metric spec with an explicit list of [`StarTreeMetricKind`]s.
    #[must_use]
    pub fn new(field: impl Into<String>, kinds: &[StarTreeMetricKind]) -> Self {
        Self {
            field: field.into(),
            metrics: kinds.iter().map(|k| *k as u32).collect(),
        }
    }

    /// Returns `true` if `kind` is included in this metric spec.
    #[must_use]
    pub fn supports(&self, kind: StarTreeMetricKind) -> bool {
        let target = kind as u32;
        self.metrics.contains(&target)
    }
}

/// Schema-evolving Protobuf header persisted inside `.qseg` Section 11 (`STAR_TREE`)
///.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct StarTreeHeader {
    /// Header schema version (currently `1`).
    #[prost(uint32, tag = "1")]
    pub schema_version: u32,
    /// Logical star-tree name (e.g., `"_star_tree"`).
    #[prost(string, tag = "2")]
    pub name: String,
    /// Maximum documents per leaf node before splitting (default `10_000`).
    #[prost(uint32, tag = "3")]
    pub max_leaf_docs: u32,
    /// Ordered split dimensions.
    #[prost(message, repeated, tag = "4")]
    pub ordered_dimensions: Vec<StarTreeDimensionSpec>,
    /// Pre-aggregated metric field specifications.
    #[prost(message, repeated, tag = "5")]
    pub metrics: Vec<StarTreeMetricSpec>,
    /// Dimension field names for which `STAR(*)` nodes are intentionally omitted.
    #[prost(string, repeated, tag = "6")]
    pub skip_star_node_creation_for_dimensions: Vec<String>,
    /// Total number of 32-byte [`StarTreeNode`] entries.
    #[prost(uint64, tag = "7")]
    pub node_count: u64,
    /// Total number of pre-aggregated star-tree documents (`StarTreeMetrics` length).
    #[prost(uint64, tag = "8")]
    pub agg_doc_count: u64,
    /// Number of raw base segment documents covered by this star-tree.
    #[prost(uint64, tag = "9")]
    pub base_doc_count: u64,
    /// Castagnoli CRC32C checksum over the fixed 60-byte framing header prefix.
    #[prost(uint32, tag = "10")]
    pub header_crc32c: u32,
}

impl StarTreeHeader {
    /// Returns all dimension and metric field names referenced by this star-tree (used for
    /// fail-closed FLS and field-masking checks).
    pub fn referenced_fields(&self) -> impl Iterator<Item = &str> {
        self.ordered_dimensions
            .iter()
            .map(|d| d.field.as_str())
            .chain(self.metrics.iter().map(|m| m.field.as_str()))
    }

    /// Returns the dimension index for `field_name`, if present.
    #[must_use]
    pub fn dimension_index(&self, field_name: &str) -> Option<usize> {
        self.ordered_dimensions
            .iter()
            .position(|d| d.field == field_name)
    }

    /// Returns the metric column index for `field_name`, if present.
    #[must_use]
    pub fn metric_index(&self, field_name: &str) -> Option<usize> {
        self.metrics.iter().position(|m| m.field == field_name)
    }

    /// Returns `true` when `STAR(*)` node creation is skipped for `field_name`.
    #[must_use]
    pub fn skips_star_for(&self, field_name: &str) -> bool {
        self.skip_star_node_creation_for_dimensions
            .iter()
            .any(|s| s == field_name)
    }
}

/// Configuration supplied when building or compacting a Section 11 (`STAR_TREE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StarTreeConfig {
    /// Logical star-tree name (defaults to [`DEFAULT_STAR_TREE_NAME`]).
    pub name: String,
    /// Maximum documents per leaf node before splitting (defaults to `10_000`).
    pub max_leaf_docs: u32,
    /// Ordered split dimensions.
    pub ordered_dimensions: Vec<StarTreeDimensionSpec>,
    /// Pre-aggregated metric field specifications.
    pub metrics: Vec<StarTreeMetricSpec>,
    /// Dimension field names for which `STAR(*)` nodes are omitted.
    pub skip_star_node_creation_for_dimensions: Vec<String>,
}

impl StarTreeConfig {
    /// Creates a new [`StarTreeConfig`] with default name and `max_leaf_docs = 10_000`.
    #[must_use]
    pub fn new(
        ordered_dimensions: Vec<StarTreeDimensionSpec>,
        metrics: Vec<StarTreeMetricSpec>,
    ) -> Self {
        Self {
            name: DEFAULT_STAR_TREE_NAME.to_owned(),
            max_leaf_docs: DEFAULT_STAR_TREE_MAX_LEAF_DOCS,
            ordered_dimensions,
            metrics,
            skip_star_node_creation_for_dimensions: Vec::new(),
        }
    }

    /// Overrides the logical star-tree name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Overrides `max_leaf_docs`.
    #[must_use]
    pub const fn with_max_leaf_docs(mut self, max_leaf_docs: u32) -> Self {
        self.max_leaf_docs = max_leaf_docs;
        self
    }

    /// Marks dimensions whose `STAR(*)` nodes should be skipped.
    #[must_use]
    pub fn with_skip_star_dimensions(mut self, dims: Vec<String>) -> Self {
        self.skip_star_node_creation_for_dimensions = dims;
        self
    }

    /// Validates configuration invariants before building.
    pub fn validate(&self) -> Result<(), StarTreeError> {
        if self.name.is_empty() {
            return Err(StarTreeError::InvalidConfig {
                reason: "star_tree name must not be empty".to_owned(),
            });
        }
        if self.max_leaf_docs == 0 {
            return Err(StarTreeError::InvalidConfig {
                reason: "max_leaf_docs must be >= 1".to_owned(),
            });
        }
        if self.ordered_dimensions.is_empty() {
            return Err(StarTreeError::InvalidConfig {
                reason: "ordered_dimensions must contain at least one dimension".to_owned(),
            });
        }
        if self.ordered_dimensions.len() > usize::from(u16::MAX) {
            return Err(StarTreeError::InvalidConfig {
                reason: "ordered_dimensions exceeds u16::MAX".to_owned(),
            });
        }
        for (i, dim) in self.ordered_dimensions.iter().enumerate() {
            if dim.field.is_empty() {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("dimension {i} has empty field name"),
                });
            }
            let Some(kind) = dim.dimension_kind() else {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("dimension '{}' has unknown kind {}", dim.field, dim.kind),
                });
            };
            if kind == StarTreeDimensionKind::Date && dim.calendar_granularity().is_none() {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!(
                        "date dimension '{}' requires a valid date_granularity",
                        dim.field
                    ),
                });
            }
            if self.ordered_dimensions[..i]
                .iter()
                .any(|prev| prev.field == dim.field)
            {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("duplicate dimension field '{}'", dim.field),
                });
            }
        }
        for (i, metric) in self.metrics.iter().enumerate() {
            if metric.field.is_empty() {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("metric {i} has empty field name"),
                });
            }
            for &raw in &metric.metrics {
                if StarTreeMetricKind::from_u32(raw).is_none() {
                    return Err(StarTreeError::InvalidConfig {
                        reason: format!(
                            "metric '{}' contains unknown metric kind {raw}",
                            metric.field
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Fixed 64-byte framing header written at offset `0` of Section 11 (`STAR_TREE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StarTreeSectionHeader {
    /// Byte length of the encoded [`StarTreeHeader`] Protobuf payload.
    pub header_proto_len: u32,
    /// Number of 32-byte [`StarTreeNode`] entries.
    pub node_count: u32,
    /// Number of pre-aggregated star-tree documents.
    pub agg_doc_count: u32,
    /// Number of ordered dimensions.
    pub dim_count: u16,
    /// Number of metric field entries.
    pub metric_count: u16,
    /// Byte offset where dimension dictionaries start.
    pub dict_offset: u64,
    /// 64B-aligned byte offset where the flat `StarTreeNode` array starts.
    pub nodes_offset: u64,
    /// 64B-aligned byte offset where columnar `StarTreeMetrics` arrays start.
    pub metrics_offset: u64,
    /// Total byte length of the Section 11 payload including trailing `XXH3-64`.
    pub total_len: u64,
    /// Castagnoli CRC32C checksum over bytes `[0..60]`.
    pub header_crc32c: u32,
}

impl StarTreeSectionHeader {
    /// Serializes this framing header into its exact 64-byte Little-Endian representation,
    /// computing `header_crc32c` over bytes `[0..60]`.
    #[must_use]
    pub fn encode(&self) -> ([u8; STAR_TREE_SECTION_HEADER_LEN], u32) {
        let mut out = [0u8; STAR_TREE_SECTION_HEADER_LEN];
        out[0..4].copy_from_slice(&STAR_TREE_MAGIC);
        out[4..6].copy_from_slice(&STAR_TREE_FORMAT_VERSION.to_le_bytes());
        // flags [6..8] = 0
        out[8..12].copy_from_slice(&self.header_proto_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.node_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.agg_doc_count.to_le_bytes());
        out[20..22].copy_from_slice(&self.dim_count.to_le_bytes());
        out[22..24].copy_from_slice(&self.metric_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.dict_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.nodes_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.metrics_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.total_len.to_le_bytes());
        // reserved [56..60] = 0
        let crc = crc32c(&out[..HEADER_CRC_PREFIX_LEN]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        (out, crc)
    }

    /// Parses and validates a 64-byte framing header, verifying magic, version, flags, reserved
    /// bytes, CRC32C, and 64B alignment invariants.
    pub fn decode(bytes: &[u8]) -> Result<Self, StarTreeError> {
        if bytes.len() < STAR_TREE_SECTION_HEADER_LEN + STAR_TREE_TRAILER_LEN {
            return Err(StarTreeError::Truncated {
                expected: STAR_TREE_SECTION_HEADER_LEN + STAR_TREE_TRAILER_LEN,
                available: bytes.len(),
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().expect("4B magic");
        if magic != STAR_TREE_MAGIC {
            return Err(StarTreeError::BadMagic { found: magic });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != STAR_TREE_FORMAT_VERSION {
            return Err(StarTreeError::UnsupportedVersion { version });
        }
        let stored_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if stored_crc != actual_crc {
            return Err(StarTreeError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if flags != 0 || bytes[56..60] != [0u8; 4] {
            return Err(StarTreeError::CorruptSection {
                reason: "non-zero flags or reserved bytes in STAR_TREE header".to_owned(),
            });
        }

        let header_proto_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let node_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let agg_doc_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let dim_count = u16::from_le_bytes([bytes[20], bytes[21]]);
        let metric_count = u16::from_le_bytes([bytes[22], bytes[23]]);
        let dict_offset = u64::from_le_bytes(bytes[24..32].try_into().expect("8B"));
        let nodes_offset = u64::from_le_bytes(bytes[32..40].try_into().expect("8B"));
        let metrics_offset = u64::from_le_bytes(bytes[40..48].try_into().expect("8B"));
        let total_len = u64::from_le_bytes(bytes[48..56].try_into().expect("8B"));

        if total_len as usize != bytes.len() {
            return Err(StarTreeError::CorruptSection {
                reason: format!(
                    "STAR_TREE total_len ({total_len}) != actual section len ({})",
                    bytes.len()
                ),
            });
        }
        if !nodes_offset.is_multiple_of(STAR_TREE_ALIGN as u64)
            || !metrics_offset.is_multiple_of(STAR_TREE_ALIGN as u64)
        {
            return Err(StarTreeError::CorruptSection {
                reason: "STAR_TREE nodes_offset and metrics_offset must be 64B aligned".to_owned(),
            });
        }

        let payload_end = bytes.len() - STAR_TREE_TRAILER_LEN;
        let stored_xxh3 = u64::from_le_bytes(
            bytes[payload_end..]
                .try_into()
                .expect("8B trailing checksum"),
        );
        let actual_xxh3 = xxh3_64(&bytes[..payload_end]);
        if stored_xxh3 != actual_xxh3 {
            return Err(StarTreeError::TrailerChecksumMismatch {
                expected: stored_xxh3,
                actual: actual_xxh3,
            });
        }

        Ok(Self {
            header_proto_len,
            node_count,
            agg_doc_count,
            dim_count,
            metric_count,
            dict_offset,
            nodes_offset,
            metrics_offset,
            total_len,
            header_crc32c: stored_crc,
        })
    }
}

/// Structured errors returned by Section 11 (`STAR_TREE`) build, encode, decode, and query ops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StarTreeError {
    /// Invalid [`StarTreeConfig`] or row input.
    InvalidConfig {
        /// Diagnostic detail.
        reason: String,
    },
    /// Input buffer truncated before section structure completed.
    Truncated {
        /// Expected minimum length in bytes.
        expected: usize,
        /// Actual length available in bytes.
        available: usize,
    },
    /// Section magic did not match [`STAR_TREE_MAGIC`].
    BadMagic {
        /// Observed 4-byte magic prefix.
        found: [u8; 4],
    },
    /// Unsupported binary format version.
    UnsupportedVersion {
        /// Observed version.
        version: u16,
    },
    /// Header CRC32C mismatch over framing bytes `[0..60]`.
    HeaderCrcMismatch {
        /// Stored CRC32C.
        expected: u32,
        /// Computed CRC32C.
        actual: u32,
    },
    /// Trailing `XXH3-64` mismatch over `[0..EOF - 8]`.
    TrailerChecksumMismatch {
        /// Stored `XXH3-64`.
        expected: u64,
        /// Computed `XXH3-64`.
        actual: u64,
    },
    /// Protobuf [`StarTreeHeader`] failed to decode.
    ProtobufDecode {
        /// Decoder error description.
        reason: String,
    },
    /// Structural or bounds corruption detected in Section 11 payload.
    CorruptSection {
        /// Diagnostic detail.
        reason: String,
    },
    /// Section 11 was missing from the `.qseg` bundle.
    MissingSection,
}

impl fmt::Display for StarTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { reason } => write!(f, "invalid STAR_TREE config: {reason}"),
            Self::Truncated {
                expected,
                available,
            } => write!(
                f,
                "truncated STAR_TREE section: expected >= {expected} bytes, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid STAR_TREE magic {found:02x?}"),
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported STAR_TREE format version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "STAR_TREE header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::TrailerChecksumMismatch { expected, actual } => write!(
                f,
                "STAR_TREE XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::ProtobufDecode { reason } => {
                write!(f, "STAR_TREE protobuf header decode failed: {reason}")
            }
            Self::CorruptSection { reason } => write!(f, "corrupt STAR_TREE section: {reason}"),
            Self::MissingSection => f.write_str(".qseg section 'STAR_TREE' is missing"),
        }
    }
}

impl Error for StarTreeError {}

impl From<StarTreeError> for QuorixError {
    fn from(err: StarTreeError) -> Self {
        match err {
            StarTreeError::InvalidConfig { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}
