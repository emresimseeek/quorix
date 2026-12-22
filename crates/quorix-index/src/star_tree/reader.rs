//! Validated reader and O(d log fanout) query evaluator for Section 11 (`STAR_TREE`)
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use prost::Message;

use crate::qseg::{QsegReader, SectionKind};
use crate::star_tree::builder::StarTreeMetricAgg;
use crate::star_tree::format::{
    STAR_NODE_ORD, STAR_TREE_ALIGN, STAR_TREE_NODE_LEN, STAR_TREE_SECTION_HEADER_LEN,
    STAR_TREE_TRAILER_LEN, StarTreeDimensionKind, StarTreeError, StarTreeHeader, StarTreeNode,
    StarTreeSectionHeader,
};

/// Dimension filter predicate evaluated during star-tree traversal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StarTreeDimFilter<'a> {
    /// Exact match on a keyword dimension value.
    KeywordEq(&'a str),
    /// Exact match on a numeric/date dimension value.
    NumericEq(i64),
    /// Inclusive range `[min, max]` on a numeric/date dimension value.
    NumericRange {
        /// Inclusive lower bound (`None` = unbounded).
        min: Option<i64>,
        /// Inclusive upper bound (`None` = unbounded).
        max: Option<i64>,
    },
}

/// Telemetry reported by star-tree query evaluation for verification and benchmarking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StarTreeEvalStats {
    /// Total 32-byte [`StarTreeNode`]s inspected during traversal.
    pub nodes_visited: u64,
    /// Number of `STAR(*)` roll-up nodes followed to skip unconstrained dimensions.
    pub star_nodes_followed: u64,
    /// Number of pre-aggregated `agg_doc_id` rows merged into the final result.
    pub agg_docs_merged: u64,
}

/// Bucket result emitted by [`StarTreeReader::eval_terms`] or
/// [`StarTreeReader::eval_date_histogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct StarTreeTermBucket {
    /// Sorted dictionary ordinal.
    pub ord: u32,
    /// Decoded keyword label.
    pub key: String,
    /// Total raw documents in this bucket.
    pub doc_count: u64,
    /// Optional pre-aggregated metric cell when a metric field was requested.
    pub metric: Option<StarTreeMetricAgg>,
}

/// Date histogram bucket result emitted by [`StarTreeReader::eval_date_histogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct StarTreeDateBucket {
    /// UTC epoch-millisecond bucket start.
    pub key_ms: i64,
    /// Total raw documents in this bucket.
    pub doc_count: u64,
    /// Optional pre-aggregated metric cell when a metric field was requested.
    pub metric: Option<StarTreeMetricAgg>,
}

/// Decoded dimension dictionary slice inside a validated [`StarTreeReader`].
#[derive(Debug, Clone, Copy)]
enum DimDictView<'a> {
    Keyword {
        bytes: &'a [u8],
        entry_count: usize,
        offsets_start: usize,
        blob_start: usize,
        blob_len: usize,
    },
    NumericOrDate {
        bytes: &'a [u8],
        entry_count: usize,
        values_start: usize,
    },
}

impl<'a> DimDictView<'a> {
    fn len(&self) -> usize {
        match *self {
            Self::Keyword { entry_count, .. } | Self::NumericOrDate { entry_count, .. } => {
                entry_count
            }
        }
    }

    fn keyword_at(&self, ord: u32) -> Option<&'a str> {
        let Self::Keyword {
            bytes,
            entry_count,
            offsets_start,
            blob_start,
            blob_len,
        } = *self
        else {
            return None;
        };
        let idx = ord as usize;
        if idx >= entry_count {
            return None;
        }
        let o0 = offsets_start + idx * 4;
        let o1 = o0 + 4;
        let start = u32::from_le_bytes(bytes[o0..o0 + 4].try_into().ok()?) as usize;
        let end = u32::from_le_bytes(bytes[o1..o1 + 4].try_into().ok()?) as usize;
        if start > end || end > blob_len {
            return None;
        }
        std::str::from_utf8(&bytes[blob_start + start..blob_start + end]).ok()
    }

    fn find_keyword(&self, term: &str) -> Option<u32> {
        let Self::Keyword { entry_count, .. } = *self else {
            return None;
        };
        let mut lo = 0usize;
        let mut hi = entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = self.keyword_at(mid as u32)?;
            match val.cmp(term) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    fn i64_at(&self, ord: u32) -> Option<i64> {
        let Self::NumericOrDate {
            bytes,
            entry_count,
            values_start,
        } = *self
        else {
            return None;
        };
        let idx = ord as usize;
        if idx >= entry_count {
            return None;
        }
        let off = values_start + idx * 8;
        Some(i64::from_le_bytes(bytes[off..off + 8].try_into().ok()?))
    }

    fn find_i64(&self, target: i64) -> Option<u32> {
        let Self::NumericOrDate { entry_count, .. } = *self else {
            return None;
        };
        let mut lo = 0usize;
        let mut hi = entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = self.i64_at(mid as u32)?;
            match val.cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    fn lower_bound_i64(&self, target: i64) -> usize {
        let Self::NumericOrDate { entry_count, .. } = *self else {
            return 0;
        };
        let mut lo = 0usize;
        let mut hi = entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.i64_at(mid as u32).is_some_and(|v| v < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn upper_bound_i64(&self, target: i64) -> usize {
        let Self::NumericOrDate { entry_count, .. } = *self else {
            return 0;
        };
        let mut lo = 0usize;
        let mut hi = entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.i64_at(mid as u32).is_some_and(|v| v <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Byte-offset layout of one metric field's 64B-aligned columnar arrays.
#[derive(Debug, Clone, Copy)]
struct MetricColumnOffsets {
    counts: usize,
    sums: usize,
    mins: usize,
    maxs: usize,
}

/// Validated zero-copy reader over a `.qseg` Section 11 (`STAR_TREE`) payload.
#[derive(Debug, Clone)]
pub struct StarTreeReader<'a> {
    bytes: &'a [u8],
    framing: StarTreeSectionHeader,
    header: StarTreeHeader,
    dicts: Vec<DimDictView<'a>>,
    nodes_offset: usize,
    doc_counts_offset: usize,
    metric_offsets: Vec<MetricColumnOffsets>,
}

impl<'a> StarTreeReader<'a> {
    /// Decodes and fully validates a Section 11 (`QST1`) payload including CRC32C and `XXH3-64`
    /// checksums, 64B alignments, protobuf header bounds, dictionaries, nodes, and metrics.
    pub fn open(bytes: &'a [u8]) -> Result<Self, StarTreeError> {
        let framing = StarTreeSectionHeader::decode(bytes)?;
        let payload_end = bytes.len() - STAR_TREE_TRAILER_LEN;

        let proto_start = STAR_TREE_SECTION_HEADER_LEN;
        let proto_end = proto_start
            .checked_add(framing.header_proto_len as usize)
            .ok_or_else(|| StarTreeError::CorruptSection {
                reason: "STAR_TREE header_proto_len overflow".to_owned(),
            })?;
        if proto_end > framing.dict_offset as usize || proto_end > payload_end {
            return Err(StarTreeError::Truncated {
                expected: proto_end,
                available: payload_end,
            });
        }
        let header = StarTreeHeader::decode(&bytes[proto_start..proto_end]).map_err(|err| {
            StarTreeError::ProtobufDecode {
                reason: err.to_string(),
            }
        })?;
        if header.node_count != u64::from(framing.node_count)
            || header.agg_doc_count != u64::from(framing.agg_doc_count)
        {
            return Err(StarTreeError::CorruptSection {
                reason: "STAR_TREE protobuf counts disagree with framing header".to_owned(),
            });
        }
        if header.ordered_dimensions.len() != usize::from(framing.dim_count)
            || header.metrics.len() != usize::from(framing.metric_count)
        {
            return Err(StarTreeError::CorruptSection {
                reason: "STAR_TREE dim/metric count disagrees with framing header".to_owned(),
            });
        }

        // Parse dimension dictionaries.
        let mut cursor = framing.dict_offset as usize;
        let nodes_offset = framing.nodes_offset as usize;
        if cursor > nodes_offset || nodes_offset > payload_end {
            return Err(StarTreeError::CorruptSection {
                reason: "STAR_TREE invalid dict/nodes offsets".to_owned(),
            });
        }

        let mut dicts = Vec::with_capacity(usize::from(framing.dim_count));
        for dim_idx in 0..usize::from(framing.dim_count) {
            if cursor + 8 > nodes_offset {
                return Err(StarTreeError::Truncated {
                    expected: cursor + 8,
                    available: nodes_offset,
                });
            }
            let entry_count =
                u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().expect("4B")) as usize;
            let kind_raw = bytes[cursor + 4];
            let kind = StarTreeDimensionKind::from_u8(kind_raw).ok_or_else(|| {
                StarTreeError::CorruptSection {
                    reason: format!("unknown dimension kind {kind_raw} at dim {dim_idx}"),
                }
            })?;
            cursor += 8;

            match kind {
                StarTreeDimensionKind::Keyword => {
                    let offsets_bytes = (entry_count + 1) * 4;
                    if cursor + offsets_bytes + 4 > nodes_offset {
                        return Err(StarTreeError::Truncated {
                            expected: cursor + offsets_bytes + 4,
                            available: nodes_offset,
                        });
                    }
                    let offsets_start = cursor;
                    cursor += offsets_bytes;
                    let blob_len =
                        u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().expect("4B"))
                            as usize;
                    cursor += 4;
                    if cursor + blob_len > nodes_offset {
                        return Err(StarTreeError::Truncated {
                            expected: cursor + blob_len,
                            available: nodes_offset,
                        });
                    }
                    let blob_start = cursor;
                    cursor += blob_len;
                    dicts.push(DimDictView::Keyword {
                        bytes,
                        entry_count,
                        offsets_start,
                        blob_start,
                        blob_len,
                    });
                }
                StarTreeDimensionKind::Numeric | StarTreeDimensionKind::Date => {
                    let vals_bytes = entry_count * 8;
                    if cursor + vals_bytes > nodes_offset {
                        return Err(StarTreeError::Truncated {
                            expected: cursor + vals_bytes,
                            available: nodes_offset,
                        });
                    }
                    let values_start = cursor;
                    cursor += vals_bytes;
                    dicts.push(DimDictView::NumericOrDate {
                        bytes,
                        entry_count,
                        values_start,
                    });
                }
            }
        }

        // Validate flat 32-byte StarTreeNode array bounds.
        let metrics_offset = framing.metrics_offset as usize;
        let nodes_bytes_len = (framing.node_count as usize)
            .checked_mul(STAR_TREE_NODE_LEN)
            .ok_or_else(|| StarTreeError::CorruptSection {
                reason: "STAR_TREE node byte length overflow".to_owned(),
            })?;
        let nodes_end = nodes_offset.checked_add(nodes_bytes_len).ok_or_else(|| {
            StarTreeError::CorruptSection {
                reason: "STAR_TREE nodes_end overflow".to_owned(),
            }
        })?;
        if nodes_end > metrics_offset || metrics_offset > payload_end {
            return Err(StarTreeError::CorruptSection {
                reason: "STAR_TREE node array exceeds metrics_offset".to_owned(),
            });
        }

        // Validate 64B-aligned columnar StarTreeMetrics layout.
        let col_raw_bytes = (framing.agg_doc_count as usize)
            .checked_mul(8)
            .ok_or_else(|| StarTreeError::CorruptSection {
                reason: "STAR_TREE metric column size overflow".to_owned(),
            })?;
        let col_stride = col_raw_bytes.next_multiple_of(STAR_TREE_ALIGN);
        let doc_counts_offset = metrics_offset;
        let mut m_cursor = doc_counts_offset.checked_add(col_stride).ok_or_else(|| {
            StarTreeError::CorruptSection {
                reason: "STAR_TREE metrics cursor overflow".to_owned(),
            }
        })?;

        let mut metric_offsets = Vec::with_capacity(usize::from(framing.metric_count));
        for _ in 0..usize::from(framing.metric_count) {
            let counts = m_cursor;
            let sums = counts + col_stride;
            let mins = sums + col_stride;
            let maxs = mins + col_stride;
            m_cursor =
                maxs.checked_add(col_stride)
                    .ok_or_else(|| StarTreeError::CorruptSection {
                        reason: "STAR_TREE metric column offset overflow".to_owned(),
                    })?;
            metric_offsets.push(MetricColumnOffsets {
                counts,
                sums,
                mins,
                maxs,
            });
        }
        if m_cursor > payload_end {
            return Err(StarTreeError::Truncated {
                expected: m_cursor + STAR_TREE_TRAILER_LEN,
                available: bytes.len(),
            });
        }

        Ok(Self {
            bytes,
            framing,
            header,
            dicts,
            nodes_offset,
            doc_counts_offset,
            metric_offsets,
        })
    }

    /// Opens Section 11 (`STAR_TREE`) from a validated [`QsegReader`].
    pub fn open_from_qseg(qseg: &'a QsegReader) -> Result<Self, StarTreeError> {
        let payload = qseg
            .section_bytes(SectionKind::StarTree)
            .ok_or(StarTreeError::MissingSection)?;
        Self::open(payload)
    }

    /// Returns the decoded [`StarTreeHeader`].
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &StarTreeHeader {
        &self.header
    }

    /// Returns the fixed 64-byte [`StarTreeSectionHeader`].
    #[inline]
    #[must_use]
    pub const fn framing(&self) -> StarTreeSectionHeader {
        self.framing
    }

    /// Returns the byte offset of the `StarTreeNode` array within the section payload.
    #[inline]
    #[must_use]
    pub const fn nodes_offset(&self) -> usize {
        self.nodes_offset
    }

    /// Returns the byte offset of the columnar `StarTreeMetrics` arrays within the section payload.
    #[inline]
    #[must_use]
    pub const fn metrics_offset(&self) -> usize {
        self.doc_counts_offset
    }

    /// Returns the total number of 32-byte [`StarTreeNode`] entries.
    #[inline]
    #[must_use]
    pub const fn node_count(&self) -> u32 {
        self.framing.node_count
    }

    /// Returns the total number of pre-aggregated star-tree documents.
    #[inline]
    #[must_use]
    pub const fn agg_doc_count(&self) -> u32 {
        self.framing.agg_doc_count
    }

    /// Reads the `idx`-th 32-byte [`StarTreeNode`].
    #[inline]
    #[must_use]
    pub fn node_at(&self, idx: u32) -> Option<StarTreeNode> {
        if idx >= self.framing.node_count {
            return None;
        }
        let off = self.nodes_offset + (idx as usize) * STAR_TREE_NODE_LEN;
        let raw: &[u8; STAR_TREE_NODE_LEN] =
            self.bytes[off..off + STAR_TREE_NODE_LEN].try_into().ok()?;
        Some(StarTreeNode::from_le_bytes(raw))
    }

    /// Returns the pre-aggregated raw document count for `agg_doc_id`.
    #[inline]
    #[must_use]
    pub fn doc_count_for(&self, agg_doc_id: u32) -> u64 {
        let off = self.doc_counts_offset + (agg_doc_id as usize) * 8;
        u64::from_le_bytes(self.bytes[off..off + 8].try_into().expect("8B u64"))
    }

    /// Returns the pre-aggregated [`StarTreeMetricAgg`] for `(metric_idx, agg_doc_id)`.
    #[inline]
    #[must_use]
    pub fn metric_for(&self, metric_idx: usize, agg_doc_id: u32) -> StarTreeMetricAgg {
        let cols = &self.metric_offsets[metric_idx];
        let delta = (agg_doc_id as usize) * 8;
        let count = u64::from_le_bytes(
            self.bytes[cols.counts + delta..cols.counts + delta + 8]
                .try_into()
                .expect("8B u64"),
        );
        let sum = f64::from_le_bytes(
            self.bytes[cols.sums + delta..cols.sums + delta + 8]
                .try_into()
                .expect("8B f64"),
        );
        let min = f64::from_le_bytes(
            self.bytes[cols.mins + delta..cols.mins + delta + 8]
                .try_into()
                .expect("8B f64"),
        );
        let max = f64::from_le_bytes(
            self.bytes[cols.maxs + delta..cols.maxs + delta + 8]
                .try_into()
                .expect("8B f64"),
        );
        StarTreeMetricAgg {
            count,
            sum,
            min,
            max,
        }
    }

    /// Looks up the dictionary ordinal for a keyword value on `dim_idx`.
    #[must_use]
    pub fn lookup_keyword_ord(&self, dim_idx: usize, term: &str) -> Option<u32> {
        self.dicts.get(dim_idx)?.find_keyword(term)
    }

    /// Looks up the dictionary ordinal for a numeric/date value on `dim_idx`.
    #[must_use]
    pub fn lookup_i64_ord(&self, dim_idx: usize, val: i64) -> Option<u32> {
        self.dicts.get(dim_idx)?.find_i64(val)
    }

    /// Evaluates a metric aggregation (with optional dimension equality/range filters).
    ///
    /// Returns `(total_doc_count, metric_agg, eval_stats)`. When `metric_field` is `None`,
    /// `metric_agg` is [`StarTreeMetricAgg::EMPTY`] and only `total_doc_count` is accumulated.
    ///
    /// With no filters, reads the root node's `agg_doc_id` in **O(1)**.
    /// With filters, traverses matching children using binary search on `dimension_ord` and
    /// follows `STAR(*)` nodes whenever an intermediate dimension is unconstrained.
    pub fn eval_metric(
        &self,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(u64, StarTreeMetricAgg, StarTreeEvalStats), StarTreeError> {
        let mut stats = StarTreeEvalStats::default();
        if self.framing.node_count == 0 {
            return Ok((0, StarTreeMetricAgg::EMPTY, stats));
        }

        let metric_idx = match metric_field {
            Some(field) => Some(self.header.metric_index(field).ok_or_else(|| {
                StarTreeError::InvalidConfig {
                    reason: format!("metric field '{field}' not present in STAR_TREE"),
                }
            })?),
            None => None,
        };

        // Resolve filter ordinal bounds per dimension index.
        let num_dims = self.dicts.len();
        let mut resolved: Vec<Option<OrdRange>> = vec![None; num_dims];
        let mut max_constrained_dim: Option<usize> = None;
        for (dim_idx, filter) in filters {
            if *dim_idx >= num_dims {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("dimension index {dim_idx} out of bounds"),
                });
            }
            let Some(range) = self.resolve_filter(*dim_idx, filter) else {
                // Disjoint filter value: zero matching docs.
                return Ok((0, StarTreeMetricAgg::EMPTY, stats));
            };
            resolved[*dim_idx] = Some(range);
            max_constrained_dim = Some(max_constrained_dim.map_or(*dim_idx, |m| m.max(*dim_idx)));
        }

        // O(1) global fast-path when no dimension filters are present.
        let Some(stop_dim) = max_constrained_dim else {
            let root = self.node_at(0).expect("node_count > 0");
            stats.nodes_visited = 1;
            stats.agg_docs_merged = 1;
            let docs = self.doc_count_for(root.agg_doc_id);
            let agg = metric_idx.map_or(StarTreeMetricAgg::EMPTY, |m| {
                self.metric_for(m, root.agg_doc_id)
            });
            return Ok((docs, agg, stats));
        };

        let mut total_docs = 0u64;
        let mut total_agg = StarTreeMetricAgg::EMPTY;
        self.traverse_metric(
            0,
            0,
            stop_dim,
            &resolved,
            metric_idx,
            &mut total_docs,
            &mut total_agg,
            &mut stats,
        );
        Ok((total_docs, total_agg, stats))
    }

    /// Evaluates a `terms` aggregation on a keyword dimension (with optional dimension filters).
    pub fn eval_terms(
        &self,
        group_dim_field: &str,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(Vec<StarTreeTermBucket>, StarTreeEvalStats), StarTreeError> {
        let group_dim_idx = self
            .header
            .dimension_index(group_dim_field)
            .ok_or_else(|| StarTreeError::InvalidConfig {
                reason: format!("dimension '{group_dim_field}' not present in STAR_TREE"),
            })?;
        let metric_idx = match metric_field {
            Some(field) => Some(self.header.metric_index(field).ok_or_else(|| {
                StarTreeError::InvalidConfig {
                    reason: format!("metric field '{field}' not present in STAR_TREE"),
                }
            })?),
            None => None,
        };
        let dict_len = self.dicts[group_dim_idx].len();
        let (doc_counts, metric_aggs, stats) =
            self.eval_group_by_dim(group_dim_idx, metric_idx, filters)?;

        let mut buckets = Vec::new();
        for ord in 0..dict_len {
            let docs = doc_counts[ord];
            if docs == 0 {
                continue;
            }
            let key = self.dicts[group_dim_idx]
                .keyword_at(ord as u32)
                .unwrap_or_default()
                .to_owned();
            let metric = metric_idx.map(|_| metric_aggs[ord]);
            buckets.push(StarTreeTermBucket {
                ord: ord as u32,
                key,
                doc_count: docs,
                metric,
            });
        }
        Ok((buckets, stats))
    }

    /// Evaluates a `date_histogram` aggregation on a date dimension whose calendar granularity
    /// matches the query interval.
    pub fn eval_date_histogram(
        &self,
        date_dim_field: &str,
        metric_field: Option<&str>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(Vec<StarTreeDateBucket>, StarTreeEvalStats), StarTreeError> {
        let group_dim_idx = self.header.dimension_index(date_dim_field).ok_or_else(|| {
            StarTreeError::InvalidConfig {
                reason: format!("date dimension '{date_dim_field}' not present in STAR_TREE"),
            }
        })?;
        if self.header.ordered_dimensions[group_dim_idx].dimension_kind()
            != Some(StarTreeDimensionKind::Date)
        {
            return Err(StarTreeError::InvalidConfig {
                reason: format!("dimension '{date_dim_field}' is not a date dimension"),
            });
        }
        let metric_idx = match metric_field {
            Some(field) => Some(self.header.metric_index(field).ok_or_else(|| {
                StarTreeError::InvalidConfig {
                    reason: format!("metric field '{field}' not present in STAR_TREE"),
                }
            })?),
            None => None,
        };
        let dict_len = self.dicts[group_dim_idx].len();
        let (doc_counts, metric_aggs, stats) =
            self.eval_group_by_dim(group_dim_idx, metric_idx, filters)?;

        let mut buckets = Vec::new();
        for ord in 0..dict_len {
            let docs = doc_counts[ord];
            if docs == 0 {
                continue;
            }
            let key_ms = self.dicts[group_dim_idx]
                .i64_at(ord as u32)
                .expect("valid date dict ord");
            let metric = metric_idx.map(|_| metric_aggs[ord]);
            buckets.push(StarTreeDateBucket {
                key_ms,
                doc_count: docs,
                metric,
            });
        }
        Ok((buckets, stats))
    }

    fn eval_group_by_dim(
        &self,
        group_dim_idx: usize,
        metric_idx: Option<usize>,
        filters: &[(usize, StarTreeDimFilter<'_>)],
    ) -> Result<(Vec<u64>, Vec<StarTreeMetricAgg>, StarTreeEvalStats), StarTreeError> {
        let mut stats = StarTreeEvalStats::default();
        let dict_len = self.dicts[group_dim_idx].len();
        let mut doc_counts = vec![0u64; dict_len];
        let mut metric_aggs = if metric_idx.is_some() {
            vec![StarTreeMetricAgg::EMPTY; dict_len]
        } else {
            Vec::new()
        };

        if self.framing.node_count == 0 {
            return Ok((doc_counts, metric_aggs, stats));
        }

        let num_dims = self.dicts.len();
        let mut resolved: Vec<Option<OrdRange>> = vec![None; num_dims];
        let mut max_constrained_dim = group_dim_idx;
        for (dim_idx, filter) in filters {
            if *dim_idx >= num_dims {
                return Err(StarTreeError::InvalidConfig {
                    reason: format!("dimension index {dim_idx} out of bounds"),
                });
            }
            let Some(range) = self.resolve_filter(*dim_idx, filter) else {
                return Ok((doc_counts, metric_aggs, stats));
            };
            resolved[*dim_idx] = Some(range);
            max_constrained_dim = max_constrained_dim.max(*dim_idx);
        }

        self.traverse_group_by(
            0,
            0,
            group_dim_idx,
            max_constrained_dim,
            None,
            &resolved,
            metric_idx,
            &mut doc_counts,
            &mut metric_aggs,
            &mut stats,
        );
        Ok((doc_counts, metric_aggs, stats))
    }

    fn resolve_filter(&self, dim_idx: usize, filter: &StarTreeDimFilter<'_>) -> Option<OrdRange> {
        let dict = &self.dicts[dim_idx];
        match filter {
            StarTreeDimFilter::KeywordEq(s) => {
                let ord = dict.find_keyword(s)?;
                Some(OrdRange {
                    lo_ord: ord,
                    hi_ord_incl: ord,
                })
            }
            StarTreeDimFilter::NumericEq(v) => {
                let ord = dict.find_i64(*v)?;
                Some(OrdRange {
                    lo_ord: ord,
                    hi_ord_incl: ord,
                })
            }
            StarTreeDimFilter::NumericRange { min, max } => {
                if dict.len() == 0 {
                    return None;
                }
                let lo = min.map_or(0, |v| dict.lower_bound_i64(v));
                let hi_excl = max.map_or(dict.len(), |v| dict.upper_bound_i64(v));
                if lo >= hi_excl {
                    return None;
                }
                Some(OrdRange {
                    lo_ord: lo as u32,
                    hi_ord_incl: (hi_excl - 1) as u32,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_metric(
        &self,
        node_idx: u32,
        dim_idx: usize,
        stop_dim: usize,
        resolved: &[Option<OrdRange>],
        metric_idx: Option<usize>,
        total_docs: &mut u64,
        total_agg: &mut StarTreeMetricAgg,
        stats: &mut StarTreeEvalStats,
    ) {
        let Some(node) = self.node_at(node_idx) else {
            return;
        };
        stats.nodes_visited += 1;

        if !node.has_children() {
            return;
        }
        let first = node.first_child_idx;
        let last = node.last_child_idx;
        let star_child = self.node_at(last).filter(|n| n.is_star()).map(|_| last);
        let real_last = if star_child.is_some() {
            last.saturating_sub(1)
        } else {
            last
        };

        if let Some(range) = resolved[dim_idx] {
            let lo_idx = self.binary_search_child_lo(first, real_last, range.lo_ord);
            for c_idx in lo_idx..=real_last {
                let Some(child) = self.node_at(c_idx) else {
                    break;
                };
                if child.dimension_ord > range.hi_ord_incl {
                    break;
                }
                if dim_idx == stop_dim {
                    stats.nodes_visited += 1;
                    stats.agg_docs_merged += 1;
                    *total_docs += self.doc_count_for(child.agg_doc_id);
                    if let Some(m) = metric_idx {
                        total_agg.merge(&self.metric_for(m, child.agg_doc_id));
                    }
                } else {
                    self.traverse_metric(
                        c_idx,
                        dim_idx + 1,
                        stop_dim,
                        resolved,
                        metric_idx,
                        total_docs,
                        total_agg,
                        stats,
                    );
                }
            }
        } else if let Some(s_idx) = star_child {
            stats.star_nodes_followed += 1;
            self.traverse_metric(
                s_idx,
                dim_idx + 1,
                stop_dim,
                resolved,
                metric_idx,
                total_docs,
                total_agg,
                stats,
            );
        } else {
            // No STAR(*) node exists for this skipped dimension; fan out over all real children.
            for c_idx in first..=real_last {
                self.traverse_metric(
                    c_idx,
                    dim_idx + 1,
                    stop_dim,
                    resolved,
                    metric_idx,
                    total_docs,
                    total_agg,
                    stats,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_group_by(
        &self,
        node_idx: u32,
        dim_idx: usize,
        group_dim_idx: usize,
        max_constrained_dim: usize,
        active_group_ord: Option<u32>,
        resolved: &[Option<OrdRange>],
        metric_idx: Option<usize>,
        doc_counts: &mut [u64],
        metric_aggs: &mut [StarTreeMetricAgg],
        stats: &mut StarTreeEvalStats,
    ) {
        let Some(node) = self.node_at(node_idx) else {
            return;
        };
        stats.nodes_visited += 1;
        if !node.has_children() {
            return;
        }
        let first = node.first_child_idx;
        let last = node.last_child_idx;
        let star_child = self.node_at(last).filter(|n| n.is_star()).map(|_| last);
        let real_last = if star_child.is_some() {
            last.saturating_sub(1)
        } else {
            last
        };

        if dim_idx == group_dim_idx {
            // We must visit real children (never STAR(*)) to split by group_dim_idx.
            let (lo_idx, hi_ord) = if let Some(range) = resolved[dim_idx] {
                (
                    self.binary_search_child_lo(first, real_last, range.lo_ord),
                    range.hi_ord_incl,
                )
            } else {
                (first, STAR_NODE_ORD - 1)
            };
            for c_idx in lo_idx..=real_last {
                let Some(child) = self.node_at(c_idx) else {
                    break;
                };
                if child.dimension_ord > hi_ord {
                    break;
                }
                let ord = child.dimension_ord;
                if dim_idx == max_constrained_dim {
                    stats.nodes_visited += 1;
                    stats.agg_docs_merged += 1;
                    doc_counts[ord as usize] += self.doc_count_for(child.agg_doc_id);
                    if let Some(m) = metric_idx {
                        metric_aggs[ord as usize].merge(&self.metric_for(m, child.agg_doc_id));
                    }
                } else {
                    self.traverse_group_by(
                        c_idx,
                        dim_idx + 1,
                        group_dim_idx,
                        max_constrained_dim,
                        Some(ord),
                        resolved,
                        metric_idx,
                        doc_counts,
                        metric_aggs,
                        stats,
                    );
                }
            }
        } else if let Some(range) = resolved[dim_idx] {
            let lo_idx = self.binary_search_child_lo(first, real_last, range.lo_ord);
            for c_idx in lo_idx..=real_last {
                let Some(child) = self.node_at(c_idx) else {
                    break;
                };
                if child.dimension_ord > range.hi_ord_incl {
                    break;
                }
                if dim_idx == max_constrained_dim {
                    let g_ord = active_group_ord.expect("group_dim_idx < max_constrained_dim");
                    stats.nodes_visited += 1;
                    stats.agg_docs_merged += 1;
                    doc_counts[g_ord as usize] += self.doc_count_for(child.agg_doc_id);
                    if let Some(m) = metric_idx {
                        metric_aggs[g_ord as usize].merge(&self.metric_for(m, child.agg_doc_id));
                    }
                } else {
                    self.traverse_group_by(
                        c_idx,
                        dim_idx + 1,
                        group_dim_idx,
                        max_constrained_dim,
                        active_group_ord,
                        resolved,
                        metric_idx,
                        doc_counts,
                        metric_aggs,
                        stats,
                    );
                }
            }
        } else if let Some(s_idx) = star_child {
            stats.star_nodes_followed += 1;
            self.traverse_group_by(
                s_idx,
                dim_idx + 1,
                group_dim_idx,
                max_constrained_dim,
                active_group_ord,
                resolved,
                metric_idx,
                doc_counts,
                metric_aggs,
                stats,
            );
        } else {
            for c_idx in first..=real_last {
                self.traverse_group_by(
                    c_idx,
                    dim_idx + 1,
                    group_dim_idx,
                    max_constrained_dim,
                    active_group_ord,
                    resolved,
                    metric_idx,
                    doc_counts,
                    metric_aggs,
                    stats,
                );
            }
        }
    }

    fn binary_search_child_lo(&self, first: u32, last: u32, target_ord: u32) -> u32 {
        let mut lo = first;
        let mut hi = last.saturating_add(1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let ord = self.node_at(mid).map_or(STAR_NODE_ORD, |n| n.dimension_ord);
            if ord < target_ord {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[derive(Debug, Clone, Copy)]
struct OrdRange {
    lo_ord: u32,
    hi_ord_incl: u32,
}
