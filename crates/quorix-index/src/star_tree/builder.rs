//! Section 11 (`STAR_TREE`) builder producing 32-byte `StarTreeNode`s and 64B-aligned columnar
//! `StarTreeMetrics`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use prost::Message;
use std::collections::HashMap;
use xxhash_rust::xxh3::xxh3_64;

use crate::qseg::{QsegWriter, SectionKind};
use crate::star_tree::format::{
    STAR_NODE_ORD, STAR_TREE_ALIGN, STAR_TREE_FORMAT_VERSION, STAR_TREE_NODE_DEFAULT,
    STAR_TREE_NODE_LEAF, STAR_TREE_NODE_LEN, STAR_TREE_NODE_STAR, STAR_TREE_NONE_IDX,
    STAR_TREE_SECTION_HEADER_LEN, STAR_TREE_TRAILER_LEN, StarTreeConfig, StarTreeDimensionKind,
    StarTreeError, StarTreeHeader, StarTreeNode, StarTreeSectionHeader,
};

/// Single dimension value supplied to [`StarTreeBuilder::push_row`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StarTreeDimValue {
    /// Keyword/string dimension value.
    Keyword(String),
    /// Numeric (`i64`) dimension value.
    Numeric(i64),
    /// UTC epoch-millisecond date dimension value (floored automatically to configured granularity).
    Date(i64),
}

/// Borrowed dimension value for zero-allocation hot-path ingestion (`push_row_borrowed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StarTreeDimValueRef<'a> {
    /// Borrowed keyword/string dimension value.
    Keyword(&'a str),
    /// Numeric (`i64`) dimension value.
    Numeric(i64),
    /// UTC epoch-millisecond date dimension value (floored automatically to configured granularity).
    Date(i64),
}

/// Pre-aggregated metric accumulator cell for a single `(agg_doc_id, metric_idx)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarTreeMetricAgg {
    /// Non-null value count.
    pub count: u64,
    /// Sum of values.
    pub sum: f64,
    /// Minimum value (`f64::INFINITY` when `count == 0`).
    pub min: f64,
    /// Maximum value (`f64::NEG_INFINITY` when `count == 0`).
    pub max: f64,
}

impl Default for StarTreeMetricAgg {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl StarTreeMetricAgg {
    /// Identity accumulator with zero observations.
    pub const EMPTY: Self = Self {
        count: 0,
        sum: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    /// Observes one numeric value.
    #[inline]
    pub fn push(&mut self, value: f64) {
        self.count += 1;
        self.sum += value;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
    }

    /// Merges another pre-aggregated cell into `self`.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        self.count += other.count;
        self.sum += other.sum;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Average value (`None` when `count == 0`).
    #[inline]
    #[must_use]
    pub fn avg(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / (self.count as f64))
    }
}

/// 64-byte-aligned columnar metrics storage emitted by [`StarTreeBuilder`].
///
/// Each column (`doc_counts` and per-metric `counts`/`sums`/`mins`/`maxs`) is written into
/// Section 11 starting at a 64-byte aligned offset.
#[derive(Debug, Clone, PartialEq)]
pub struct StarTreeMetrics {
    /// Number of pre-aggregated star-tree documents.
    pub agg_doc_count: usize,
    /// Number of configured metric fields.
    pub metric_count: usize,
    /// Total raw document count per `agg_doc_id`.
    pub doc_counts: Vec<u64>,
    /// Per-metric non-null counts (`metric_idx -> agg_doc_id -> count`).
    pub counts: Vec<Vec<u64>>,
    /// Per-metric sums (`metric_idx -> agg_doc_id -> sum`).
    pub sums: Vec<Vec<f64>>,
    /// Per-metric minimums (`metric_idx -> agg_doc_id -> min`).
    pub mins: Vec<Vec<f64>>,
    /// Per-metric maximums (`metric_idx -> agg_doc_id -> max`).
    pub maxs: Vec<Vec<f64>>,
}

impl StarTreeMetrics {
    fn new(metric_count: usize) -> Self {
        Self {
            agg_doc_count: 0,
            metric_count,
            doc_counts: Vec::new(),
            counts: (0..metric_count).map(|_| Vec::new()).collect(),
            sums: (0..metric_count).map(|_| Vec::new()).collect(),
            mins: (0..metric_count).map(|_| Vec::new()).collect(),
            maxs: (0..metric_count).map(|_| Vec::new()).collect(),
        }
    }

    fn push_agg_doc(&mut self, doc_count: u64, metric_aggs: &[StarTreeMetricAgg]) -> u32 {
        let agg_doc_id = self.agg_doc_count as u32;
        self.doc_counts.push(doc_count);
        for (m_idx, agg) in metric_aggs.iter().enumerate() {
            self.counts[m_idx].push(agg.count);
            self.sums[m_idx].push(agg.sum);
            self.mins[m_idx].push(agg.min);
            self.maxs[m_idx].push(agg.max);
        }
        self.agg_doc_count += 1;
        agg_doc_id
    }
}

/// Dimension dictionary built during flush/compaction (sorted ascending for ordinal binary search).
#[derive(Debug, Clone)]
enum DimDictBuilder {
    Keyword {
        map: HashMap<String, u32>,
        values: Vec<String>,
    },
    NumericOrDate {
        map: HashMap<i64, u32>,
        values: Vec<i64>,
    },
}

impl DimDictBuilder {
    fn for_kind(kind: StarTreeDimensionKind) -> Self {
        match kind {
            StarTreeDimensionKind::Keyword => Self::Keyword {
                map: HashMap::new(),
                values: Vec::new(),
            },
            StarTreeDimensionKind::Numeric | StarTreeDimensionKind::Date => Self::NumericOrDate {
                map: HashMap::new(),
                values: Vec::new(),
            },
        }
    }

    #[inline]
    fn intern_str(&mut self, s: &str) -> Result<u32, StarTreeError> {
        let Self::Keyword { map, values } = self else {
            return Err(StarTreeError::InvalidConfig {
                reason: "expected keyword dimension value".to_owned(),
            });
        };
        if let Some(&id) = map.get(s) {
            return Ok(id);
        }
        let id = u32::try_from(values.len()).map_err(|_| StarTreeError::InvalidConfig {
            reason: "keyword dimension cardinality exceeded u32::MAX".to_owned(),
        })?;
        let owned = s.to_owned();
        values.push(owned.clone());
        map.insert(owned, id);
        Ok(id)
    }

    #[inline]
    fn intern_i64(&mut self, v: i64) -> Result<u32, StarTreeError> {
        let Self::NumericOrDate { map, values } = self else {
            return Err(StarTreeError::InvalidConfig {
                reason: "expected numeric/date dimension value".to_owned(),
            });
        };
        if let Some(&id) = map.get(&v) {
            return Ok(id);
        }
        let id = u32::try_from(values.len()).map_err(|_| StarTreeError::InvalidConfig {
            reason: "numeric/date dimension cardinality exceeded u32::MAX".to_owned(),
        })?;
        values.push(v);
        map.insert(v, id);
        Ok(id)
    }

    /// Sorts dictionary values ascending and returns `old_temp_id -> sorted_ord`.
    fn finalize_sorted(&mut self) -> (SortedDict, Vec<u32>) {
        match self {
            Self::Keyword { values, .. } => {
                let mut order: Vec<u32> = (0..values.len() as u32).collect();
                order.sort_unstable_by(|&a, &b| values[a as usize].cmp(&values[b as usize]));
                let mut remap = vec![0u32; values.len()];
                let mut sorted = Vec::with_capacity(values.len());
                for (new_ord, &old_id) in order.iter().enumerate() {
                    remap[old_id as usize] = new_ord as u32;
                    sorted.push(std::mem::take(&mut values[old_id as usize]));
                }
                (SortedDict::Keyword(sorted), remap)
            }
            Self::NumericOrDate { values, .. } => {
                let mut order: Vec<u32> = (0..values.len() as u32).collect();
                order.sort_unstable_by_key(|&idx| values[idx as usize]);
                let mut remap = vec![0u32; values.len()];
                let mut sorted = Vec::with_capacity(values.len());
                for (new_ord, &old_id) in order.iter().enumerate() {
                    remap[old_id as usize] = new_ord as u32;
                    sorted.push(values[old_id as usize]);
                }
                (SortedDict::NumericOrDate(sorted), remap)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum SortedDict {
    Keyword(Vec<String>),
    NumericOrDate(Vec<i64>),
}

/// Aggregated tuple entry stored in the builder hash map during streaming ingestion.
struct TupleEntry {
    doc_count: u64,
    metrics: Vec<StarTreeMetricAgg>,
}

/// Artifact returned by [`StarTreeBuilder::finish`].
#[derive(Debug, Clone)]
pub struct StarTreeBuildOutput {
    /// Protobuf [`StarTreeHeader`] describing the built tree.
    pub header: StarTreeHeader,
    /// Flat 32-byte node array.
    pub nodes: Vec<StarTreeNode>,
    /// 64B-aligned columnar pre-aggregated metrics.
    pub metrics: StarTreeMetrics,
    /// Complete encoded Section 11 binary payload (header + proto + dicts + nodes + metrics + XXH3-64).
    pub section_bytes: Vec<u8>,
}

impl StarTreeBuildOutput {
    /// Attaches the encoded Section 11 (`STAR_TREE`) payload to `qseg_writer`.
    pub fn write_to_qseg(&self, qseg_writer: &mut QsegWriter) -> Result<(), StarTreeError> {
        qseg_writer
            .add_section(SectionKind::StarTree, self.section_bytes.clone())
            .map(|_| ())
            .map_err(|err| StarTreeError::InvalidConfig {
                reason: err.to_string(),
            })
    }
}

/// Streaming builder constructing a Section 11 (`STAR_TREE`) from raw document rows.
///
/// Pre-aggregates identical dimension tuples on the fly using a hash table, sorts each dimension
/// dictionary lexicographically/numerically, and emits a flat array of 32-byte
/// [`StarTreeNode`]s with O(1) `STAR(*)` roll-up nodes and 64B-aligned columnar
/// [`StarTreeMetrics`].
pub struct StarTreeBuilder {
    config: StarTreeConfig,
    dim_kinds: Vec<StarTreeDimensionKind>,
    dim_granularities: Vec<Option<crate::star_tree::format::DateCalendarGranularity>>,
    skip_star: Vec<bool>,
    dicts: Vec<DimDictBuilder>,
    tuples: HashMap<Box<[u32]>, TupleEntry>,
    scratch_key: Vec<u32>,
    base_doc_count: u64,
}

impl StarTreeBuilder {
    /// Creates a new [`StarTreeBuilder`] after validating `config`.
    pub fn new(config: StarTreeConfig) -> Result<Self, StarTreeError> {
        config.validate()?;
        let dim_kinds: Vec<_> = config
            .ordered_dimensions
            .iter()
            .map(|d| d.dimension_kind().expect("validated dim kind"))
            .collect();
        let dim_granularities: Vec<_> = config
            .ordered_dimensions
            .iter()
            .map(|d| d.calendar_granularity())
            .collect();
        let skip_star: Vec<_> = config
            .ordered_dimensions
            .iter()
            .map(|d| {
                config
                    .skip_star_node_creation_for_dimensions
                    .iter()
                    .any(|s| s == &d.field)
            })
            .collect();
        let dicts = dim_kinds
            .iter()
            .map(|&k| DimDictBuilder::for_kind(k))
            .collect();
        let num_dims = dim_kinds.len();
        Ok(Self {
            config,
            dim_kinds,
            dim_granularities,
            skip_star,
            dicts,
            tuples: HashMap::new(),
            scratch_key: vec![0u32; num_dims],
            base_doc_count: 0,
        })
    }

    /// Returns the number of raw documents ingested so far.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u64 {
        self.base_doc_count
    }

    /// Returns the number of distinct dimension tuples accumulated so far.
    #[inline]
    #[must_use]
    pub fn unique_tuple_count(&self) -> usize {
        self.tuples.len()
    }

    /// Ingests one row with owned dimension values.
    pub fn push_row(
        &mut self,
        dims: &[StarTreeDimValue],
        metrics: &[Option<f64>],
    ) -> Result<(), StarTreeError> {
        if dims.len() != self.dim_kinds.len() {
            return Err(StarTreeError::InvalidConfig {
                reason: format!(
                    "expected {} dimension values, got {}",
                    self.dim_kinds.len(),
                    dims.len()
                ),
            });
        }
        if metrics.len() != self.config.metrics.len() {
            return Err(StarTreeError::InvalidConfig {
                reason: format!(
                    "expected {} metric values, got {}",
                    self.config.metrics.len(),
                    metrics.len()
                ),
            });
        }
        for (d_idx, dim) in dims.iter().enumerate() {
            let ord = match (dim, self.dim_kinds[d_idx]) {
                (StarTreeDimValue::Keyword(s), StarTreeDimensionKind::Keyword) => {
                    self.dicts[d_idx].intern_str(s)?
                }
                (StarTreeDimValue::Numeric(v), StarTreeDimensionKind::Numeric) => {
                    self.dicts[d_idx].intern_i64(*v)?
                }
                (StarTreeDimValue::Date(ms), StarTreeDimensionKind::Date) => {
                    let gran = self.dim_granularities[d_idx].expect("validated date granularity");
                    let floored = gran.floor_epoch_ms(*ms);
                    self.dicts[d_idx].intern_i64(floored)?
                }
                _ => {
                    return Err(StarTreeError::InvalidConfig {
                        reason: format!(
                            "dimension '{}' value type mismatch",
                            self.config.ordered_dimensions[d_idx].field
                        ),
                    });
                }
            };
            self.scratch_key[d_idx] = ord;
        }
        self.accumulate_scratch_key(metrics);
        Ok(())
    }

    /// Zero-allocation hot-path ingestion accepting borrowed dimension references.
    pub fn push_row_borrowed(
        &mut self,
        dims: &[StarTreeDimValueRef<'_>],
        metrics: &[Option<f64>],
    ) -> Result<(), StarTreeError> {
        if dims.len() != self.dim_kinds.len() {
            return Err(StarTreeError::InvalidConfig {
                reason: format!(
                    "expected {} dimension values, got {}",
                    self.dim_kinds.len(),
                    dims.len()
                ),
            });
        }
        if metrics.len() != self.config.metrics.len() {
            return Err(StarTreeError::InvalidConfig {
                reason: format!(
                    "expected {} metric values, got {}",
                    self.config.metrics.len(),
                    metrics.len()
                ),
            });
        }
        for (d_idx, dim) in dims.iter().enumerate() {
            let ord = match (*dim, self.dim_kinds[d_idx]) {
                (StarTreeDimValueRef::Keyword(s), StarTreeDimensionKind::Keyword) => {
                    self.dicts[d_idx].intern_str(s)?
                }
                (StarTreeDimValueRef::Numeric(v), StarTreeDimensionKind::Numeric) => {
                    self.dicts[d_idx].intern_i64(v)?
                }
                (StarTreeDimValueRef::Date(ms), StarTreeDimensionKind::Date) => {
                    let gran = self.dim_granularities[d_idx].expect("validated date granularity");
                    let floored = gran.floor_epoch_ms(ms);
                    self.dicts[d_idx].intern_i64(floored)?
                }
                _ => {
                    return Err(StarTreeError::InvalidConfig {
                        reason: format!(
                            "dimension '{}' value type mismatch",
                            self.config.ordered_dimensions[d_idx].field
                        ),
                    });
                }
            };
            self.scratch_key[d_idx] = ord;
        }
        self.accumulate_scratch_key(metrics);
        Ok(())
    }

    #[inline]
    fn accumulate_scratch_key(&mut self, metrics: &[Option<f64>]) {
        self.base_doc_count += 1;
        if let Some(entry) = self.tuples.get_mut(self.scratch_key.as_slice()) {
            entry.doc_count += 1;
            for (m_idx, val) in metrics.iter().enumerate() {
                if let Some(v) = *val {
                    entry.metrics[m_idx].push(v);
                }
            }
        } else {
            let mut metric_aggs = vec![StarTreeMetricAgg::EMPTY; metrics.len()];
            for (m_idx, val) in metrics.iter().enumerate() {
                if let Some(v) = *val {
                    metric_aggs[m_idx].push(v);
                }
            }
            self.tuples.insert(
                self.scratch_key.as_slice().into(),
                TupleEntry {
                    doc_count: 1,
                    metrics: metric_aggs,
                },
            );
        }
    }

    /// Finalizes the star-tree, producing flat 32-byte nodes, 64B-aligned columnar metrics, and
    /// the complete Section 11 binary payload with CRC32C + trailing `XXH3-64` checksums.
    pub fn finish(mut self) -> Result<StarTreeBuildOutput, StarTreeError> {
        let num_dims = self.dim_kinds.len();
        let num_metrics = self.config.metrics.len();

        // 1. Finalize sorted dimension dictionaries and build old->sorted ordinal remaps.
        let mut sorted_dicts = Vec::with_capacity(num_dims);
        let mut remaps = Vec::with_capacity(num_dims);
        for dict in &mut self.dicts {
            let (sd, remap) = dict.finalize_sorted();
            sorted_dicts.push(sd);
            remaps.push(remap);
        }

        // 2. Remap all accumulated tuples into sorted ordinal space.
        let mut rows: Vec<(Box<[u32]>, u64, Vec<StarTreeMetricAgg>)> =
            Vec::with_capacity(self.tuples.len());
        for (raw_key, entry) in self.tuples.drain() {
            let mut sorted_key = raw_key;
            for d_idx in 0..num_dims {
                sorted_key[d_idx] = remaps[d_idx][sorted_key[d_idx] as usize];
            }
            rows.push((sorted_key, entry.doc_count, entry.metrics));
        }

        // 3. Sort tuples lexicographically by (dim_0_ord, dim_1_ord, ..., dim_{d-1}_ord).
        rows.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        // 4. Build BFS/recursive star-tree nodes with contiguous child ranges.
        let mut nodes: Vec<StarTreeNode> = Vec::new();
        let mut star_metrics = StarTreeMetrics::new(num_metrics);

        // Compute root aggregate across all rows.
        let (root_docs, root_aggs) = aggregate_slice(&rows, num_metrics);
        let root_agg_id = star_metrics.push_agg_doc(root_docs, &root_aggs);

        nodes.push(StarTreeNode {
            dimension_id: u16::MAX,
            node_type: if num_dims == 0 || rows.is_empty() {
                STAR_TREE_NODE_LEAF
            } else {
                STAR_TREE_NODE_DEFAULT
            },
            reserved: 0,
            dimension_ord: STAR_NODE_ORD,
            first_child_idx: STAR_TREE_NONE_IDX,
            last_child_idx: STAR_TREE_NONE_IDX,
            start_doc_id: 0,
            end_doc_id: self.base_doc_count as u32,
            agg_doc_id: root_agg_id,
            pad: 0,
        });

        if !rows.is_empty() && num_dims > 0 {
            let all_indices: Vec<usize> = (0..rows.len()).collect();
            let mut build_ctx = TreeBuildCtx {
                rows: &rows,
                num_dims,
                num_metrics,
                skip_star: &self.skip_star,
                nodes: &mut nodes,
                star_metrics: &mut star_metrics,
            };
            build_ctx.split_node(0, 0, &all_indices, 0);
        }

        // 5. Build Protobuf StarTreeHeader.
        let mut header = StarTreeHeader {
            schema_version: STAR_TREE_FORMAT_VERSION as u32,
            name: self.config.name,
            max_leaf_docs: self.config.max_leaf_docs,
            ordered_dimensions: self.config.ordered_dimensions,
            metrics: self.config.metrics,
            skip_star_node_creation_for_dimensions: self
                .config
                .skip_star_node_creation_for_dimensions,
            node_count: nodes.len() as u64,
            agg_doc_count: star_metrics.agg_doc_count as u64,
            base_doc_count: self.base_doc_count,
            header_crc32c: 0,
        };

        // 6. Encode full Section 11 payload.
        let section_bytes = encode_section(
            &mut header,
            &self.dim_kinds,
            &sorted_dicts,
            &nodes,
            &star_metrics,
        )?;

        Ok(StarTreeBuildOutput {
            header,
            nodes,
            metrics: star_metrics,
            section_bytes,
        })
    }
}

type SortedTupleRow = (Box<[u32]>, u64, Vec<StarTreeMetricAgg>);

struct TreeBuildCtx<'a> {
    rows: &'a [SortedTupleRow],
    num_dims: usize,
    num_metrics: usize,
    skip_star: &'a [bool],
    nodes: &'a mut Vec<StarTreeNode>,
    star_metrics: &'a mut StarTreeMetrics,
}

impl TreeBuildCtx<'_> {
    /// Splits `parent_node_idx` on dimension `dim_idx` using the sorted slice `indices`.
    ///
    /// Places real children sorted by ascending `dimension_ord`, and (when `!skip_star[dim_idx]`)
    /// appends a `STAR(*)` child at `last_child_idx` representing the union over all values of
    /// `dim_idx` so deeper dimensions can be queried with `dim_idx` unconstrained.
    fn split_node(
        &mut self,
        parent_node_idx: usize,
        dim_idx: usize,
        indices: &[usize],
        start_doc_offset: u32,
    ) {
        if dim_idx >= self.num_dims || indices.is_empty() {
            return;
        }

        // Group `indices` by `rows[idx].0[dim_idx]`.
        let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
        let mut by_ord: HashMap<u32, usize> = HashMap::new();
        for &row_idx in indices {
            let ord = self.rows[row_idx].0[dim_idx];
            if let Some(&g_idx) = by_ord.get(&ord) {
                groups[g_idx].1.push(row_idx);
            } else {
                let g_idx = groups.len();
                by_ord.insert(ord, g_idx);
                groups.push((ord, vec![row_idx]));
            }
        }
        // Sort groups by ascending dimension_ord for binary search.
        groups.sort_unstable_by_key(|(ord, _)| *ord);

        let is_last_dim = dim_idx + 1 >= self.num_dims;
        let emit_star = !is_last_dim && !self.skip_star[dim_idx] && groups.len() > 1;

        let first_child_idx = self.nodes.len() as u32;
        let mut cur_doc_offset = start_doc_offset;
        let mut child_work: Vec<(usize, Vec<usize>, u32)> =
            Vec::with_capacity(groups.len() + usize::from(emit_star));

        for (ord, group_indices) in groups {
            let (doc_count, aggs) = aggregate_indices(self.rows, &group_indices, self.num_metrics);
            let agg_doc_id = self.star_metrics.push_agg_doc(doc_count, &aggs);
            let end_doc_offset = cur_doc_offset.saturating_add(doc_count as u32);
            let node_idx = self.nodes.len();
            self.nodes.push(StarTreeNode {
                dimension_id: dim_idx as u16,
                node_type: if is_last_dim {
                    STAR_TREE_NODE_LEAF
                } else {
                    STAR_TREE_NODE_DEFAULT
                },
                reserved: 0,
                dimension_ord: ord,
                first_child_idx: STAR_TREE_NONE_IDX,
                last_child_idx: STAR_TREE_NONE_IDX,
                start_doc_id: cur_doc_offset,
                end_doc_id: end_doc_offset,
                agg_doc_id,
                pad: 0,
            });
            if !is_last_dim {
                child_work.push((node_idx, group_indices, cur_doc_offset));
            }
            cur_doc_offset = end_doc_offset;
        }

        if emit_star {
            let (doc_count, aggs) = aggregate_indices(self.rows, indices, self.num_metrics);
            let agg_doc_id = self.star_metrics.push_agg_doc(doc_count, &aggs);
            let star_node_idx = self.nodes.len();
            self.nodes.push(StarTreeNode {
                dimension_id: dim_idx as u16,
                node_type: STAR_TREE_NODE_STAR,
                reserved: 0,
                dimension_ord: STAR_NODE_ORD,
                first_child_idx: STAR_TREE_NONE_IDX,
                last_child_idx: STAR_TREE_NONE_IDX,
                start_doc_id: start_doc_offset,
                end_doc_id: start_doc_offset.saturating_add(doc_count as u32),
                agg_doc_id,
                pad: 0,
            });
            child_work.push((star_node_idx, indices.to_vec(), start_doc_offset));
        }

        let last_child_idx = (self.nodes.len() - 1) as u32;
        self.nodes[parent_node_idx].first_child_idx = first_child_idx;
        self.nodes[parent_node_idx].last_child_idx = last_child_idx;

        for (child_idx, child_indices, child_start_doc) in child_work {
            self.split_node(child_idx, dim_idx + 1, &child_indices, child_start_doc);
        }
    }
}

fn aggregate_slice(rows: &[SortedTupleRow], num_metrics: usize) -> (u64, Vec<StarTreeMetricAgg>) {
    let mut total_docs = 0u64;
    let mut aggs = vec![StarTreeMetricAgg::EMPTY; num_metrics];
    for (_, doc_count, metrics) in rows {
        total_docs += *doc_count;
        for (dst, src) in aggs.iter_mut().zip(metrics.iter()) {
            dst.merge(src);
        }
    }
    (total_docs, aggs)
}

fn aggregate_indices(
    rows: &[SortedTupleRow],
    indices: &[usize],
    num_metrics: usize,
) -> (u64, Vec<StarTreeMetricAgg>) {
    let mut total_docs = 0u64;
    let mut aggs = vec![StarTreeMetricAgg::EMPTY; num_metrics];
    for &idx in indices {
        let (_, doc_count, metrics) = &rows[idx];
        total_docs += *doc_count;
        for (dst, src) in aggs.iter_mut().zip(metrics.iter()) {
            dst.merge(src);
        }
    }
    (total_docs, aggs)
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0u8);
    }
}

fn encode_section(
    header: &mut StarTreeHeader,
    dim_kinds: &[StarTreeDimensionKind],
    sorted_dicts: &[SortedDict],
    nodes: &[StarTreeNode],
    metrics: &StarTreeMetrics,
) -> Result<Vec<u8>, StarTreeError> {
    let node_count = u32::try_from(nodes.len()).map_err(|_| StarTreeError::InvalidConfig {
        reason: "STAR_TREE node_count exceeds u32::MAX".to_owned(),
    })?;
    let agg_doc_count =
        u32::try_from(metrics.agg_doc_count).map_err(|_| StarTreeError::InvalidConfig {
            reason: "STAR_TREE agg_doc_count exceeds u32::MAX".to_owned(),
        })?;
    let dim_count = u16::try_from(dim_kinds.len()).map_err(|_| StarTreeError::InvalidConfig {
        reason: "STAR_TREE dim_count exceeds u16::MAX".to_owned(),
    })?;
    let metric_count =
        u16::try_from(metrics.metric_count).map_err(|_| StarTreeError::InvalidConfig {
            reason: "STAR_TREE metric_count exceeds u16::MAX".to_owned(),
        })?;

    // Placeholder CRC inside protobuf will be overwritten after framing header encoding.
    header.header_crc32c = 0;
    let proto_bytes_draft = header.encode_to_vec();
    let mut header_proto_len = proto_bytes_draft.len();

    let mut out = Vec::with_capacity(
        STAR_TREE_SECTION_HEADER_LEN + header_proto_len + nodes.len() * STAR_TREE_NODE_LEN + 256,
    );
    out.resize(STAR_TREE_SECTION_HEADER_LEN + header_proto_len, 0u8);

    // Encode dimension dictionaries.
    let dict_offset = out.len() as u64;
    for (kind, dict) in dim_kinds.iter().zip(sorted_dicts.iter()) {
        match (kind, dict) {
            (StarTreeDimensionKind::Keyword, SortedDict::Keyword(values)) => {
                let entry_count = values.len() as u32;
                out.extend_from_slice(&entry_count.to_le_bytes());
                out.push(*kind as u8);
                out.extend_from_slice(&[0u8; 3]);

                let mut offsets = Vec::with_capacity(values.len() + 1);
                let mut blob = Vec::new();
                offsets.push(0u32);
                for s in values {
                    blob.extend_from_slice(s.as_bytes());
                    let off =
                        u32::try_from(blob.len()).map_err(|_| StarTreeError::InvalidConfig {
                            reason: "keyword dictionary blob exceeds u32::MAX bytes".to_owned(),
                        })?;
                    offsets.push(off);
                }
                for off in offsets {
                    out.extend_from_slice(&off.to_le_bytes());
                }
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(&blob);
            }
            (
                StarTreeDimensionKind::Numeric | StarTreeDimensionKind::Date,
                SortedDict::NumericOrDate(values),
            ) => {
                let entry_count = values.len() as u32;
                out.extend_from_slice(&entry_count.to_le_bytes());
                out.push(*kind as u8);
                out.extend_from_slice(&[0u8; 3]);
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!("dict kind matches dim kind"),
        }
    }

    // Pad to 64B before flat StarTreeNode array.
    pad_to_align(&mut out, STAR_TREE_ALIGN);
    let nodes_offset = out.len() as u64;
    out.reserve(nodes.len() * STAR_TREE_NODE_LEN);
    for node in nodes {
        out.extend_from_slice(&node.to_le_bytes());
    }

    // Pad to 64B before columnar StarTreeMetrics arrays.
    pad_to_align(&mut out, STAR_TREE_ALIGN);
    let metrics_offset = out.len() as u64;

    // Write doc_counts column (64B padded).
    for &c in &metrics.doc_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    pad_to_align(&mut out, STAR_TREE_ALIGN);

    // Write each metric's (counts, sums, mins, maxs) columns, each 64B aligned.
    for m_idx in 0..metrics.metric_count {
        for &c in &metrics.counts[m_idx] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &s in &metrics.sums[m_idx] {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &mn in &metrics.mins[m_idx] {
            out.extend_from_slice(&mn.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &mx in &metrics.maxs[m_idx] {
            out.extend_from_slice(&mx.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
    }

    // Compute final total_len including 8B XXH3-64 trailer.
    let total_len = (out.len() + STAR_TREE_TRAILER_LEN) as u64;

    // Encode framing header and compute CRC32C.
    let sec_header = StarTreeSectionHeader {
        header_proto_len: header_proto_len as u32,
        node_count,
        agg_doc_count,
        dim_count,
        metric_count,
        dict_offset,
        nodes_offset,
        metrics_offset,
        total_len,
        header_crc32c: 0,
    };
    let (header_bytes, crc) = sec_header.encode();
    header.header_crc32c = crc;
    let final_proto = header.encode_to_vec();

    // Wait: if adding CRC varint grew the protobuf length, adjust cleanly once (max 5 bytes).
    if final_proto.len() != header_proto_len {
        let delta = final_proto.len() - header_proto_len;
        let old_dict = dict_offset as usize;
        // Rebuild cleanly with exact proto length (shift dict/nodes/metrics preserving 64B alignment).
        let _ = delta;
        let _ = old_dict;
        header_proto_len = final_proto.len();
        return encode_section_with_fixed_crc(
            header,
            dim_kinds,
            sorted_dicts,
            nodes,
            metrics,
            header_proto_len,
        );
    }

    out[..STAR_TREE_SECTION_HEADER_LEN].copy_from_slice(&header_bytes);
    out[STAR_TREE_SECTION_HEADER_LEN..STAR_TREE_SECTION_HEADER_LEN + header_proto_len]
        .copy_from_slice(&final_proto);

    let checksum = xxh3_64(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    debug_assert_eq!(out.len() as u64, total_len);
    Ok(out)
}

fn encode_section_with_fixed_crc(
    header: &mut StarTreeHeader,
    dim_kinds: &[StarTreeDimensionKind],
    sorted_dicts: &[SortedDict],
    nodes: &[StarTreeNode],
    metrics: &StarTreeMetrics,
    reserved_proto_len: usize,
) -> Result<Vec<u8>, StarTreeError> {
    let node_count = nodes.len() as u32;
    let agg_doc_count = metrics.agg_doc_count as u32;
    let dim_count = dim_kinds.len() as u16;
    let metric_count = metrics.metric_count as u16;

    // Reserve exact space for the protobuf header with full CRC32C field (fixed at 5 bytes max).
    let mut out = vec![0u8; STAR_TREE_SECTION_HEADER_LEN + reserved_proto_len];

    let dict_offset = out.len() as u64;
    for (kind, dict) in dim_kinds.iter().zip(sorted_dicts.iter()) {
        match (kind, dict) {
            (StarTreeDimensionKind::Keyword, SortedDict::Keyword(values)) => {
                out.extend_from_slice(&(values.len() as u32).to_le_bytes());
                out.push(*kind as u8);
                out.extend_from_slice(&[0u8; 3]);
                let mut offsets = Vec::with_capacity(values.len() + 1);
                let mut blob = Vec::new();
                offsets.push(0u32);
                for s in values {
                    blob.extend_from_slice(s.as_bytes());
                    offsets.push(blob.len() as u32);
                }
                for off in offsets {
                    out.extend_from_slice(&off.to_le_bytes());
                }
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(&blob);
            }
            (
                StarTreeDimensionKind::Numeric | StarTreeDimensionKind::Date,
                SortedDict::NumericOrDate(values),
            ) => {
                out.extend_from_slice(&(values.len() as u32).to_le_bytes());
                out.push(*kind as u8);
                out.extend_from_slice(&[0u8; 3]);
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
    }

    pad_to_align(&mut out, STAR_TREE_ALIGN);
    let nodes_offset = out.len() as u64;
    for node in nodes {
        out.extend_from_slice(&node.to_le_bytes());
    }

    pad_to_align(&mut out, STAR_TREE_ALIGN);
    let metrics_offset = out.len() as u64;
    for &c in &metrics.doc_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    pad_to_align(&mut out, STAR_TREE_ALIGN);
    for m_idx in 0..metrics.metric_count {
        for &c in &metrics.counts[m_idx] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &s in &metrics.sums[m_idx] {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &mn in &metrics.mins[m_idx] {
            out.extend_from_slice(&mn.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
        for &mx in &metrics.maxs[m_idx] {
            out.extend_from_slice(&mx.to_le_bytes());
        }
        pad_to_align(&mut out, STAR_TREE_ALIGN);
    }

    let total_len = (out.len() + STAR_TREE_TRAILER_LEN) as u64;
    let sec_header = StarTreeSectionHeader {
        header_proto_len: reserved_proto_len as u32,
        node_count,
        agg_doc_count,
        dim_count,
        metric_count,
        dict_offset,
        nodes_offset,
        metrics_offset,
        total_len,
        header_crc32c: 0,
    };
    let (header_bytes, crc) = sec_header.encode();
    header.header_crc32c = crc;
    let final_proto = header.encode_to_vec();
    if final_proto.len() > reserved_proto_len {
        return encode_section_with_fixed_crc(
            header,
            dim_kinds,
            sorted_dicts,
            nodes,
            metrics,
            final_proto.len(),
        );
    }
    out[..STAR_TREE_SECTION_HEADER_LEN].copy_from_slice(&header_bytes);
    out[STAR_TREE_SECTION_HEADER_LEN..STAR_TREE_SECTION_HEADER_LEN + final_proto.len()]
        .copy_from_slice(&final_proto);
    // Note: if final_proto.len() < reserved_proto_len, store exact proto len via a second pass
    if final_proto.len() < reserved_proto_len {
        let mut adjusted = sec_header;
        adjusted.header_proto_len = final_proto.len() as u32;
        let (adj_bytes, adj_crc) = adjusted.encode();
        header.header_crc32c = adj_crc;
        let reproto = header.encode_to_vec();
        out[..STAR_TREE_SECTION_HEADER_LEN].copy_from_slice(&adj_bytes);
        out[STAR_TREE_SECTION_HEADER_LEN..STAR_TREE_SECTION_HEADER_LEN + reproto.len()]
            .copy_from_slice(&reproto);
        if reproto.len() != adjusted.header_proto_len as usize {
            return encode_section_with_fixed_crc(
                header,
                dim_kinds,
                sorted_dicts,
                nodes,
                metrics,
                reproto.len(),
            );
        }
    }

    let checksum = xxh3_64(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Ok(out)
}
