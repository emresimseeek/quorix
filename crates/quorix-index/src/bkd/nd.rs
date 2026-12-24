//! Multi-dimensional (`2D`, `4D`) and 16-byte (`ip`) BKD-Tree writer & reader reusing the
//! Section 5 (`BKD_POINTS`) binary header, 80B directory, and 64B-aligned `SIMD-BP128` leaf
//! format.
//!
//! Strictly 100% safe Rust.

use std::cmp::Ordering;
use std::net::IpAddr;

use quorix_common::{BitsetView, FieldId, FixedBitset, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS};

use crate::bkd::format::{
    BKD_INNER_HEADER_LEN, BKD_LEAF_ALIGN, BKD_LEAF_HEADER_LEN, BkdError, BkdFieldDirEntry,
    BkdLeafHeader, DEFAULT_MAX_POINTS_IN_LEAF, compute_field_xxh3_64,
};
use crate::bkd::geo::{
    GeoBoundingBox, XyBoundingBox, encode_f32_ordered, encode_geo_point, encode_xy_point,
    quantize_lat, quantize_lon,
};
use crate::bkd::geometry::{Geometry, encode_geometry_4d};
use crate::bkd::ip::{IpRange, encode_ip_key};
use crate::bkd::keys::{BKD_KEY_BYTES_1D, BKD_KEY_BYTES_16, BKD_KEY_BYTES_ND_MAX, BkdNdKeyKind};
use crate::bkd::reader::{BkdQueryStats, Verify};
use crate::bkd::writer::split_leaf_counts;
use crate::postings::{
    BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES, decode_varint_u32, encode_varint_u32,
};
use crate::qseg::MAX_QSEG_DOC_COUNT;

const STACK_BP128_BLOCKS: usize = 4;

/// Spatial relation between a BKD cell's bounding box `[min_packed, max_packed]` and a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointRelation {
    /// Every point inside this cell satisfies the query (short-circuit directly to `doc_id`s).
    CellInsideQuery,
    /// The cell partially overlaps the query (descend or evaluate individual leaf points).
    CellCrossesQuery,
    /// No point inside this cell can satisfy the query (prune subtree).
    CellOutsideQuery,
}

/// Fixed-capacity point key (up to 28 bytes) used internally by the multi-dim BKD builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NdPoint {
    key: [u8; BKD_KEY_BYTES_ND_MAX],
    doc_id: u32,
}

/// Per-field accumulator for multi-dimensional BKD-Tree fields (`ip`, `geo_point`, `xy_point`,
/// `geo_shape`, `xy_shape`).
#[derive(Debug, Clone)]
pub struct BkdNdFieldBuilder {
    field_id: FieldId,
    key_kind: BkdNdKeyKind,
    num_dims: u8,
    bytes_per_dim: u8,
    key_bytes: usize,
    max_points_in_leaf: usize,
    points: Vec<NdPoint>,
    last_doc_id: Option<u32>,
    docs_monotonic: bool,
    monotonic_distinct_docs: u32,
}

impl BkdNdFieldBuilder {
    /// Creates a new multi-dimensional field builder with [`DEFAULT_MAX_POINTS_IN_LEAF`] (`512`).
    pub fn new(field_id: FieldId, key_kind: BkdNdKeyKind) -> Result<Self, BkdError> {
        Self::with_max_points_in_leaf(field_id, key_kind, DEFAULT_MAX_POINTS_IN_LEAF)
    }

    /// Creates a new multi-dimensional field builder with an explicit `max_points_in_leaf`.
    pub fn with_max_points_in_leaf(
        field_id: FieldId,
        key_kind: BkdNdKeyKind,
        max_points_in_leaf: usize,
    ) -> Result<Self, BkdError> {
        if max_points_in_leaf == 0 || max_points_in_leaf > usize::from(u16::MAX) {
            return Err(BkdError::InvalidConfig {
                reason: format!(
                    "max_points_in_leaf {max_points_in_leaf} out of valid range 1..={}",
                    u16::MAX
                ),
            });
        }
        let (num_dims, bytes_per_dim) = key_kind.dimensions();
        let key_bytes = usize::from(num_dims) * usize::from(bytes_per_dim);
        Ok(Self {
            field_id,
            key_kind,
            num_dims,
            bytes_per_dim,
            key_bytes,
            max_points_in_leaf,
            points: Vec::new(),
            last_doc_id: None,
            docs_monotonic: true,
            monotonic_distinct_docs: 0,
        })
    }

    /// Returns the field identifier.
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the configured [`BkdNdKeyKind`].
    #[must_use]
    pub const fn key_kind(&self) -> BkdNdKeyKind {
        self.key_kind
    }

    /// Returns the total number of indexed entries (boxes/points).
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Adds an IPv4 or IPv6 address point (requires [`BkdNdKeyKind::Ip`]).
    pub fn add_ip(&mut self, doc_id: u32, addr: IpAddr) -> Result<(), BkdError> {
        self.expect_kind(BkdNdKeyKind::Ip)?;
        self.push_key_16(doc_id, encode_ip_key(addr))
    }

    /// Adds a 2D geographic `(lat, lon)` point (requires [`BkdNdKeyKind::GeoPoint`]).
    pub fn add_geo_point(&mut self, doc_id: u32, lat: f64, lon: f64) -> Result<(), BkdError> {
        self.expect_kind(BkdNdKeyKind::GeoPoint)?;
        let key = encode_geo_point(lat, lon)?;
        self.push_key_8(doc_id, key)
    }

    /// Adds a 2D Cartesian `(x, y)` point (requires [`BkdNdKeyKind::XyPoint`]).
    ///
    /// Returns `Ok(false)` when either coordinate is `NaN`.
    pub fn add_xy_point(&mut self, doc_id: u32, x: f32, y: f32) -> Result<bool, BkdError> {
        self.expect_kind(BkdNdKeyKind::XyPoint)?;
        validate_doc_id(doc_id)?;
        let Some(key) = encode_xy_point(x, y) else {
            return Ok(false);
        };
        self.push_key_8(doc_id, key)?;
        Ok(true)
    }

    /// Tessellates and adds a geographic [`Geometry`] as 4D triangle/edge bounding boxes
    /// (requires [`BkdNdKeyKind::GeoShape`]).
    pub fn add_geo_shape(&mut self, doc_id: u32, geom: &Geometry) -> Result<usize, BkdError> {
        self.expect_kind(BkdNdKeyKind::GeoShape)?;
        validate_doc_id(doc_id)?;
        let boxes = encode_geometry_4d(geom, true)?;
        let count = boxes.len();
        for key in boxes {
            self.push_key_16(doc_id, key)?;
        }
        Ok(count)
    }

    /// Tessellates and adds a Cartesian [`Geometry`] as 4D triangle/edge bounding boxes
    /// (requires [`BkdNdKeyKind::XyShape`]).
    pub fn add_xy_shape(&mut self, doc_id: u32, geom: &Geometry) -> Result<usize, BkdError> {
        self.expect_kind(BkdNdKeyKind::XyShape)?;
        validate_doc_id(doc_id)?;
        let boxes = encode_geometry_4d(geom, false)?;
        let count = boxes.len();
        for key in boxes {
            self.push_key_16(doc_id, key)?;
        }
        Ok(count)
    }

    /// Adds a raw 8-byte key (for 2D `geo_point` / `xy_point`).
    pub fn add_raw_key_8(
        &mut self,
        doc_id: u32,
        key: [u8; BKD_KEY_BYTES_1D],
    ) -> Result<(), BkdError> {
        if self.key_bytes != BKD_KEY_BYTES_1D {
            return Err(BkdError::InvalidConfig {
                reason: format!(
                    "field {} expects {}-byte keys, got 8",
                    self.field_id, self.key_bytes
                ),
            });
        }
        self.push_key_8(doc_id, key)
    }

    /// Adds a raw 16-byte key (for 1D `ip` or legacy 4D `geo_shape` / `xy_shape`).
    pub fn add_raw_key_16(
        &mut self,
        doc_id: u32,
        key: [u8; BKD_KEY_BYTES_16],
    ) -> Result<(), BkdError> {
        if self.key_bytes != BKD_KEY_BYTES_16 {
            return Err(BkdError::InvalidConfig {
                reason: format!(
                    "field {} expects {}-byte keys, got 16",
                    self.field_id, self.key_bytes
                ),
            });
        }
        self.push_key_16(doc_id, key)
    }

    /// Adds a raw 28-byte key (for 7D `geo_shape_tri` / `xy_shape_tri`).
    pub fn add_raw_key_28(
        &mut self,
        doc_id: u32,
        key: [u8; BKD_KEY_BYTES_ND_MAX],
    ) -> Result<(), BkdError> {
        if self.key_bytes != BKD_KEY_BYTES_ND_MAX {
            return Err(BkdError::InvalidConfig {
                reason: format!(
                    "field {} expects {}-byte keys, got {BKD_KEY_BYTES_ND_MAX}",
                    self.field_id, self.key_bytes
                ),
            });
        }
        validate_doc_id(doc_id)?;
        self.record_doc_id(doc_id);
        self.points.push(NdPoint { key, doc_id });
        Ok(())
    }

    #[inline]
    fn expect_kind(&self, actual: BkdNdKeyKind) -> Result<(), BkdError> {
        if self.key_kind != actual {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id,
                expected: self.key_kind,
                actual,
            });
        }
        Ok(())
    }

    #[inline]
    fn push_key_8(&mut self, doc_id: u32, key8: [u8; BKD_KEY_BYTES_1D]) -> Result<(), BkdError> {
        validate_doc_id(doc_id)?;
        let mut key = [0u8; BKD_KEY_BYTES_ND_MAX];
        key[..BKD_KEY_BYTES_1D].copy_from_slice(&key8);
        self.record_doc_id(doc_id);
        self.points.push(NdPoint { key, doc_id });
        Ok(())
    }

    #[inline]
    fn push_key_16(&mut self, doc_id: u32, key16: [u8; BKD_KEY_BYTES_16]) -> Result<(), BkdError> {
        validate_doc_id(doc_id)?;
        let mut key = [0u8; BKD_KEY_BYTES_ND_MAX];
        key[..BKD_KEY_BYTES_16].copy_from_slice(&key16);
        self.record_doc_id(doc_id);
        self.points.push(NdPoint { key, doc_id });
        Ok(())
    }

    #[inline]
    fn record_doc_id(&mut self, doc_id: u32) {
        if !self.docs_monotonic {
            return;
        }
        match self.last_doc_id {
            None => {
                self.last_doc_id = Some(doc_id);
                self.monotonic_distinct_docs = 1;
            }
            Some(prev) if doc_id == prev => {}
            Some(prev) if doc_id > prev => {
                self.last_doc_id = Some(doc_id);
                self.monotonic_distinct_docs += 1;
            }
            Some(_) => {
                self.docs_monotonic = false;
            }
        }
    }

    fn compute_distinct_doc_count(&self) -> Result<u32, BkdError> {
        if self.points.is_empty() {
            return Ok(0);
        }
        if self.docs_monotonic {
            return Ok(self.monotonic_distinct_docs);
        }
        let mut docs: Vec<u32> = self.points.iter().map(|p| p.doc_id).collect();
        docs.sort_unstable();
        docs.dedup();
        u32::try_from(docs.len()).map_err(|_| BkdError::LayoutOverflow {
            reason: "distinct doc_count exceeds u32::MAX",
        })
    }
}

/// Encodes a [`BkdNdFieldBuilder`] into `section_out` and returns its 80-byte directory entry.
pub(crate) fn encode_nd_field(
    codec: &Bp128Codec,
    mut field: BkdNdFieldBuilder,
    section_out: &mut Vec<u8>,
) -> Result<BkdFieldDirEntry, BkdError> {
    let max_points_u16 =
        u16::try_from(field.max_points_in_leaf).map_err(|_| BkdError::InvalidConfig {
            reason: format!(
                "max_points_in_leaf {} exceeds u16::MAX",
                field.max_points_in_leaf
            ),
        })?;

    if field.points.is_empty() {
        return Ok(BkdFieldDirEntry {
            field_id: field.field_id.as_u32(),
            key_kind: field.key_kind.as_u8(),
            num_dims: field.num_dims,
            bytes_per_dim: field.bytes_per_dim,
            reserved0: 0,
            max_points_in_leaf: max_points_u16,
            reserved1: 0,
            doc_count: 0,
            point_count: 0,
            min_packed: [0u8; BKD_KEY_BYTES_1D],
            max_packed: [0u8; BKD_KEY_BYTES_1D],
            inner_offset: 0,
            inner_len: 0,
            leaves_offset: 0,
            leaves_len: 0,
            field_xxh3_64: compute_field_xxh3_64(&[], &[]),
        });
    }

    let doc_count = field.compute_distinct_doc_count()?;
    let point_count = field.points.len();
    let num_dims = usize::from(field.num_dims);
    let bpd = usize::from(field.bytes_per_dim);
    let key_bytes = field.key_bytes;
    let node_len = 1 + bpd;

    let (root_min, root_max) = compute_bounds(&field.points, num_dims, bpd);

    let leaf_count = point_count.div_ceil(field.max_points_in_leaf);
    let leaf_count_u32 = u32::try_from(leaf_count).map_err(|_| BkdError::LayoutOverflow {
        reason: "leaf_count exceeds u32::MAX",
    })?;

    let mut inner_nodes = vec![0u8; (leaf_count - 1) * node_len];
    let mut leaf_offsets: Vec<u32> = Vec::with_capacity(leaf_count);
    let mut leaves_buf: Vec<u8> = Vec::with_capacity(point_count.saturating_mul(key_bytes + 4));
    let mut scratch = LeafScratch::default();

    build_nd_subtree(
        codec,
        1,
        leaf_count,
        num_dims,
        bpd,
        key_bytes,
        node_len,
        &mut field.points,
        &mut inner_nodes,
        &mut leaf_offsets,
        &mut leaves_buf,
        &mut scratch,
    )?;

    debug_assert_eq!(leaf_offsets.len(), leaf_count);
    debug_assert!(leaves_buf.len().is_multiple_of(BKD_LEAF_ALIGN));

    let inner_len = BKD_INNER_HEADER_LEN
        .checked_add(key_bytes * 2)
        .and_then(|v| v.checked_add(inner_nodes.len()))
        .and_then(|v| v.checked_add(leaf_count * 4))
        .ok_or(BkdError::LayoutOverflow {
            reason: "ND inner index byte length overflow",
        })?;
    let mut inner_buf = Vec::with_capacity(inner_len);
    inner_buf.extend_from_slice(&leaf_count_u32.to_le_bytes());
    inner_buf.extend_from_slice(&root_min[..key_bytes]);
    inner_buf.extend_from_slice(&root_max[..key_bytes]);
    inner_buf.extend_from_slice(&inner_nodes);
    for off in leaf_offsets {
        inner_buf.extend_from_slice(&off.to_le_bytes());
    }

    let field_xxh3_64 = compute_field_xxh3_64(&inner_buf, &leaves_buf);

    pad_to_align(section_out, BKD_LEAF_ALIGN);
    let inner_offset = u64::try_from(section_out.len()).map_err(|_| BkdError::LayoutOverflow {
        reason: "inner_offset exceeds u64::MAX",
    })?;
    section_out.extend_from_slice(&inner_buf);

    pad_to_align(section_out, BKD_LEAF_ALIGN);
    let leaves_offset = u64::try_from(section_out.len()).map_err(|_| BkdError::LayoutOverflow {
        reason: "leaves_offset exceeds u64::MAX",
    })?;
    section_out.extend_from_slice(&leaves_buf);

    let mut dir_min = [0u8; BKD_KEY_BYTES_1D];
    let mut dir_max = [0u8; BKD_KEY_BYTES_1D];
    dir_min.copy_from_slice(&root_min[..BKD_KEY_BYTES_1D]);
    dir_max.copy_from_slice(&root_max[..BKD_KEY_BYTES_1D]);

    Ok(BkdFieldDirEntry {
        field_id: field.field_id.as_u32(),
        key_kind: field.key_kind.as_u8(),
        num_dims: field.num_dims,
        bytes_per_dim: field.bytes_per_dim,
        reserved0: 0,
        max_points_in_leaf: max_points_u16,
        reserved1: 0,
        doc_count,
        point_count: point_count as u64,
        min_packed: dir_min,
        max_packed: dir_max,
        inner_offset,
        inner_len: inner_buf.len() as u64,
        leaves_offset,
        leaves_len: leaves_buf.len() as u64,
        field_xxh3_64,
    })
}

fn compute_bounds(
    slice: &[NdPoint],
    num_dims: usize,
    bpd: usize,
) -> ([u8; BKD_KEY_BYTES_ND_MAX], [u8; BKD_KEY_BYTES_ND_MAX]) {
    let mut min_b = slice[0].key;
    let mut max_b = slice[0].key;
    for p in &slice[1..] {
        for d in 0..num_dims {
            let start = d * bpd;
            let end = start + bpd;
            if p.key[start..end] < min_b[start..end] {
                min_b[start..end].copy_from_slice(&p.key[start..end]);
            }
            if p.key[start..end] > max_b[start..end] {
                max_b[start..end].copy_from_slice(&p.key[start..end]);
            }
        }
    }
    (min_b, max_b)
}

fn choose_widest_split_dim(
    min_b: &[u8; BKD_KEY_BYTES_ND_MAX],
    max_b: &[u8; BKD_KEY_BYTES_ND_MAX],
    num_dims: usize,
    bpd: usize,
) -> usize {
    // 7D shape triangles split only on the 4 leading bbox index dimensions.
    let index_dims = if num_dims == 7 && bpd == 4 {
        4
    } else {
        num_dims
    };
    if index_dims <= 1 {
        return 0;
    }
    let mut best_dim = 0usize;
    let mut best_spread = 0_u128;
    for d in 0..index_dims {
        let start = d * bpd;
        let end = start + bpd;
        let spread = match bpd {
            4 => {
                let lo = u32::from_be_bytes([
                    min_b[start],
                    min_b[start + 1],
                    min_b[start + 2],
                    min_b[start + 3],
                ]);
                let hi = u32::from_be_bytes([
                    max_b[start],
                    max_b[start + 1],
                    max_b[start + 2],
                    max_b[start + 3],
                ]);
                u128::from(hi.saturating_sub(lo))
            }
            16 => {
                let lo = u128::from_be_bytes(min_b[..16].try_into().expect("16B"));
                let hi = u128::from_be_bytes(max_b[..16].try_into().expect("16B"));
                hi.saturating_sub(lo)
            }
            _ => {
                let mut acc = 0_u128;
                for i in start..end {
                    acc = (acc << 8) | u128::from(max_b[i].saturating_sub(min_b[i]));
                }
                acc
            }
        };
        if spread > best_spread {
            best_spread = spread;
            best_dim = d;
        }
    }
    best_dim
}

#[derive(Default)]
struct LeafScratch {
    doc_stream: Vec<u8>,
    bp_block: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn build_nd_subtree(
    codec: &Bp128Codec,
    node_id: usize,
    subtree_leaves: usize,
    num_dims: usize,
    bpd: usize,
    key_bytes: usize,
    node_len: usize,
    slice: &mut [NdPoint],
    inner_nodes: &mut [u8],
    leaf_offsets: &mut Vec<u32>,
    leaves_buf: &mut Vec<u8>,
    scratch: &mut LeafScratch,
) -> Result<(), BkdError> {
    if subtree_leaves == 1 {
        let leaf_offset_units = u32::try_from(leaves_buf.len() / BKD_LEAF_ALIGN).map_err(|_| {
            BkdError::LayoutOverflow {
                reason: "leaf region offset exceeds u32 * 64B (256 GiB)",
            }
        })?;
        leaf_offsets.push(leaf_offset_units);
        write_nd_leaf(codec, key_bytes, slice, leaves_buf, scratch)?;
        return Ok(());
    }

    let (min_b, max_b) = compute_bounds(slice, num_dims, bpd);
    let split_dim = choose_widest_split_dim(&min_b, &max_b, num_dims, bpd);
    let dim_start = split_dim * bpd;
    let dim_end = dim_start + bpd;

    let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
    let left_points =
        ((slice.len() as u128) * (left_leaves as u128)).div_ceil(subtree_leaves as u128) as usize;

    slice.select_nth_unstable_by(left_points, |a, b| {
        a.key[dim_start..dim_end]
            .cmp(&b.key[dim_start..dim_end])
            .then_with(|| a.key[..key_bytes].cmp(&b.key[..key_bytes]))
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });

    let (left, right) = slice.split_at_mut(left_points);
    let split_val = &right[0].key[dim_start..dim_end];

    let node_pos = (node_id - 1) * node_len;
    inner_nodes[node_pos] = split_dim as u8;
    inner_nodes[node_pos + 1..node_pos + node_len].copy_from_slice(split_val);

    build_nd_subtree(
        codec,
        node_id * 2,
        left_leaves,
        num_dims,
        bpd,
        key_bytes,
        node_len,
        left,
        inner_nodes,
        leaf_offsets,
        leaves_buf,
        scratch,
    )?;
    build_nd_subtree(
        codec,
        node_id * 2 + 1,
        right_leaves,
        num_dims,
        bpd,
        key_bytes,
        node_len,
        right,
        inner_nodes,
        leaf_offsets,
        leaves_buf,
        scratch,
    )
}

fn write_nd_leaf(
    codec: &Bp128Codec,
    key_bytes: usize,
    slice: &mut [NdPoint],
    leaves_buf: &mut Vec<u8>,
    scratch: &mut LeafScratch,
) -> Result<(), BkdError> {
    debug_assert!(!slice.is_empty());
    // Compute exact common prefix length across all keys in this leaf.
    let first_key = slice[0].key;
    let mut cpl = key_bytes;
    for p in &slice[1..] {
        let mut i = 0;
        while i < cpl && p.key[i] == first_key[i] {
            i += 1;
        }
        cpl = i;
        if cpl == 0 {
            break;
        }
    }
    let suffix_len = key_bytes - cpl;

    // Re-sort by (doc_id, key) ascending so doc_ids are monotonic for BP128 delta coding.
    slice.sort_unstable_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.key[..key_bytes].cmp(&b.key[..key_bytes]))
    });

    let min_doc_id = slice[0].doc_id;
    let max_doc_id = slice[slice.len() - 1].doc_id;
    let point_count_u16 = u16::try_from(slice.len()).map_err(|_| BkdError::LayoutOverflow {
        reason: "leaf point_count exceeds u16::MAX",
    })?;

    let num_full = slice.len() / BLOCK_LEN;
    let rem = slice.len() % BLOCK_LEN;

    scratch.doc_stream.clear();
    scratch.doc_stream.resize(num_full, 0u8);
    if scratch.bp_block.len() < MAX_ENCODED_BYTES {
        scratch.bp_block.resize(MAX_ENCODED_BYTES, 0u8);
    }

    let mut prev_doc = min_doc_id;
    let mut block_docs = [0u32; BLOCK_LEN];
    for block_idx in 0..num_full {
        let base = block_idx * BLOCK_LEN;
        for (dst, p) in block_docs.iter_mut().zip(&slice[base..base + BLOCK_LEN]) {
            *dst = p.doc_id;
        }
        let (bit_width, written) =
            codec.pack_doc_ids(prev_doc, &block_docs, &mut scratch.bp_block)?;
        scratch.doc_stream[block_idx] = bit_width;
        scratch
            .doc_stream
            .extend_from_slice(&scratch.bp_block[..written]);
        prev_doc = block_docs[BLOCK_LEN - 1];
    }

    let tail_start = num_full * BLOCK_LEN;
    for p in &slice[tail_start..tail_start + rem] {
        encode_varint_u32(p.doc_id - prev_doc, &mut scratch.doc_stream);
        prev_doc = p.doc_id;
    }

    let doc_stream_len =
        u32::try_from(scratch.doc_stream.len()).map_err(|_| BkdError::LayoutOverflow {
            reason: "leaf doc_stream_len exceeds u32::MAX",
        })?;

    let leaf_header = BkdLeafHeader {
        point_count: point_count_u16,
        common_prefix_len: cpl as u8,
        flags: 0,
        min_doc_id,
        max_doc_id,
        doc_stream_len,
    };

    let leaf_start = leaves_buf.len();
    let unpadded = BKD_LEAF_HEADER_LEN + scratch.doc_stream.len() + cpl + slice.len() * suffix_len;
    let padded = unpadded.next_multiple_of(BKD_LEAF_ALIGN);
    leaves_buf.reserve(padded);

    leaves_buf.extend_from_slice(&leaf_header.to_le_bytes());
    leaves_buf.extend_from_slice(&scratch.doc_stream);
    leaves_buf.extend_from_slice(&first_key[..cpl]);
    if suffix_len > 0 {
        for p in slice.iter() {
            leaves_buf.extend_from_slice(&p.key[cpl..key_bytes]);
        }
    }
    leaves_buf.resize(leaf_start + padded, 0u8);
    Ok(())
}

/// Zero-copy reader for a multi-dimensional (`2D`/`4D`) or 16-byte (`ip`) BKD field.
#[derive(Debug, Clone, Copy)]
pub struct BkdNdFieldReader<'a> {
    entry: BkdFieldDirEntry,
    key_kind: BkdNdKeyKind,
    num_dims: usize,
    bpd: usize,
    key_bytes: usize,
    node_len: usize,
    leaf_count: usize,
    root_min: [u8; BKD_KEY_BYTES_ND_MAX],
    root_max: [u8; BKD_KEY_BYTES_ND_MAX],
    inner_bytes: &'a [u8],
    leaves_bytes: &'a [u8],
    codec: Bp128Codec,
}

impl<'a> BkdNdFieldReader<'a> {
    pub(crate) fn open_parts(
        entry: BkdFieldDirEntry,
        inner_bytes: &'a [u8],
        leaves_bytes: &'a [u8],
        verify: Verify,
    ) -> Result<Self, BkdError> {
        let key_kind = BkdNdKeyKind::try_from_u8(entry.key_kind)?;
        let num_dims = usize::from(entry.num_dims);
        let bpd = usize::from(entry.bytes_per_dim);
        let key_bytes = num_dims * bpd;
        let node_len = 1 + bpd;

        if verify == Verify::Everything {
            let actual = compute_field_xxh3_64(inner_bytes, leaves_bytes);
            if actual != entry.field_xxh3_64 {
                return Err(BkdError::FieldChecksumMismatch {
                    field_id: entry.field_id(),
                    expected: entry.field_xxh3_64,
                    actual,
                });
            }
        }

        let mut root_min = [0u8; BKD_KEY_BYTES_ND_MAX];
        let mut root_max = [0u8; BKD_KEY_BYTES_ND_MAX];
        let leaf_count = if entry.point_count == 0 {
            if !inner_bytes.is_empty() || !leaves_bytes.is_empty() {
                return Err(BkdError::CorruptInnerTree {
                    field_id: entry.field_id(),
                    reason: "empty field must have zero-length inner and leaf regions".to_owned(),
                });
            }
            0
        } else {
            validate_nd_inner_tree(
                &entry,
                inner_bytes,
                leaves_bytes,
                verify,
                num_dims,
                bpd,
                key_bytes,
                node_len,
                &mut root_min,
                &mut root_max,
            )?
        };

        Ok(Self {
            entry,
            key_kind,
            num_dims,
            bpd,
            key_bytes,
            node_len,
            leaf_count,
            root_min,
            root_max,
            inner_bytes,
            leaves_bytes,
            codec: Bp128Codec::new(),
        })
    }

    /// Returns the field identifier.
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.entry.field_id()
    }

    /// Returns the field's [`BkdNdKeyKind`].
    #[must_use]
    pub const fn key_kind(&self) -> BkdNdKeyKind {
        self.key_kind
    }

    /// Returns the number of indexed dimensions (`1`, `2`, or `4`).
    #[must_use]
    pub const fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Returns the byte width per dimension (`4` or `16`).
    #[must_use]
    pub const fn bytes_per_dim(&self) -> usize {
        self.bpd
    }

    /// Returns total indexed points/boxes.
    #[must_use]
    pub const fn point_count(&self) -> u64 {
        self.entry.point_count
    }

    /// Returns distinct documents containing at least one indexed point/box.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.entry.doc_count
    }

    /// Returns the number of leaf blocks (`0` if empty).
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.leaf_count
    }

    /// Calls `visit(doc_id, key)` for every indexed point, leaf by leaf.
    pub fn for_each_point<F>(&self, mut visit: F) -> Result<(), BkdError>
    where
        F: FnMut(u32, &[u8]) -> Result<(), BkdError>,
    {
        let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
        let mut docs = Vec::new();
        for leaf_idx in 0..self.leaf_count {
            let leaf_bytes = self.leaf_slice(leaf_idx)?;
            let header = self.decode_leaf_header(leaf_bytes)?;
            self.decode_leaf_docs_into(header, leaf_bytes, &mut stack_blocks, &mut docs)?;
            let cpl = usize::from(header.common_prefix_len);
            let suffix_len = self.key_bytes - cpl;
            let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
            let prefix = &leaf_bytes[doc_end..doc_end + cpl];
            let suffixes = &leaf_bytes[doc_end + cpl..doc_end + cpl + docs.len() * suffix_len];
            let mut key = [0u8; BKD_KEY_BYTES_ND_MAX];
            key[..cpl].copy_from_slice(prefix);
            for (idx, &doc_id) in docs.iter().enumerate() {
                if suffix_len > 0 {
                    key[cpl..self.key_bytes]
                        .copy_from_slice(&suffixes[idx * suffix_len..(idx + 1) * suffix_len]);
                }
                visit(doc_id, &key[..self.key_bytes])?;
            }
        }
        Ok(())
    }

    /// Returns the root minimum packed bytes (`&[..key_bytes]`).
    #[must_use]
    pub fn root_min_packed(&self) -> &[u8] {
        &self.root_min[..self.key_bytes]
    }

    /// Returns the root maximum packed bytes (`&[..key_bytes]`).
    #[must_use]
    pub fn root_max_packed(&self) -> &[u8] {
        &self.root_max[..self.key_bytes]
    }

    /// Evaluates a generic multi-dimensional query using `relate_cell` and `match_point`, OR-ing
    /// matching `doc_id`s into `out`.
    ///
    /// On [`PointRelation::CellInsideQuery`], skips leaf key decoding completely and streams only
    /// `SIMD-BP128` `doc_id`s directly into `out`.
    pub fn intersect_query_bitset<R, M>(
        &self,
        mut relate_cell: R,
        mut match_point: M,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        let mut stats = BkdQueryStats::default();
        if self.leaf_count == 0 {
            return Ok(stats);
        }
        let before_ones = out.count_ones();
        let bitset_len = out.len_bits();
        let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
        let mut docs_scratch = Vec::new();
        self.visit_nd_bitset(
            1,
            0,
            self.leaf_count,
            self.root_min,
            self.root_max,
            &mut relate_cell,
            &mut match_point,
            out,
            bitset_len,
            &mut stack_blocks,
            &mut docs_scratch,
            &mut stats,
        )?;
        stats.docs_matched = u64::from(out.count_ones() - before_ones);
        Ok(stats)
    }

    /// Evaluates a generic multi-dimensional query for the 1024-doc micro-batch
    /// `[base_doc, base_doc + 1024)`, OR-ing matching relative doc bits into `out_mask`.
    pub fn intersect_query_window_1024<R, M>(
        &self,
        base_doc: u32,
        mut relate_cell: R,
        mut match_point: M,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<BkdQueryStats, BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        let mut stats = BkdQueryStats::default();
        if self.leaf_count == 0 {
            return Ok(stats);
        }
        let base = u64::from(base_doc);
        let window_end = base + u64::from(SELECTION_MASK_DOCS);
        let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
        let mut docs_scratch = Vec::new();
        self.visit_nd_window(
            1,
            0,
            self.leaf_count,
            self.root_min,
            self.root_max,
            base,
            window_end,
            &mut relate_cell,
            &mut match_point,
            out_mask,
            &mut stack_blocks,
            &mut docs_scratch,
            &mut stats,
        )?;
        Ok(stats)
    }

    /// Walks the entire BKD tree once. Cells returning `CellOutsideQuery` are skipped,
    /// `CellInsideQuery` calls `visit_inside(doc_id)` using only BP128 doc IDs (never decoding
    /// key suffixes), and `CellCrossesQuery` leaves call `visit_point(doc_id, key)`.
    pub fn visit_points_all<R, I, F>(
        &self,
        mut relate_cell: R,
        mut visit_inside: I,
        mut visit_point: F,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        I: FnMut(u32),
        F: FnMut(u32, &[u8]),
    {
        if self.leaf_count == 0 {
            return Ok(());
        }
        let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
        let mut docs_scratch = Vec::new();
        self.visit_nd_all(
            1,
            0,
            self.leaf_count,
            self.root_min,
            self.root_max,
            &mut relate_cell,
            &mut visit_inside,
            &mut visit_point,
            &mut stack_blocks,
            &mut docs_scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_nd_all<R, I, F>(
        &self,
        node_id: usize,
        leaf_start: usize,
        subtree_leaves: usize,
        sub_min: [u8; BKD_KEY_BYTES_ND_MAX],
        sub_max: [u8; BKD_KEY_BYTES_ND_MAX],
        relate_cell: &mut R,
        visit_inside: &mut I,
        visit_point: &mut F,
        stack_blocks: &mut [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
        docs_scratch: &mut Vec<u32>,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        I: FnMut(u32),
        F: FnMut(u32, &[u8]),
    {
        match relate_cell(&sub_min[..self.key_bytes], &sub_max[..self.key_bytes]) {
            PointRelation::CellOutsideQuery => Ok(()),
            PointRelation::CellInsideQuery => {
                for leaf_idx in leaf_start..leaf_start + subtree_leaves {
                    let leaf_bytes = self.leaf_slice(leaf_idx)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    for &doc_id in docs_scratch.iter() {
                        visit_inside(doc_id);
                    }
                }
                Ok(())
            }
            PointRelation::CellCrossesQuery => {
                if subtree_leaves == 1 {
                    let leaf_bytes = self.leaf_slice(leaf_start)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    let cpl = usize::from(header.common_prefix_len);
                    let suffix_len = self.key_bytes - cpl;
                    let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
                    let prefix_end = doc_end + cpl;
                    let prefix = &leaf_bytes[doc_end..prefix_end];
                    let suffixes =
                        &leaf_bytes[prefix_end..prefix_end + docs_scratch.len() * suffix_len];

                    let mut key_buf = [0u8; BKD_KEY_BYTES_ND_MAX];
                    key_buf[..cpl].copy_from_slice(prefix);

                    for (idx, &doc_id) in docs_scratch.iter().enumerate() {
                        if suffix_len > 0 {
                            let s = idx * suffix_len;
                            key_buf[cpl..self.key_bytes]
                                .copy_from_slice(&suffixes[s..s + suffix_len]);
                        }
                        visit_point(doc_id, &key_buf[..self.key_bytes]);
                    }
                    return Ok(());
                }
                let (split_dim, split_val) = self.node_split(node_id);
                let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
                let start = split_dim * self.bpd;
                let end = start + self.bpd;
                let mut left_max = sub_max;
                left_max[start..end].copy_from_slice(split_val);
                let mut right_min = sub_min;
                right_min[start..end].copy_from_slice(split_val);
                self.visit_nd_all(
                    node_id * 2,
                    leaf_start,
                    left_leaves,
                    sub_min,
                    left_max,
                    relate_cell,
                    visit_inside,
                    visit_point,
                    stack_blocks,
                    docs_scratch,
                )?;
                self.visit_nd_all(
                    node_id * 2 + 1,
                    leaf_start + left_leaves,
                    right_leaves,
                    right_min,
                    sub_max,
                    relate_cell,
                    visit_inside,
                    visit_point,
                    stack_blocks,
                    docs_scratch,
                )
            }
        }
    }

    /// Visits every `(doc_id, key)` inside `[base_doc, base_doc + 1024)` whose cell is not
    /// `CellOutsideQuery`.
    pub fn visit_points_window_1024<R, F>(
        &self,
        base_doc: u32,
        mut relate_cell: R,
        mut visit_point: F,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        F: FnMut(u32, &[u8]),
    {
        if self.leaf_count == 0 {
            return Ok(());
        }
        let base = u64::from(base_doc);
        let window_end = base + u64::from(SELECTION_MASK_DOCS);
        let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
        let mut docs_scratch = Vec::new();
        self.visit_nd_points_window(
            1,
            0,
            self.leaf_count,
            self.root_min,
            self.root_max,
            base,
            window_end,
            &mut relate_cell,
            &mut visit_point,
            &mut stack_blocks,
            &mut docs_scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_nd_points_window<R, F>(
        &self,
        node_id: usize,
        leaf_start: usize,
        subtree_leaves: usize,
        sub_min: [u8; BKD_KEY_BYTES_ND_MAX],
        sub_max: [u8; BKD_KEY_BYTES_ND_MAX],
        base: u64,
        window_end: u64,
        relate_cell: &mut R,
        visit_point: &mut F,
        stack_blocks: &mut [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
        docs_scratch: &mut Vec<u32>,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        F: FnMut(u32, &[u8]),
    {
        if relate_cell(&sub_min[..self.key_bytes], &sub_max[..self.key_bytes])
            == PointRelation::CellOutsideQuery
        {
            return Ok(());
        }
        if subtree_leaves == 1 {
            let leaf_bytes = self.leaf_slice(leaf_start)?;
            let header = self.decode_leaf_header(leaf_bytes)?;
            if u64::from(header.max_doc_id) < base || u64::from(header.min_doc_id) >= window_end {
                return Ok(());
            }
            self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
            let cpl = usize::from(header.common_prefix_len);
            let suffix_len = self.key_bytes - cpl;
            let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
            let prefix_end = doc_end + cpl;
            let prefix = &leaf_bytes[doc_end..prefix_end];
            let suffixes = &leaf_bytes[prefix_end..prefix_end + docs_scratch.len() * suffix_len];

            let mut key_buf = [0u8; BKD_KEY_BYTES_ND_MAX];
            key_buf[..cpl].copy_from_slice(prefix);

            for (idx, &doc_id) in docs_scratch.iter().enumerate() {
                let d = u64::from(doc_id);
                if d < base || d >= window_end {
                    continue;
                }
                if suffix_len > 0 {
                    let s = idx * suffix_len;
                    key_buf[cpl..self.key_bytes].copy_from_slice(&suffixes[s..s + suffix_len]);
                }
                visit_point(doc_id, &key_buf[..self.key_bytes]);
            }
            return Ok(());
        }
        let (split_dim, split_val) = self.node_split(node_id);
        let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
        let start = split_dim * self.bpd;
        let end = start + self.bpd;
        let mut left_max = sub_max;
        left_max[start..end].copy_from_slice(split_val);
        let mut right_min = sub_min;
        right_min[start..end].copy_from_slice(split_val);
        self.visit_nd_points_window(
            node_id * 2,
            leaf_start,
            left_leaves,
            sub_min,
            left_max,
            base,
            window_end,
            relate_cell,
            visit_point,
            stack_blocks,
            docs_scratch,
        )?;
        self.visit_nd_points_window(
            node_id * 2 + 1,
            leaf_start + left_leaves,
            right_leaves,
            right_min,
            sub_max,
            base,
            window_end,
            relate_cell,
            visit_point,
            stack_blocks,
            docs_scratch,
        )
    }

    /// Evaluates a 16-byte [`IpRange`] query into `out`.
    pub fn intersect_ip_range_bitset(
        &self,
        range: &IpRange,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if self.key_kind != BkdNdKeyKind::Ip {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id(),
                expected: self.key_kind,
                actual: BkdNdKeyKind::Ip,
            });
        }
        if range.is_empty() {
            return Ok(BkdQueryStats::default());
        }
        let q_lo = u128::from_be_bytes(range.min);
        let q_hi = u128::from_be_bytes(range.max);
        self.intersect_query_bitset(
            |min_b, max_b| {
                let c_lo = u128::from_be_bytes(min_b[..16].try_into().expect("16B"));
                let c_hi = u128::from_be_bytes(max_b[..16].try_into().expect("16B"));
                if c_hi < q_lo || c_lo > q_hi {
                    PointRelation::CellOutsideQuery
                } else if c_lo >= q_lo && c_hi <= q_hi {
                    PointRelation::CellInsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let k = u128::from_be_bytes(key[..16].try_into().expect("16B"));
                k >= q_lo && k <= q_hi
            },
            out,
        )
    }

    /// Evaluates a 2D [`GeoBoundingBox`] query (including dateline-crossing boxes) into `out`.
    pub fn intersect_geo_bbox_bitset(
        &self,
        bbox: &GeoBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if self.key_kind != BkdNdKeyKind::GeoPoint {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id(),
                expected: self.key_kind,
                actual: BkdNdKeyKind::GeoPoint,
            });
        }
        let mut total = BkdQueryStats::default();
        let before = out.count_ones();
        for part in bbox.split_dateline() {
            let (q_min, q_max) = part.to_quantized_bounds()?;
            let s = self.intersect_2d_u32_bitset(q_min, q_max, out)?;
            total.leaves_visited += s.leaves_visited;
            total.leaves_inside += s.leaves_inside;
            total.leaves_crossed += s.leaves_crossed;
            total.points_compared += s.points_compared;
        }
        total.docs_matched = u64::from(out.count_ones() - before);
        Ok(total)
    }

    /// Evaluates a 2D [`XyBoundingBox`] query into `out`.
    pub fn intersect_xy_bbox_bitset(
        &self,
        bbox: &XyBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if self.key_kind != BkdNdKeyKind::XyPoint {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id(),
                expected: self.key_kind,
                actual: BkdNdKeyKind::XyPoint,
            });
        }
        let (q_min, q_max) = bbox.to_ordered_bounds()?;
        self.intersect_2d_u32_bitset(q_min, q_max, out)
    }

    fn intersect_2d_u32_bitset(
        &self,
        q_min: [u32; 2],
        q_max: [u32; 2],
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        self.intersect_query_bitset(
            |min_b, max_b| {
                let c_min0 = read_u32_be(min_b, 0);
                let c_min1 = read_u32_be(min_b, 4);
                let c_max0 = read_u32_be(max_b, 0);
                let c_max1 = read_u32_be(max_b, 4);
                if c_max0 < q_min[0] || c_min0 > q_max[0] || c_max1 < q_min[1] || c_min1 > q_max[1]
                {
                    PointRelation::CellOutsideQuery
                } else if c_min0 >= q_min[0]
                    && c_max0 <= q_max[0]
                    && c_min1 >= q_min[1]
                    && c_max1 <= q_max[1]
                {
                    PointRelation::CellInsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let d0 = read_u32_be(key, 0);
                let d1 = read_u32_be(key, 4);
                d0 >= q_min[0] && d0 <= q_max[0] && d1 >= q_min[1] && d1 <= q_max[1]
            },
            out,
        )
    }

    /// Evaluates a 4D bounding-box overlap query over a [`BkdNdKeyKind::GeoShape`] field
    /// (automatically splitting dateline-crossing query boxes).
    pub fn intersect_geo_shape_bbox_bitset(
        &self,
        bbox: &GeoBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if self.key_kind != BkdNdKeyKind::GeoShape {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id(),
                expected: self.key_kind,
                actual: BkdNdKeyKind::GeoShape,
            });
        }
        let mut total = BkdQueryStats::default();
        let before = out.count_ones();
        for part in bbox.split_dateline() {
            let q_min0 = quantize_lat(part.min_lat)?;
            let q_min1 = quantize_lon(part.min_lon)?;
            let q_max0 = quantize_lat(part.max_lat)?;
            let q_max1 = quantize_lon(part.max_lon)?;
            let s = self.intersect_4d_overlap_bitset(q_min0, q_min1, q_max0, q_max1, out)?;
            total.leaves_visited += s.leaves_visited;
            total.leaves_inside += s.leaves_inside;
            total.leaves_crossed += s.leaves_crossed;
            total.points_compared += s.points_compared;
        }
        total.docs_matched = u64::from(out.count_ones() - before);
        Ok(total)
    }

    /// Evaluates a 4D bounding-box overlap query over a [`BkdNdKeyKind::XyShape`] field.
    pub fn intersect_xy_shape_bbox_bitset(
        &self,
        bbox: &XyBoundingBox,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        if self.key_kind != BkdNdKeyKind::XyShape {
            return Err(BkdError::NdKeyKindMismatch {
                field_id: self.field_id(),
                expected: self.key_kind,
                actual: BkdNdKeyKind::XyShape,
            });
        }
        let q_min0 = encode_f32_ordered(bbox.min_x).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "min_x is NaN".to_owned(),
        })?;
        let q_min1 = encode_f32_ordered(bbox.min_y).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "min_y is NaN".to_owned(),
        })?;
        let q_max0 = encode_f32_ordered(bbox.max_x).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "max_x is NaN".to_owned(),
        })?;
        let q_max1 = encode_f32_ordered(bbox.max_y).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "max_y is NaN".to_owned(),
        })?;
        self.intersect_4d_overlap_bitset(q_min0, q_min1, q_max0, q_max1, out)
    }

    /// 4D shape bbox overlap test where each indexed key is `(min_0, min_1, max_0, max_1)`:
    /// overlaps query box `[q_min0, q_max0] x [q_min1, q_max1]` iff
    /// `max_0 >= q_min0 && min_0 <= q_max0 && max_1 >= q_min1 && min_1 <= q_max1`.
    fn intersect_4d_overlap_bitset(
        &self,
        q_min0: u32,
        q_min1: u32,
        q_max0: u32,
        q_max1: u32,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        self.intersect_query_bitset(
            |min_b, max_b| {
                // min_b holds cell lower bound on each dim (min_0_lo, min_1_lo, max_0_lo, max_1_lo)
                // max_b holds cell upper bound on each dim (min_0_hi, min_1_hi, max_0_hi, max_1_hi)
                let min0_lo = read_u32_be(min_b, 0);
                let min1_lo = read_u32_be(min_b, 4);
                let max0_lo = read_u32_be(min_b, 8);
                let max1_lo = read_u32_be(min_b, 12);

                let min0_hi = read_u32_be(max_b, 0);
                let min1_hi = read_u32_be(max_b, 4);
                let max0_hi = read_u32_be(max_b, 8);
                let max1_hi = read_u32_be(max_b, 12);

                if max0_hi < q_min0 || min0_lo > q_max0 || max1_hi < q_min1 || min1_lo > q_max1 {
                    PointRelation::CellOutsideQuery
                } else if max0_lo >= q_min0
                    && min0_hi <= q_max0
                    && max1_lo >= q_min1
                    && min1_hi <= q_max1
                {
                    PointRelation::CellInsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let min0 = read_u32_be(key, 0);
                let min1 = read_u32_be(key, 4);
                let max0 = read_u32_be(key, 8);
                let max1 = read_u32_be(key, 12);
                max0 >= q_min0 && min0 <= q_max0 && max1 >= q_min1 && min1 <= q_max1
            },
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_nd_bitset<R, M>(
        &self,
        node_id: usize,
        leaf_start: usize,
        subtree_leaves: usize,
        sub_min: [u8; BKD_KEY_BYTES_ND_MAX],
        sub_max: [u8; BKD_KEY_BYTES_ND_MAX],
        relate_cell: &mut R,
        match_point: &mut M,
        out: &mut FixedBitset,
        bitset_len: u32,
        stack_blocks: &mut [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
        docs_scratch: &mut Vec<u32>,
        stats: &mut BkdQueryStats,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        match relate_cell(&sub_min[..self.key_bytes], &sub_max[..self.key_bytes]) {
            PointRelation::CellOutsideQuery => Ok(()),
            PointRelation::CellInsideQuery => {
                // Short-circuit: decode only SIMD-BP128 doc_ids, never touch key suffixes!
                for leaf_idx in leaf_start..leaf_start + subtree_leaves {
                    let leaf_bytes = self.leaf_slice(leaf_idx)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    stats.leaves_visited += 1;
                    stats.leaves_inside += 1;
                    if header.max_doc_id >= bitset_len {
                        return Err(BkdError::DocIdOutOfBounds {
                            doc_id: header.max_doc_id,
                            bitset_len,
                        });
                    }
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    for &doc_id in docs_scratch.iter() {
                        if doc_id >= bitset_len {
                            return Err(BkdError::DocIdOutOfBounds { doc_id, bitset_len });
                        }
                        out.set(doc_id);
                    }
                }
                Ok(())
            }
            PointRelation::CellCrossesQuery => {
                if subtree_leaves == 1 {
                    let leaf_bytes = self.leaf_slice(leaf_start)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    stats.leaves_visited += 1;
                    stats.leaves_crossed += 1;
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    let cpl = usize::from(header.common_prefix_len);
                    let suffix_len = self.key_bytes - cpl;
                    let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
                    let prefix_end = doc_end + cpl;
                    let prefix = &leaf_bytes[doc_end..prefix_end];
                    let suffixes =
                        &leaf_bytes[prefix_end..prefix_end + docs_scratch.len() * suffix_len];

                    let mut key_buf = [0u8; BKD_KEY_BYTES_ND_MAX];
                    key_buf[..cpl].copy_from_slice(prefix);
                    stats.points_compared += docs_scratch.len() as u64;

                    for (idx, &doc_id) in docs_scratch.iter().enumerate() {
                        if suffix_len > 0 {
                            let s = idx * suffix_len;
                            key_buf[cpl..self.key_bytes]
                                .copy_from_slice(&suffixes[s..s + suffix_len]);
                        }
                        if match_point(&key_buf[..self.key_bytes]) {
                            if doc_id >= bitset_len {
                                return Err(BkdError::DocIdOutOfBounds { doc_id, bitset_len });
                            }
                            out.set(doc_id);
                        }
                    }
                    return Ok(());
                }

                let (split_dim, split_val) = self.node_split(node_id);
                let dim_start = split_dim * self.bpd;
                let dim_end = dim_start + self.bpd;

                let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
                let mut left_max = sub_max;
                left_max[dim_start..dim_end].copy_from_slice(split_val);
                let mut right_min = sub_min;
                right_min[dim_start..dim_end].copy_from_slice(split_val);

                self.visit_nd_bitset(
                    node_id * 2,
                    leaf_start,
                    left_leaves,
                    sub_min,
                    left_max,
                    relate_cell,
                    match_point,
                    out,
                    bitset_len,
                    stack_blocks,
                    docs_scratch,
                    stats,
                )?;
                self.visit_nd_bitset(
                    node_id * 2 + 1,
                    leaf_start + left_leaves,
                    right_leaves,
                    right_min,
                    sub_max,
                    relate_cell,
                    match_point,
                    out,
                    bitset_len,
                    stack_blocks,
                    docs_scratch,
                    stats,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_nd_window<R, M>(
        &self,
        node_id: usize,
        leaf_start: usize,
        subtree_leaves: usize,
        sub_min: [u8; BKD_KEY_BYTES_ND_MAX],
        sub_max: [u8; BKD_KEY_BYTES_ND_MAX],
        base: u64,
        window_end: u64,
        relate_cell: &mut R,
        match_point: &mut M,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        stack_blocks: &mut [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
        docs_scratch: &mut Vec<u32>,
        stats: &mut BkdQueryStats,
    ) -> Result<(), BkdError>
    where
        R: FnMut(&[u8], &[u8]) -> PointRelation,
        M: FnMut(&[u8]) -> bool,
    {
        match relate_cell(&sub_min[..self.key_bytes], &sub_max[..self.key_bytes]) {
            PointRelation::CellOutsideQuery => Ok(()),
            PointRelation::CellInsideQuery => {
                for leaf_idx in leaf_start..leaf_start + subtree_leaves {
                    let leaf_bytes = self.leaf_slice(leaf_idx)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    if u64::from(header.max_doc_id) < base
                        || u64::from(header.min_doc_id) >= window_end
                    {
                        continue;
                    }
                    stats.leaves_visited += 1;
                    stats.leaves_inside += 1;
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    for &doc_id in docs_scratch.iter() {
                        let d = u64::from(doc_id);
                        if d >= base && d < window_end {
                            let rel = (d - base) as usize;
                            let word = &mut out_mask[rel >> 6];
                            let bit = 1_u64 << (rel & 63);
                            if (*word & bit) == 0 {
                                *word |= bit;
                                stats.docs_matched += 1;
                            }
                        }
                    }
                }
                Ok(())
            }
            PointRelation::CellCrossesQuery => {
                if subtree_leaves == 1 {
                    let leaf_bytes = self.leaf_slice(leaf_start)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    if u64::from(header.max_doc_id) < base
                        || u64::from(header.min_doc_id) >= window_end
                    {
                        return Ok(());
                    }
                    stats.leaves_visited += 1;
                    stats.leaves_crossed += 1;
                    self.decode_leaf_docs_into(header, leaf_bytes, stack_blocks, docs_scratch)?;
                    let cpl = usize::from(header.common_prefix_len);
                    let suffix_len = self.key_bytes - cpl;
                    let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
                    let prefix_end = doc_end + cpl;
                    let prefix = &leaf_bytes[doc_end..prefix_end];
                    let suffixes =
                        &leaf_bytes[prefix_end..prefix_end + docs_scratch.len() * suffix_len];

                    let mut key_buf = [0u8; BKD_KEY_BYTES_ND_MAX];
                    key_buf[..cpl].copy_from_slice(prefix);
                    stats.points_compared += docs_scratch.len() as u64;

                    for (idx, &doc_id) in docs_scratch.iter().enumerate() {
                        let d = u64::from(doc_id);
                        if d < base || d >= window_end {
                            continue;
                        }
                        if suffix_len > 0 {
                            let s = idx * suffix_len;
                            key_buf[cpl..self.key_bytes]
                                .copy_from_slice(&suffixes[s..s + suffix_len]);
                        }
                        if match_point(&key_buf[..self.key_bytes]) {
                            let rel = (d - base) as usize;
                            let word = &mut out_mask[rel >> 6];
                            let bit = 1_u64 << (rel & 63);
                            if (*word & bit) == 0 {
                                *word |= bit;
                                stats.docs_matched += 1;
                            }
                        }
                    }
                    return Ok(());
                }

                let (split_dim, split_val) = self.node_split(node_id);
                let dim_start = split_dim * self.bpd;
                let dim_end = dim_start + self.bpd;

                let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
                let mut left_max = sub_max;
                left_max[dim_start..dim_end].copy_from_slice(split_val);
                let mut right_min = sub_min;
                right_min[dim_start..dim_end].copy_from_slice(split_val);

                self.visit_nd_window(
                    node_id * 2,
                    leaf_start,
                    left_leaves,
                    sub_min,
                    left_max,
                    base,
                    window_end,
                    relate_cell,
                    match_point,
                    out_mask,
                    stack_blocks,
                    docs_scratch,
                    stats,
                )?;
                self.visit_nd_window(
                    node_id * 2 + 1,
                    leaf_start + left_leaves,
                    right_leaves,
                    right_min,
                    sub_max,
                    base,
                    window_end,
                    relate_cell,
                    match_point,
                    out_mask,
                    stack_blocks,
                    docs_scratch,
                    stats,
                )
            }
        }
    }

    #[inline]
    fn node_split(&self, node_id: usize) -> (usize, &'a [u8]) {
        let base = BKD_INNER_HEADER_LEN + self.key_bytes * 2;
        let pos = base + (node_id - 1) * self.node_len;
        let split_dim = usize::from(self.inner_bytes[pos]);
        let split_val = &self.inner_bytes[pos + 1..pos + self.node_len];
        (split_dim, split_val)
    }

    #[inline]
    fn leaf_offset_bytes(&self, leaf_idx: usize) -> usize {
        let table_base =
            BKD_INNER_HEADER_LEN + self.key_bytes * 2 + (self.leaf_count - 1) * self.node_len;
        let pos = table_base + leaf_idx * 4;
        let units = u32::from_le_bytes([
            self.inner_bytes[pos],
            self.inner_bytes[pos + 1],
            self.inner_bytes[pos + 2],
            self.inner_bytes[pos + 3],
        ]);
        (units as usize) * BKD_LEAF_ALIGN
    }

    #[inline]
    fn leaf_slice(&self, leaf_idx: usize) -> Result<&'a [u8], BkdError> {
        let start = self.leaf_offset_bytes(leaf_idx);
        let end = if leaf_idx + 1 < self.leaf_count {
            self.leaf_offset_bytes(leaf_idx + 1)
        } else {
            self.leaves_bytes.len()
        };
        if start >= end || end > self.leaves_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!("invalid ND leaf span {start}..{end}"),
            });
        }
        Ok(&self.leaves_bytes[start..end])
    }

    #[inline]
    fn decode_leaf_header(&self, leaf_bytes: &'a [u8]) -> Result<BkdLeafHeader, BkdError> {
        let header = BkdLeafHeader::decode_slice_for_key_len(leaf_bytes, self.key_bytes)?;
        let n = usize::from(header.point_count);
        if n > usize::from(self.entry.max_points_in_leaf) {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "ND leaf point_count {n} exceeds max_points_in_leaf {}",
                    self.entry.max_points_in_leaf
                ),
            });
        }
        let cpl = usize::from(header.common_prefix_len);
        let suffix_len = self.key_bytes - cpl;
        let unpadded = BKD_LEAF_HEADER_LEN
            .checked_add(header.doc_stream_len as usize)
            .and_then(|v| v.checked_add(cpl))
            .and_then(|v| v.checked_add(n * suffix_len))
            .ok_or(BkdError::LayoutOverflow {
                reason: "ND leaf payload length overflow",
            })?;
        if unpadded.next_multiple_of(BKD_LEAF_ALIGN) != leaf_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "ND leaf length mismatch: expected {}, got {}",
                    unpadded.next_multiple_of(BKD_LEAF_ALIGN),
                    leaf_bytes.len()
                ),
            });
        }
        Ok(header)
    }

    fn decode_leaf_docs_into(
        &self,
        header: BkdLeafHeader,
        leaf_bytes: &'a [u8],
        stack_blocks: &mut [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
        out_docs: &mut Vec<u32>,
    ) -> Result<(), BkdError> {
        let n = usize::from(header.point_count);
        let num_full = n / BLOCK_LEN;
        let rem = n % BLOCK_LEN;
        let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
        let doc_stream = &leaf_bytes[BKD_LEAF_HEADER_LEN..doc_end];
        if doc_stream.len() < num_full {
            return Err(BkdError::CorruptLeaf {
                reason: "ND doc_stream shorter than bit_width header bytes".to_owned(),
            });
        }
        let bit_widths = &doc_stream[..num_full];
        let packed_bytes = &doc_stream[num_full..];

        out_docs.clear();
        out_docs.reserve(n);

        let mut prev_doc = header.min_doc_id;
        let mut consumed = 0usize;

        if num_full > 0 {
            if num_full <= STACK_BP128_BLOCKS {
                consumed = self.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut stack_blocks[..num_full],
                )?;
                for block in &stack_blocks[..num_full] {
                    out_docs.extend_from_slice(block);
                }
                prev_doc = stack_blocks[num_full - 1][BLOCK_LEN - 1];
            } else {
                let mut heap_blocks = vec![[0u32; BLOCK_LEN]; num_full];
                consumed = self.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut heap_blocks,
                )?;
                for block in &heap_blocks {
                    out_docs.extend_from_slice(block);
                }
                prev_doc = heap_blocks[num_full - 1][BLOCK_LEN - 1];
            }
        }

        let mut pos = consumed;
        for _ in 0..rem {
            let (delta, used) = decode_varint_u32(&packed_bytes[pos..])?;
            pos += used;
            let doc_id = prev_doc
                .checked_add(delta)
                .ok_or_else(|| BkdError::CorruptLeaf {
                    reason: "varint tail doc_id overflow".to_owned(),
                })?;
            out_docs.push(doc_id);
            prev_doc = doc_id;
        }

        if pos != packed_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "trailing bytes in ND leaf doc_stream: consumed {pos}, len {}",
                    packed_bytes.len()
                ),
            });
        }
        if out_docs[0] != header.min_doc_id || prev_doc != header.max_doc_id {
            return Err(BkdError::CorruptLeaf {
                reason: "decoded ND doc_id bounds do not match leaf header".to_owned(),
            });
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_nd_inner_tree(
    entry: &BkdFieldDirEntry,
    inner_bytes: &[u8],
    leaves_bytes: &[u8],
    verify: Verify,
    num_dims: usize,
    bpd: usize,
    key_bytes: usize,
    node_len: usize,
    root_min: &mut [u8; BKD_KEY_BYTES_ND_MAX],
    root_max: &mut [u8; BKD_KEY_BYTES_ND_MAX],
) -> Result<usize, BkdError> {
    let field_id = entry.field_id();
    if !leaves_bytes.len().is_multiple_of(BKD_LEAF_ALIGN) || leaves_bytes.is_empty() {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: "ND leaves region must be non-empty and 64B-aligned".to_owned(),
        });
    }
    let header_len = BKD_INNER_HEADER_LEN + key_bytes * 2;
    if inner_bytes.len() < header_len {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: "ND inner index shorter than header + root bounds".to_owned(),
        });
    }
    let leaf_count = u32::from_le_bytes([
        inner_bytes[0],
        inner_bytes[1],
        inner_bytes[2],
        inner_bytes[3],
    ]) as usize;
    if leaf_count == 0 {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: "ND leaf_count must be >= 1 for non-empty field".to_owned(),
        });
    }
    root_min[..key_bytes]
        .copy_from_slice(&inner_bytes[BKD_INNER_HEADER_LEN..BKD_INNER_HEADER_LEN + key_bytes]);
    root_max[..key_bytes].copy_from_slice(
        &inner_bytes[BKD_INNER_HEADER_LEN + key_bytes..BKD_INNER_HEADER_LEN + key_bytes * 2],
    );
    for d in 0..num_dims {
        let s = d * bpd;
        let e = s + bpd;
        if root_min[s..e].cmp(&root_max[s..e]) == Ordering::Greater {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!("ND root_min exceeds root_max on dim {d}"),
            });
        }
    }
    let expected_inner_len = header_len
        .checked_add((leaf_count - 1).checked_mul(node_len).ok_or_else(|| {
            BkdError::CorruptInnerTree {
                field_id,
                reason: "ND inner node table overflow".to_owned(),
            }
        })?)
        .and_then(|v| v.checked_add(leaf_count.checked_mul(4)?))
        .ok_or_else(|| BkdError::CorruptInnerTree {
            field_id,
            reason: "ND inner index length overflow".to_owned(),
        })?;
    if inner_bytes.len() != expected_inner_len {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: format!(
                "ND inner index length mismatch: expected {expected_inner_len}, got {}",
                inner_bytes.len()
            ),
        });
    }

    if verify == Verify::Lengths {
        return Ok(leaf_count);
    }

    // Validate split_dim and leaf offsets.
    let node_base = header_len;
    for node_idx in 0..leaf_count - 1 {
        let split_dim = usize::from(inner_bytes[node_base + node_idx * node_len]);
        if split_dim >= num_dims {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!("invalid ND split_dim {split_dim} for num_dims={num_dims}"),
            });
        }
    }
    let table_base = header_len + (leaf_count - 1) * node_len;
    let total_units = leaves_bytes.len() / BKD_LEAF_ALIGN;
    let mut prev_units: Option<usize> = None;
    for idx in 0..leaf_count {
        let pos = table_base + idx * 4;
        let units = u32::from_le_bytes([
            inner_bytes[pos],
            inner_bytes[pos + 1],
            inner_bytes[pos + 2],
            inner_bytes[pos + 3],
        ]) as usize;
        if idx == 0 && units != 0 {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!("first ND leaf offset must be 0, got {units}"),
            });
        }
        if let Some(prev) = prev_units
            && units <= prev
        {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!("ND leaf offsets not strictly increasing at leaf {idx}"),
            });
        }
        if units >= total_units {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!("ND leaf {idx} offset {units} exceeds total units {total_units}"),
            });
        }
        prev_units = Some(units);
    }

    Ok(leaf_count)
}

#[inline]
fn read_u32_be(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let target = buf.len().next_multiple_of(align);
    if target > buf.len() {
        buf.resize(target, 0u8);
    }
}

#[inline]
fn validate_doc_id(doc_id: u32) -> Result<(), BkdError> {
    if doc_id > MAX_QSEG_DOC_COUNT {
        return Err(BkdError::DocIdExceedsLimit { doc_id });
    }
    Ok(())
}
