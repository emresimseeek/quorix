//! Zero-copy Section 5 (`BKD_POINTS`) reader with `CELL_INSIDE_QUERY` fast paths and full
//! integrity validation.
//!
//! Strictly 100% safe Rust.

use quorix_common::{
    BitsetView, FieldId, FixedBitset, QuorixError, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS,
};

use crate::bkd::format::{
    BKD_FIELD_DIR_ENTRY_LEN, BKD_INNER_HEADER_LEN, BKD_INNER_NODE_LEN, BKD_LEAF_ALIGN,
    BKD_LEAF_HEADER_LEN, BKD_SECTION_HEADER_LEN, BkdError, BkdFieldDirEntry, BkdLeafHeader,
    BkdSectionHeader, compute_field_xxh3_64,
};
use crate::bkd::keys::{BKD_KEY_BYTES_1D, BkdKeyKind, BkdRangeQuery, BkdRelation};
use crate::bkd::nd::BkdNdFieldReader;
use crate::bkd::writer::split_leaf_counts;
use crate::postings::{BLOCK_LEN, Bp128Codec, decode_varint_u32};
use crate::qseg::{QsegReader, SectionKind};

const STACK_BP128_BLOCKS: usize = 4;

/// Execution telemetry returned by BKD range queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BkdQueryStats {
    /// Total leaf blocks visited (sum of `leaves_inside` and `leaves_crossed`).
    pub leaves_visited: u64,
    /// Leaves fully contained in the query range (`CELL_INSIDE_QUERY`; key bytes untouched).
    pub leaves_inside: u64,
    /// Leaves partially overlapping the query range (`CELL_CROSSES_QUERY`; keys evaluated).
    pub leaves_crossed: u64,
    /// Individual points whose key bytes were compared against the query bounds (`0` on pure
    /// `CELL_INSIDE_QUERY` traversals).
    pub points_compared: u64,
    /// Distinct documents newly matched in bitset/window queries, or total matching points in
    /// [`BkdFieldReader::count_range_with_stats`].
    pub docs_matched: u64,
}

#[derive(Debug, Clone, Copy)]
struct QueryBounds {
    lo: u64,
    hi: u64,
    span: u64,
}

impl QueryBounds {
    #[inline]
    const fn new(lo: u64, hi: u64) -> Self {
        Self {
            lo,
            hi,
            span: hi - lo,
        }
    }

    #[inline]
    const fn matches(self, key: u64) -> bool {
        key.wrapping_sub(self.lo) <= self.span
    }
}

/// Zero-copy reader over a `.qseg` Section 5 (`BKD_POINTS`) payload.
#[derive(Debug, Clone)]
pub struct BkdSectionReader<'a> {
    bytes: &'a [u8],
    header: BkdSectionHeader,
    entries: Vec<BkdFieldDirEntry>,
}

impl<'a> BkdSectionReader<'a> {
    /// Parses and validates a Section 5 (`BKD_POINTS`) slice without copying field payloads.
    pub fn open(bytes: &'a [u8]) -> Result<Self, BkdError> {
        let header = BkdSectionHeader::decode_slice(bytes)?;
        let dir_offset =
            usize::try_from(header.dir_offset).map_err(|_| BkdError::InvalidFieldBounds {
                field_id: 0,
                reason: "dir_offset exceeds usize",
            })?;
        if dir_offset < BKD_SECTION_HEADER_LEN || !dir_offset.is_multiple_of(8) {
            return Err(BkdError::InvalidFieldBounds {
                field_id: 0,
                reason: "invalid dir_offset alignment or placement",
            });
        }
        let field_count = header.field_count as usize;
        let dir_len =
            field_count
                .checked_mul(BKD_FIELD_DIR_ENTRY_LEN)
                .ok_or(BkdError::LayoutOverflow {
                    reason: "directory byte length overflow",
                })?;
        let dir_end = dir_offset
            .checked_add(dir_len)
            .ok_or(BkdError::LayoutOverflow {
                reason: "directory end offset overflow",
            })?;
        if dir_end > bytes.len() {
            return Err(BkdError::TruncatedData {
                context: "field directory",
                expected: dir_end,
                actual: bytes.len(),
            });
        }

        let mut entries = Vec::with_capacity(field_count);
        let mut prev_field_id: Option<u32> = None;
        for idx in 0..field_count {
            let start = dir_offset + idx * BKD_FIELD_DIR_ENTRY_LEN;
            let entry =
                BkdFieldDirEntry::decode_slice(&bytes[start..start + BKD_FIELD_DIR_ENTRY_LEN])?;
            if let Some(prev) = prev_field_id
                && entry.field_id <= prev
            {
                return Err(BkdError::UnsortedFieldDirectory {
                    prev,
                    next: entry.field_id,
                });
            }
            prev_field_id = Some(entry.field_id);
            validate_entry_spans(&entry, dir_end, bytes.len())?;
            entries.push(entry);
        }

        Ok(Self {
            bytes,
            header,
            entries,
        })
    }

    /// Opens Section 5 ([`SectionKind::BkdPoints`]) from a [`QsegReader`] without re-hashing the
    /// entire section payload.
    pub fn open_from_qseg(qseg: &'a QsegReader) -> Result<Self, BkdError> {
        let bytes = qseg
            .section_bytes(SectionKind::BkdPoints)
            .ok_or(BkdError::SectionNotFound)?;
        Self::open(bytes)
    }

    /// Verifies Section 5's `.qseg` footer `XXH3-64` checksum and opens a [`BkdSectionReader`].
    pub fn open_from_qseg_verified(qseg: &'a QsegReader) -> Result<Self, QuorixError> {
        let bytes = qseg.verify_section(SectionKind::BkdPoints)?;
        Self::open(bytes).map_err(QuorixError::from)
    }

    /// Returns the validated 32-byte [`BkdSectionHeader`].
    #[must_use]
    pub const fn header(&self) -> &BkdSectionHeader {
        &self.header
    }

    /// Returns the number of indexed fields in this section.
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns the sorted per-field directory entries.
    #[must_use]
    pub fn field_entries(&self) -> &[BkdFieldDirEntry] {
        &self.entries
    }

    /// Looks up `field_id` by binary search, verifies `field_xxh3_64`, and validates its inner
    /// tree structure.
    pub fn field(&self, field_id: FieldId) -> Result<Option<BkdFieldReader<'a>>, BkdError> {
        self.open_field_internal(field_id, Verify::Everything)
    }

    /// Looks up `field_id` by binary search and validates its inner tree structure without
    /// verifying `field_xxh3_64`.
    pub fn field_unverified(
        &self,
        field_id: FieldId,
    ) -> Result<Option<BkdFieldReader<'a>>, BkdError> {
        self.open_field_internal(field_id, Verify::Structure)
    }

    /// Looks up a multi-dimensional (`2D`/`4D`) or 16-byte (`ip`) field by binary search,
    /// verifies `field_xxh3_64`, and validates its inner tree structure.
    pub fn nd_field(&self, field_id: FieldId) -> Result<Option<BkdNdFieldReader<'a>>, BkdError> {
        self.open_nd_field_internal(field_id, Verify::Everything)
    }

    /// Looks up a multi-dimensional (`2D`/`4D`) or 16-byte (`ip`) field without verifying
    /// `field_xxh3_64`.
    pub fn nd_field_unverified(
        &self,
        field_id: FieldId,
    ) -> Result<Option<BkdNdFieldReader<'a>>, BkdError> {
        self.open_nd_field_internal(field_id, Verify::Structure)
    }

    /// Opens a field from a validated directory entry cached by the segment reader, skipping
    /// header/directory re-parsing and per-open directory allocation.
    pub(crate) fn open_entry_verified_before(
        bytes: &'a [u8],
        entry: BkdFieldDirEntry,
    ) -> Result<BkdFieldReader<'a>, BkdError> {
        let (inner_bytes, leaves_bytes) = Self::entry_regions(bytes, entry)?;
        BkdFieldReader::open_parts(entry, inner_bytes, leaves_bytes, Verify::Lengths)
    }

    /// Like [`Self::open_entry_verified_before`], for a multi-dimensional or `ip` field.
    pub(crate) fn open_nd_entry_verified_before(
        bytes: &'a [u8],
        entry: BkdFieldDirEntry,
    ) -> Result<BkdNdFieldReader<'a>, BkdError> {
        let (inner_bytes, leaves_bytes) = Self::entry_regions(bytes, entry)?;
        BkdNdFieldReader::open_parts(entry, inner_bytes, leaves_bytes, Verify::Lengths)
    }

    fn entry_regions(
        bytes: &'a [u8],
        entry: BkdFieldDirEntry,
    ) -> Result<(&'a [u8], &'a [u8]), BkdError> {
        if entry.point_count == 0 {
            return Ok((&bytes[0..0], &bytes[0..0]));
        }
        let inner_start = entry.inner_offset as usize;
        let inner_end =
            inner_start
                .checked_add(entry.inner_len as usize)
                .ok_or(BkdError::LayoutOverflow {
                    reason: "BKD inner slice overflow",
                })?;
        let leaves_start = entry.leaves_offset as usize;
        let leaves_end = leaves_start.checked_add(entry.leaves_len as usize).ok_or(
            BkdError::LayoutOverflow {
                reason: "BKD leaves slice overflow",
            },
        )?;
        let inner_bytes = bytes
            .get(inner_start..inner_end)
            .ok_or(BkdError::TruncatedData {
                context: "BKD inner region",
                expected: inner_end,
                actual: bytes.len(),
            })?;
        let leaves_bytes = bytes
            .get(leaves_start..leaves_end)
            .ok_or(BkdError::TruncatedData {
                context: "BKD leaves region",
                expected: leaves_end,
                actual: bytes.len(),
            })?;
        Ok((inner_bytes, leaves_bytes))
    }

    fn open_nd_field_internal(
        &self,
        field_id: FieldId,
        verify: Verify,
    ) -> Result<Option<BkdNdFieldReader<'a>>, BkdError> {
        let Ok(idx) = self
            .entries
            .binary_search_by_key(&field_id.as_u32(), |e| e.field_id)
        else {
            return Ok(None);
        };
        let entry = self.entries[idx];
        let (inner_bytes, leaves_bytes) = Self::entry_regions(self.bytes, entry)?;
        let reader = BkdNdFieldReader::open_parts(entry, inner_bytes, leaves_bytes, verify)?;
        Ok(Some(reader))
    }

    fn open_field_internal(
        &self,
        field_id: FieldId,
        verify: Verify,
    ) -> Result<Option<BkdFieldReader<'a>>, BkdError> {
        let Ok(idx) = self
            .entries
            .binary_search_by_key(&field_id.as_u32(), |e| e.field_id)
        else {
            return Ok(None);
        };
        let entry = self.entries[idx];
        let (inner_bytes, leaves_bytes) = Self::entry_regions(self.bytes, entry)?;
        let reader = BkdFieldReader::open_parts(entry, inner_bytes, leaves_bytes, verify)?;
        Ok(Some(reader))
    }
}

/// Zero-copy reader for a single 1D BKD-Tree field.
#[derive(Debug, Clone, Copy)]
pub struct BkdFieldReader<'a> {
    entry: BkdFieldDirEntry,
    key_kind: BkdKeyKind,
    leaf_count: usize,
    inner_bytes: &'a [u8],
    leaves_bytes: &'a [u8],
    codec: Bp128Codec,
}

impl<'a> BkdFieldReader<'a> {
    fn open_parts(
        entry: BkdFieldDirEntry,
        inner_bytes: &'a [u8],
        leaves_bytes: &'a [u8],
        verify: Verify,
    ) -> Result<Self, BkdError> {
        let key_kind = entry.key_kind()?;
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

        let leaf_count = if entry.point_count == 0 {
            if !inner_bytes.is_empty() || !leaves_bytes.is_empty() {
                return Err(BkdError::CorruptInnerTree {
                    field_id: entry.field_id(),
                    reason: "empty field must have zero-length inner and leaf regions".to_owned(),
                });
            }
            0
        } else {
            validate_inner_tree(&entry, inner_bytes, leaves_bytes, verify)?
        };

        Ok(Self {
            entry,
            key_kind,
            leaf_count,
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

    /// Returns the field's [`BkdKeyKind`].
    #[must_use]
    pub const fn key_kind(&self) -> BkdKeyKind {
        self.key_kind
    }

    /// Returns total indexed points (including multiple points per document).
    #[must_use]
    pub const fn point_count(&self) -> u64 {
        self.entry.point_count
    }

    /// Returns distinct documents containing at least one indexed point.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.entry.doc_count
    }

    /// Returns the number of leaf blocks in this tree (`0` if empty).
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.leaf_count
    }

    /// Returns the configured maximum points per leaf.
    #[must_use]
    pub const fn max_points_in_leaf(&self) -> usize {
        self.entry.max_points_in_leaf as usize
    }

    /// Returns the minimum sortable 8-byte Big-Endian key in this field.
    #[must_use]
    pub const fn min_packed(&self) -> [u8; BKD_KEY_BYTES_1D] {
        self.entry.min_packed
    }

    /// Returns the maximum sortable 8-byte Big-Endian key in this field.
    #[must_use]
    pub const fn max_packed(&self) -> [u8; BKD_KEY_BYTES_1D] {
        self.entry.max_packed
    }

    /// Returns the byte length of the packed inner-node index (including leaf offset table).
    #[must_use]
    pub const fn inner_len(&self) -> usize {
        self.inner_bytes.len()
    }

    /// Returns the byte length of the 64B-aligned leaf blocks.
    #[must_use]
    pub const fn leaves_len(&self) -> usize {
        self.leaves_bytes.len()
    }

    /// Returns the ratio `inner_len / (inner_len + leaves_len)` (`0.0` for empty fields).
    #[must_use]
    pub fn inner_index_ratio(&self) -> f64 {
        let total = self.inner_bytes.len() + self.leaves_bytes.len();
        if total == 0 {
            0.0
        } else {
            self.inner_bytes.len() as f64 / total as f64
        }
    }

    /// Returns `true` when every indexed document holds exactly one point.
    #[must_use]
    pub const fn is_single_valued(&self) -> bool {
        self.entry.point_count == self.entry.doc_count as u64
    }

    /// Returns the leftmost leaf index that may contain a sortable key `>= target`.
    /// Returns `0` when the tree is empty.
    #[must_use]
    pub fn find_first_leaf_ge(&self, target: u64) -> usize {
        if self.leaf_count <= 1 {
            return 0;
        }
        let mut node_id = 1_usize;
        let mut leaf_start = 0_usize;
        let mut subtree_leaves = self.leaf_count;
        while subtree_leaves > 1 {
            let split_val = self.node_split_value(node_id);
            let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
            if split_val >= target {
                node_id *= 2;
                subtree_leaves = left_leaves;
            } else {
                node_id = node_id * 2 + 1;
                leaf_start += left_leaves;
                subtree_leaves = right_leaves;
            }
        }
        leaf_start
    }

    /// Returns the rightmost leaf index that may contain a sortable key `<= target`.
    /// Returns `0` when the tree is empty.
    #[must_use]
    pub fn find_last_leaf_le(&self, target: u64) -> usize {
        if self.leaf_count <= 1 {
            return 0;
        }
        let mut node_id = 1_usize;
        let mut leaf_start = 0_usize;
        let mut subtree_leaves = self.leaf_count;
        while subtree_leaves > 1 {
            let split_val = self.node_split_value(node_id);
            let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
            if split_val <= target {
                node_id = node_id * 2 + 1;
                leaf_start += left_leaves;
                subtree_leaves = right_leaves;
            } else {
                node_id *= 2;
                subtree_leaves = left_leaves;
            }
        }
        leaf_start
    }

    /// Returns the inner-node split value `S` separating `left_leaf` (all keys `<= S`) from
    /// `left_leaf + 1` (all keys `>= S`), or `None` when `left_leaf + 1 >= self.leaf_count`.
    #[must_use]
    pub fn find_split_between(&self, left_leaf: usize) -> Option<u64> {
        if left_leaf + 1 >= self.leaf_count {
            return None;
        }
        let mut node_id = 1_usize;
        let mut leaf_start = 0_usize;
        let mut subtree_leaves = self.leaf_count;
        while subtree_leaves > 1 {
            let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
            let mid = leaf_start + left_leaves;
            if left_leaf + 1 == mid {
                return Some(self.node_split_value(node_id));
            }
            if left_leaf < mid {
                node_id *= 2;
                subtree_leaves = left_leaves;
            } else {
                node_id = node_id * 2 + 1;
                leaf_start = mid;
                subtree_leaves = right_leaves;
            }
        }
        None
    }

    /// Streams every `doc_id` whose indexed point satisfies `query` without allocating a bitset
    /// or decoding keys on `CELL_INSIDE_QUERY` leaves.
    pub fn for_each_doc_in_range(
        &self,
        query: &BkdRangeQuery,
        mut on_doc: impl FnMut(u32),
    ) -> Result<(), BkdError> {
        let Some((lo, hi)) = query.to_inclusive_u64() else {
            return Ok(());
        };
        if self.leaf_count == 0 {
            return Ok(());
        }
        let bounds = QueryBounds::new(lo, hi);
        let root_span = NodeSpan {
            node_id: 1,
            leaf_start: 0,
            subtree_leaves: self.leaf_count,
            subtree_points: self.entry.point_count,
            sub_min: u64::from_be_bytes(self.entry.min_packed),
            sub_max: u64::from_be_bytes(self.entry.max_packed),
        };
        let mut visitor = DocCallbackVisitor {
            docs: Vec::new(),
            on_doc: &mut on_doc,
        };
        self.visit_node(root_span, bounds, &mut visitor)
    }

    /// Decodes every point of leaf `leaf_idx` into `docs` and `keys` (index-aligned, replacing
    /// their contents) and returns the number of decoded points.
    ///
    /// Leaves are numbered in ascending key order: every key of leaf `i` is `<=` every key of
    /// leaf `i + 1`. Inside a leaf the points follow `(doc_id, key)` order, not key order.
    pub fn read_leaf_points(
        &self,
        leaf_idx: usize,
        docs: &mut Vec<u32>,
        keys: &mut Vec<u64>,
    ) -> Result<usize, BkdError> {
        if leaf_idx >= self.leaf_count {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "leaf {leaf_idx} out of range (leaf_count {})",
                    self.leaf_count
                ),
            });
        }
        let leaf_bytes = self.leaf_slice(leaf_idx)?;
        let header = self.decode_leaf_header(leaf_bytes)?;
        let (doc_stream, prefix, suffixes) = Self::leaf_doc_and_key_slices(header, leaf_bytes);
        self.decode_leaf_docs(header, doc_stream, docs)?;
        let prefix_base = Self::prefix_base(prefix);
        let suffix_len = BKD_KEY_BYTES_1D - usize::from(header.common_prefix_len);
        keys.clear();
        keys.reserve(docs.len());
        for_each_key_in_leaf(prefix_base, suffix_len, suffixes, docs.len(), |_, key| {
            keys.push(key);
        });
        Ok(docs.len())
    }

    /// Recomputes and verifies the streaming `XXH3-64` checksum over this field's inner index and
    /// leaf blocks.
    pub fn verify_checksum(&self) -> Result<(), BkdError> {
        let actual = compute_field_xxh3_64(self.inner_bytes, self.leaves_bytes);
        if actual != self.entry.field_xxh3_64 {
            return Err(BkdError::FieldChecksumMismatch {
                field_id: self.entry.field_id(),
                expected: self.entry.field_xxh3_64,
                actual,
            });
        }
        Ok(())
    }

    /// Evaluates `query`, OR-ing every matching `doc_id` into `out`.
    ///
    /// On `CELL_INSIDE_QUERY` subtrees/leaves, skips key decoding entirely and unpacks only
    /// `SIMD-BP128` delta-coded `doc_id` blocks.
    pub fn intersect_range_bitset(
        &self,
        query: &BkdRangeQuery,
        out: &mut FixedBitset,
    ) -> Result<BkdQueryStats, BkdError> {
        let mut stats = BkdQueryStats::default();
        let Some((lo, hi)) = query.to_inclusive_u64() else {
            return Ok(stats);
        };
        if self.leaf_count == 0 {
            return Ok(stats);
        }
        let bounds = QueryBounds::new(lo, hi);
        let root_span = NodeSpan {
            node_id: 1,
            leaf_start: 0,
            subtree_leaves: self.leaf_count,
            subtree_points: self.entry.point_count,
            sub_min: u64::from_be_bytes(self.entry.min_packed),
            sub_max: u64::from_be_bytes(self.entry.max_packed),
        };
        let bitset_len = out.len_bits();
        let mut visitor = BitsetVisitor::<false> {
            words: out.as_words_mut(),
            bitset_len,
            changed: 0,
            stack_blocks: [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
            stats: &mut stats,
        };
        self.visit_node(root_span, bounds, &mut visitor)?;
        let newly_set = visitor.changed;
        stats.docs_matched = newly_set;
        Ok(stats)
    }

    /// Builds the bitset of documents whose point lies in `query` by clearing the documents
    /// whose point lies outside it, starting from an all-ones bitset of `max_doc` bits.
    ///
    /// Returns `Ok(None)` (and the caller must use [`Self::intersect_range_bitset`]) unless all of
    /// the following hold: `doc_count == point_count == max_doc` (every document has exactly one
    /// point), at most `max_outside_points` points lie outside `query`, and the number of cleared
    /// bits equals the number of outside points. Only the points outside `query` are visited.
    pub fn intersect_range_bitset_by_complement(
        &self,
        query: &BkdRangeQuery,
        max_doc: u32,
        max_outside_points: u64,
    ) -> Result<Option<(FixedBitset, BkdQueryStats)>, BkdError> {
        let total = self.entry.point_count;
        if self.leaf_count == 0
            || max_doc == 0
            || total != u64::from(max_doc)
            || u64::from(self.entry.doc_count) != total
        {
            return Ok(None);
        }
        let Some((lo, hi)) = query.to_inclusive_u64() else {
            return Ok(None);
        };
        let matched = self.count_range(query)?;
        if matched > total {
            return Ok(None);
        }
        let outside = total - matched;
        if matched == 0 || outside > max_outside_points {
            return Ok(None);
        }
        let mut stats = BkdQueryStats::default();
        let mut out = FixedBitset::new_all_set(max_doc);
        let root_span = NodeSpan {
            node_id: 1,
            leaf_start: 0,
            subtree_leaves: self.leaf_count,
            subtree_points: total,
            sub_min: u64::from_be_bytes(self.entry.min_packed),
            sub_max: u64::from_be_bytes(self.entry.max_packed),
        };
        let mut visitor = BitsetVisitor::<true> {
            words: out.as_words_mut(),
            bitset_len: max_doc,
            changed: 0,
            stack_blocks: [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
            stats: &mut stats,
        };
        if lo > 0 {
            self.visit_node(root_span, QueryBounds::new(0, lo - 1), &mut visitor)?;
        }
        if hi < u64::MAX {
            self.visit_node(root_span, QueryBounds::new(hi + 1, u64::MAX), &mut visitor)?;
        }
        if visitor.changed != outside {
            return Ok(None);
        }
        stats.docs_matched = matched;
        Ok(Some((out, stats)))
    }

    /// Evaluates `query` for the 1024-doc micro-batch `[base_doc, base_doc + 1024)`, OR-ing
    /// matching relative doc bits into `out_mask`.
    ///
    /// Uses leaf `[min_doc_id, max_doc_id]` and BP128 block bounds to prune non-overlapping
    /// documents in O(1), and skips key decoding on `CELL_INSIDE_QUERY` leaves.
    pub fn intersect_range_window_1024(
        &self,
        query: &BkdRangeQuery,
        base_doc: u32,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<BkdQueryStats, BkdError> {
        let mut stats = BkdQueryStats::default();
        let Some((lo, hi)) = query.to_inclusive_u64() else {
            return Ok(stats);
        };
        if self.leaf_count == 0 {
            return Ok(stats);
        }
        let bounds = QueryBounds::new(lo, hi);
        let root_span = NodeSpan {
            node_id: 1,
            leaf_start: 0,
            subtree_leaves: self.leaf_count,
            subtree_points: self.entry.point_count,
            sub_min: u64::from_be_bytes(self.entry.min_packed),
            sub_max: u64::from_be_bytes(self.entry.max_packed),
        };
        let base = u64::from(base_doc);
        let mut visitor = WindowVisitor {
            base,
            window_end: base + u64::from(SELECTION_MASK_DOCS),
            out_mask,
            stack_blocks: [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
            stats: &mut stats,
        };
        self.visit_node(root_span, bounds, &mut visitor)?;
        Ok(stats)
    }

    /// Counts the total number of indexed points satisfying `query`.
    ///
    /// On `CELL_INSIDE_QUERY` subtrees, accumulates exact `subtree_points` in O(1) without
    /// touching leaf pages or decoding `doc_id`s or keys.
    pub fn count_range(&self, query: &BkdRangeQuery) -> Result<u64, BkdError> {
        let (count, _) = self.count_range_with_stats(query)?;
        Ok(count)
    }

    /// Variant of [`Self::count_range`] returning traversal telemetry alongside the point count.
    pub fn count_range_with_stats(
        &self,
        query: &BkdRangeQuery,
    ) -> Result<(u64, BkdQueryStats), BkdError> {
        let mut stats = BkdQueryStats::default();
        let Some((lo, hi)) = query.to_inclusive_u64() else {
            return Ok((0, stats));
        };
        if self.leaf_count == 0 {
            return Ok((0, stats));
        }
        let bounds = QueryBounds::new(lo, hi);
        let root_span = NodeSpan {
            node_id: 1,
            leaf_start: 0,
            subtree_leaves: self.leaf_count,
            subtree_points: self.entry.point_count,
            sub_min: u64::from_be_bytes(self.entry.min_packed),
            sub_max: u64::from_be_bytes(self.entry.max_packed),
        };
        let mut count = 0_u64;
        let mut visitor = CountVisitor {
            count: &mut count,
            stats: &mut stats,
        };
        self.visit_node(root_span, bounds, &mut visitor)?;
        stats.docs_matched = count;
        Ok((count, stats))
    }

    fn visit_node<V: LeafVisitor>(
        &self,
        span: NodeSpan,
        bounds: QueryBounds,
        visitor: &mut V,
    ) -> Result<(), BkdError> {
        match BkdRangeQuery::relate_u64_bounds(bounds.lo, bounds.hi, span.sub_min, span.sub_max) {
            BkdRelation::CellOutsideQuery => Ok(()),
            BkdRelation::CellInsideQuery => visitor.visit_inside_subtree(
                self,
                span.leaf_start,
                span.subtree_leaves,
                span.subtree_points,
            ),
            BkdRelation::CellCrossesQuery => {
                if span.subtree_leaves == 1 {
                    let leaf_bytes = self.leaf_slice(span.leaf_start)?;
                    let header = self.decode_leaf_header(leaf_bytes)?;
                    return visitor.visit_crossed(self, header, leaf_bytes, bounds);
                }
                let split_val = self.node_split_value(span.node_id);
                let (left_leaves, right_leaves) = split_leaf_counts(span.subtree_leaves);
                let left_points = (u128::from(span.subtree_points) * (left_leaves as u128))
                    .div_ceil(span.subtree_leaves as u128) as u64;
                let right_points = span.subtree_points - left_points;
                self.visit_node(
                    NodeSpan {
                        node_id: span.node_id * 2,
                        leaf_start: span.leaf_start,
                        subtree_leaves: left_leaves,
                        subtree_points: left_points,
                        sub_min: span.sub_min,
                        sub_max: split_val,
                    },
                    bounds,
                    visitor,
                )?;
                self.visit_node(
                    NodeSpan {
                        node_id: span.node_id * 2 + 1,
                        leaf_start: span.leaf_start + left_leaves,
                        subtree_leaves: right_leaves,
                        subtree_points: right_points,
                        sub_min: split_val,
                        sub_max: span.sub_max,
                    },
                    bounds,
                    visitor,
                )
            }
        }
    }

    #[inline]
    fn node_split_value(&self, node_id: usize) -> u64 {
        let pos = BKD_INNER_HEADER_LEN + (node_id - 1) * BKD_INNER_NODE_LEN + 1;
        let bytes: [u8; BKD_KEY_BYTES_1D] = self.inner_bytes[pos..pos + BKD_KEY_BYTES_1D]
            .try_into()
            .expect("validated inner node slice");
        u64::from_be_bytes(bytes)
    }

    #[inline]
    fn leaf_offset_bytes(&self, leaf_idx: usize) -> usize {
        let table_base = BKD_INNER_HEADER_LEN + (self.leaf_count - 1) * BKD_INNER_NODE_LEN;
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
                reason: format!("invalid leaf span {start}..{end}"),
            });
        }
        Ok(&self.leaves_bytes[start..end])
    }

    #[inline]
    fn decode_leaf_header(&self, leaf_bytes: &'a [u8]) -> Result<BkdLeafHeader, BkdError> {
        let header = BkdLeafHeader::decode_slice(leaf_bytes)?;
        let n = usize::from(header.point_count);
        if n > self.max_points_in_leaf() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "leaf point_count {n} exceeds max_points_in_leaf {}",
                    self.max_points_in_leaf()
                ),
            });
        }
        let cpl = usize::from(header.common_prefix_len);
        let suffix_len = BKD_KEY_BYTES_1D - cpl;
        let doc_stream_len = header.doc_stream_len as usize;
        let unpadded = BKD_LEAF_HEADER_LEN
            .checked_add(doc_stream_len)
            .and_then(|v| v.checked_add(cpl))
            .and_then(|v| v.checked_add(n * suffix_len))
            .ok_or(BkdError::LayoutOverflow {
                reason: "leaf payload length overflow",
            })?;
        let expected_padded = unpadded.next_multiple_of(BKD_LEAF_ALIGN);
        if expected_padded != leaf_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "leaf byte length mismatch: expected padded {expected_padded} (unpadded {unpadded}), got {}",
                    leaf_bytes.len()
                ),
            });
        }
        Ok(header)
    }

    #[inline]
    fn decode_leaf_docs(
        &self,
        header: BkdLeafHeader,
        doc_stream: &[u8],
        out_docs: &mut Vec<u32>,
    ) -> Result<(), BkdError> {
        let n = usize::from(header.point_count);
        let num_full = n / BLOCK_LEN;
        let rem = n % BLOCK_LEN;
        if doc_stream.len() < num_full {
            return Err(BkdError::CorruptLeaf {
                reason: "doc_stream shorter than bit_width header bytes".to_owned(),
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
                let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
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
                    "trailing bytes in leaf doc_stream: consumed {pos}, len {}",
                    packed_bytes.len()
                ),
            });
        }
        if out_docs[0] != header.min_doc_id || prev_doc != header.max_doc_id {
            return Err(BkdError::CorruptLeaf {
                reason: "decoded doc_id bounds do not match leaf header".to_owned(),
            });
        }
        Ok(())
    }

    #[inline]
    fn leaf_doc_and_key_slices(
        header: BkdLeafHeader,
        leaf_bytes: &'a [u8],
    ) -> (&'a [u8], &'a [u8], &'a [u8]) {
        let cpl = usize::from(header.common_prefix_len);
        let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
        let prefix_end = doc_end + cpl;
        let suffix_end = prefix_end + usize::from(header.point_count) * (BKD_KEY_BYTES_1D - cpl);
        (
            &leaf_bytes[BKD_LEAF_HEADER_LEN..doc_end],
            &leaf_bytes[doc_end..prefix_end],
            &leaf_bytes[prefix_end..suffix_end],
        )
    }

    #[inline]
    fn prefix_base(prefix_bytes: &[u8]) -> u64 {
        let mut buf = [0u8; BKD_KEY_BYTES_1D];
        buf[..prefix_bytes.len()].copy_from_slice(prefix_bytes);
        u64::from_be_bytes(buf)
    }
}

#[derive(Debug, Clone, Copy)]
struct NodeSpan {
    node_id: usize,
    leaf_start: usize,
    subtree_leaves: usize,
    subtree_points: u64,
    sub_min: u64,
    sub_max: u64,
}

trait LeafVisitor {
    fn visit_inside_subtree(
        &mut self,
        reader: &BkdFieldReader<'_>,
        leaf_start: usize,
        subtree_leaves: usize,
        subtree_points: u64,
    ) -> Result<(), BkdError>;

    fn visit_crossed(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
        bounds: QueryBounds,
    ) -> Result<(), BkdError>;
}

/// Applies `doc_ids` to `words`: sets the bits when `CLEAR` is `false`, clears them when it is
/// `true`. Returns how many bits changed value. Fails with [`BkdError::DocIdOutOfBounds`] for the
/// first id `>= bitset_len` without touching `words`.
///
/// Ids need not be sorted; consecutive ids that share a word are folded into one store.
#[inline]
fn apply_doc_ids<const CLEAR: bool>(
    words: &mut [u64],
    bitset_len: u32,
    doc_ids: &[u32],
) -> Result<u64, BkdError> {
    let Some(&first) = doc_ids.first() else {
        return Ok(0);
    };
    // One branch-free pass validates the whole block.
    let max_id = doc_ids.iter().fold(first, |acc, &d| acc.max(d));
    if max_id >= bitset_len {
        let doc_id = doc_ids
            .iter()
            .copied()
            .find(|&d| d >= bitset_len)
            .unwrap_or(max_id);
        return Err(BkdError::DocIdOutOfBounds { doc_id, bitset_len });
    }
    let mut changed = 0u64;
    let mut cur = (first >> 6) as usize;
    let mut acc = 0u64;
    for &d in doc_ids {
        let w = (d >> 6) as usize;
        if w != cur {
            changed += flush_word::<CLEAR>(words, cur, acc);
            cur = w;
            acc = 0;
        }
        acc |= 1u64 << (d & 63);
    }
    changed += flush_word::<CLEAR>(words, cur, acc);
    Ok(changed)
}

#[inline(always)]
fn flush_word<const CLEAR: bool>(words: &mut [u64], idx: usize, mask: u64) -> u64 {
    let prev = words[idx];
    if CLEAR {
        words[idx] = prev & !mask;
        u64::from((prev & mask).count_ones())
    } else {
        words[idx] = prev | mask;
        u64::from((mask & !prev).count_ones())
    }
}

/// Visits every document of a range and sets (`CLEAR == false`) or clears (`CLEAR == true`) its
/// bit. `changed` counts the bits that actually changed value.
struct BitsetVisitor<'b, const CLEAR: bool> {
    words: &'b mut [u64],
    bitset_len: u32,
    changed: u64,
    stack_blocks: [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
    stats: &'b mut BkdQueryStats,
}

impl<const CLEAR: bool> BitsetVisitor<'_, CLEAR> {
    fn visit_inside_leaf(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
    ) -> Result<(), BkdError> {
        self.stats.leaves_visited += 1;
        self.stats.leaves_inside += 1;
        if header.max_doc_id >= self.bitset_len {
            return Err(BkdError::DocIdOutOfBounds {
                doc_id: header.max_doc_id,
                bitset_len: self.bitset_len,
            });
        }
        let n = usize::from(header.point_count);
        let num_full = n / BLOCK_LEN;
        let rem = n % BLOCK_LEN;
        let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
        let doc_stream = &leaf_bytes[BKD_LEAF_HEADER_LEN..doc_end];
        if doc_stream.len() < num_full {
            return Err(BkdError::CorruptLeaf {
                reason: "doc_stream shorter than bit_width header bytes".to_owned(),
            });
        }
        let bit_widths = &doc_stream[..num_full];
        let packed_bytes = &doc_stream[num_full..];

        let mut prev_doc = header.min_doc_id;
        let mut first_doc: Option<u32> = None;
        let mut pos = 0usize;

        if num_full > 0 {
            if num_full <= STACK_BP128_BLOCKS {
                pos = reader.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut self.stack_blocks[..num_full],
                )?;
                first_doc = Some(self.stack_blocks[0][0]);
                prev_doc = self.stack_blocks[num_full - 1][BLOCK_LEN - 1];
                self.changed += apply_doc_ids::<CLEAR>(
                    self.words,
                    self.bitset_len,
                    self.stack_blocks[..num_full].as_flattened(),
                )?;
            } else {
                let mut heap_blocks = vec![[0u32; BLOCK_LEN]; num_full];
                pos = reader.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut heap_blocks,
                )?;
                first_doc = Some(heap_blocks[0][0]);
                prev_doc = heap_blocks[num_full - 1][BLOCK_LEN - 1];
                self.changed += apply_doc_ids::<CLEAR>(
                    self.words,
                    self.bitset_len,
                    heap_blocks.as_flattened(),
                )?;
            }
        }

        let mut tail = [0u32; BLOCK_LEN];
        for slot in tail.iter_mut().take(rem) {
            let (delta, used) = decode_varint_u32(&packed_bytes[pos..])?;
            pos += used;
            let doc_id = prev_doc
                .checked_add(delta)
                .ok_or_else(|| BkdError::CorruptLeaf {
                    reason: "varint tail doc_id overflow".to_owned(),
                })?;
            if first_doc.is_none() {
                first_doc = Some(doc_id);
            }
            *slot = doc_id;
            prev_doc = doc_id;
        }
        if rem > 0 {
            self.changed += apply_doc_ids::<CLEAR>(self.words, self.bitset_len, &tail[..rem])?;
        }

        if pos != packed_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "trailing bytes in leaf doc_stream: consumed {pos}, len {}",
                    packed_bytes.len()
                ),
            });
        }
        if first_doc != Some(header.min_doc_id) || prev_doc != header.max_doc_id {
            return Err(BkdError::CorruptLeaf {
                reason: "decoded doc_id bounds do not match leaf header".to_owned(),
            });
        }
        Ok(())
    }
}

impl<const CLEAR: bool> LeafVisitor for BitsetVisitor<'_, CLEAR> {
    fn visit_inside_subtree(
        &mut self,
        reader: &BkdFieldReader<'_>,
        leaf_start: usize,
        subtree_leaves: usize,
        _subtree_points: u64,
    ) -> Result<(), BkdError> {
        for leaf_idx in leaf_start..leaf_start + subtree_leaves {
            let leaf_bytes = reader.leaf_slice(leaf_idx)?;
            let header = reader.decode_leaf_header(leaf_bytes)?;
            self.visit_inside_leaf(reader, header, leaf_bytes)?;
        }
        Ok(())
    }

    fn visit_crossed(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
        bounds: QueryBounds,
    ) -> Result<(), BkdError> {
        self.stats.leaves_visited += 1;
        self.stats.leaves_crossed += 1;
        let (doc_stream, prefix, suffixes) =
            BkdFieldReader::leaf_doc_and_key_slices(header, leaf_bytes);
        let mut docs = Vec::new();
        reader.decode_leaf_docs(header, doc_stream, &mut docs)?;
        let prefix_base = BkdFieldReader::prefix_base(prefix);
        let suffix_len = BKD_KEY_BYTES_1D - usize::from(header.common_prefix_len);
        self.stats.points_compared += docs.len() as u64;

        // Keep the matching doc ids in place so the whole leaf is validated and written once.
        let mut kept = 0usize;
        for_each_key_in_leaf(prefix_base, suffix_len, suffixes, docs.len(), |idx, key| {
            if bounds.matches(key) {
                docs[kept] = docs[idx];
                kept += 1;
            }
        });
        self.changed += apply_doc_ids::<CLEAR>(self.words, self.bitset_len, &docs[..kept])?;
        Ok(())
    }
}

struct WindowVisitor<'b> {
    base: u64,
    window_end: u64,
    out_mask: &'b mut [u64; SELECTION_MASK_WORDS],
    stack_blocks: [[u32; BLOCK_LEN]; STACK_BP128_BLOCKS],
    stats: &'b mut BkdQueryStats,
}

impl WindowVisitor<'_> {
    #[inline]
    fn leaf_overlaps_window(&self, header: BkdLeafHeader) -> bool {
        u64::from(header.max_doc_id) >= self.base && u64::from(header.min_doc_id) < self.window_end
    }

    #[inline]
    fn record_doc(&mut self, doc_id: u32) -> u64 {
        let d = u64::from(doc_id);
        if d >= self.base && d < self.window_end {
            let rel = (d - self.base) as usize;
            let word = &mut self.out_mask[rel >> 6];
            let bit = 1_u64 << (rel & 63);
            let is_new = u64::from((*word & bit) == 0);
            *word |= bit;
            is_new
        } else {
            0
        }
    }

    fn visit_inside_leaf(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
    ) -> Result<(), BkdError> {
        if !self.leaf_overlaps_window(header) {
            return Ok(());
        }
        self.stats.leaves_visited += 1;
        self.stats.leaves_inside += 1;

        let n = usize::from(header.point_count);
        let num_full = n / BLOCK_LEN;
        let rem = n % BLOCK_LEN;
        let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
        let doc_stream = &leaf_bytes[BKD_LEAF_HEADER_LEN..doc_end];
        if doc_stream.len() < num_full {
            return Err(BkdError::CorruptLeaf {
                reason: "doc_stream shorter than bit_width header bytes".to_owned(),
            });
        }
        let bit_widths = &doc_stream[..num_full];
        let packed_bytes = &doc_stream[num_full..];

        let mut prev_doc = header.min_doc_id;
        let mut first_doc: Option<u32> = None;
        let mut pos = 0usize;
        let mut matched = 0_u64;

        if num_full > 0 {
            if num_full <= STACK_BP128_BLOCKS {
                pos = reader.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut self.stack_blocks[..num_full],
                )?;
                first_doc = Some(self.stack_blocks[0][0]);
                prev_doc = self.stack_blocks[num_full - 1][BLOCK_LEN - 1];
                for block_idx in 0..num_full {
                    let block = &self.stack_blocks[block_idx];
                    if u64::from(block[BLOCK_LEN - 1]) < self.base {
                        continue;
                    }
                    if u64::from(block[0]) >= self.window_end {
                        break;
                    }
                    for elem_idx in 0..BLOCK_LEN {
                        let doc_id = self.stack_blocks[block_idx][elem_idx];
                        matched += self.record_doc(doc_id);
                    }
                }
            } else {
                let mut heap_blocks = vec![[0u32; BLOCK_LEN]; num_full];
                pos = reader.codec.unpack_doc_ids_batch(
                    header.min_doc_id,
                    bit_widths,
                    packed_bytes,
                    &mut heap_blocks,
                )?;
                first_doc = Some(heap_blocks[0][0]);
                prev_doc = heap_blocks[num_full - 1][BLOCK_LEN - 1];
                for block in &heap_blocks {
                    if u64::from(block[BLOCK_LEN - 1]) < self.base {
                        continue;
                    }
                    if u64::from(block[0]) >= self.window_end {
                        break;
                    }
                    for &doc_id in block {
                        matched += self.record_doc(doc_id);
                    }
                }
            }
        }

        for _ in 0..rem {
            let (delta, used) = decode_varint_u32(&packed_bytes[pos..])?;
            pos += used;
            let doc_id = prev_doc
                .checked_add(delta)
                .ok_or_else(|| BkdError::CorruptLeaf {
                    reason: "varint tail doc_id overflow".to_owned(),
                })?;
            if first_doc.is_none() {
                first_doc = Some(doc_id);
            }
            matched += self.record_doc(doc_id);
            prev_doc = doc_id;
        }

        if pos != packed_bytes.len() {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "trailing bytes in leaf doc_stream: consumed {pos}, len {}",
                    packed_bytes.len()
                ),
            });
        }
        if first_doc != Some(header.min_doc_id) || prev_doc != header.max_doc_id {
            return Err(BkdError::CorruptLeaf {
                reason: "decoded doc_id bounds do not match leaf header".to_owned(),
            });
        }
        self.stats.docs_matched += matched;
        Ok(())
    }
}

impl LeafVisitor for WindowVisitor<'_> {
    fn visit_inside_subtree(
        &mut self,
        reader: &BkdFieldReader<'_>,
        leaf_start: usize,
        subtree_leaves: usize,
        _subtree_points: u64,
    ) -> Result<(), BkdError> {
        for leaf_idx in leaf_start..leaf_start + subtree_leaves {
            let leaf_bytes = reader.leaf_slice(leaf_idx)?;
            let header = reader.decode_leaf_header(leaf_bytes)?;
            self.visit_inside_leaf(reader, header, leaf_bytes)?;
        }
        Ok(())
    }

    fn visit_crossed(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
        bounds: QueryBounds,
    ) -> Result<(), BkdError> {
        if !self.leaf_overlaps_window(header) {
            return Ok(());
        }
        self.stats.leaves_visited += 1;
        self.stats.leaves_crossed += 1;

        let (doc_stream, prefix, suffixes) =
            BkdFieldReader::leaf_doc_and_key_slices(header, leaf_bytes);
        let mut docs = Vec::new();
        reader.decode_leaf_docs(header, doc_stream, &mut docs)?;
        let prefix_base = BkdFieldReader::prefix_base(prefix);
        let suffix_len = BKD_KEY_BYTES_1D - usize::from(header.common_prefix_len);
        self.stats.points_compared += docs.len() as u64;

        let mut matched = 0_u64;
        for_each_key_in_leaf(prefix_base, suffix_len, suffixes, docs.len(), |idx, key| {
            if bounds.matches(key) {
                matched += self.record_doc(docs[idx]);
            }
        });
        self.stats.docs_matched += matched;
        Ok(())
    }
}

struct DocCallbackVisitor<'b, F> {
    docs: Vec<u32>,
    on_doc: &'b mut F,
}

impl<F: FnMut(u32)> LeafVisitor for DocCallbackVisitor<'_, F> {
    fn visit_inside_subtree(
        &mut self,
        reader: &BkdFieldReader<'_>,
        leaf_start: usize,
        subtree_leaves: usize,
        _subtree_points: u64,
    ) -> Result<(), BkdError> {
        for leaf_idx in leaf_start..leaf_start + subtree_leaves {
            let leaf_bytes = reader.leaf_slice(leaf_idx)?;
            let header = reader.decode_leaf_header(leaf_bytes)?;
            let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
            let doc_stream = &leaf_bytes[BKD_LEAF_HEADER_LEN..doc_end];
            reader.decode_leaf_docs(header, doc_stream, &mut self.docs)?;
            for &doc_id in &self.docs {
                (self.on_doc)(doc_id);
            }
        }
        Ok(())
    }

    fn visit_crossed(
        &mut self,
        reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
        bounds: QueryBounds,
    ) -> Result<(), BkdError> {
        let (doc_stream, prefix, suffixes) =
            BkdFieldReader::leaf_doc_and_key_slices(header, leaf_bytes);
        reader.decode_leaf_docs(header, doc_stream, &mut self.docs)?;
        let prefix_base = BkdFieldReader::prefix_base(prefix);
        let suffix_len = BKD_KEY_BYTES_1D - usize::from(header.common_prefix_len);
        for_each_key_in_leaf(
            prefix_base,
            suffix_len,
            suffixes,
            self.docs.len(),
            |idx, key| {
                if bounds.matches(key) {
                    (self.on_doc)(self.docs[idx]);
                }
            },
        );
        Ok(())
    }
}

struct CountVisitor<'b> {
    count: &'b mut u64,
    stats: &'b mut BkdQueryStats,
}

impl LeafVisitor for CountVisitor<'_> {
    fn visit_inside_subtree(
        &mut self,
        _reader: &BkdFieldReader<'_>,
        _leaf_start: usize,
        subtree_leaves: usize,
        subtree_points: u64,
    ) -> Result<(), BkdError> {
        self.stats.leaves_visited += subtree_leaves as u64;
        self.stats.leaves_inside += subtree_leaves as u64;
        *self.count += subtree_points;
        Ok(())
    }

    fn visit_crossed(
        &mut self,
        _reader: &BkdFieldReader<'_>,
        header: BkdLeafHeader,
        leaf_bytes: &[u8],
        bounds: QueryBounds,
    ) -> Result<(), BkdError> {
        self.stats.leaves_visited += 1;
        self.stats.leaves_crossed += 1;
        let (_doc_stream, prefix, suffixes) =
            BkdFieldReader::leaf_doc_and_key_slices(header, leaf_bytes);
        let prefix_base = BkdFieldReader::prefix_base(prefix);
        let suffix_len = BKD_KEY_BYTES_1D - usize::from(header.common_prefix_len);
        let n = usize::from(header.point_count);
        self.stats.points_compared += n as u64;

        let mut matched = 0_u64;
        for_each_key_in_leaf(prefix_base, suffix_len, suffixes, n, |_idx, key| {
            matched += u64::from(bounds.matches(key));
        });
        *self.count += matched;
        Ok(())
    }
}

#[inline]
fn for_each_key_in_leaf<F: FnMut(usize, u64)>(
    prefix_base: u64,
    suffix_len: usize,
    suffixes: &[u8],
    count: usize,
    mut f: F,
) {
    match suffix_len {
        0 => {
            for idx in 0..count {
                f(idx, prefix_base);
            }
        }
        1 => {
            for (idx, &s) in suffixes.iter().enumerate() {
                f(idx, prefix_base | u64::from(s));
            }
        }
        2 => {
            for (idx, chunk) in suffixes.as_chunks::<2>().0.iter().enumerate() {
                let low = u64::from(u16::from_be_bytes(*chunk));
                f(idx, prefix_base | low);
            }
        }
        3 => {
            for (idx, chunk) in suffixes.as_chunks::<3>().0.iter().enumerate() {
                let low =
                    (u64::from(chunk[0]) << 16) | (u64::from(chunk[1]) << 8) | u64::from(chunk[2]);
                f(idx, prefix_base | low);
            }
        }
        4 => {
            for (idx, chunk) in suffixes.as_chunks::<4>().0.iter().enumerate() {
                let low = u64::from(u32::from_be_bytes(*chunk));
                f(idx, prefix_base | low);
            }
        }
        5 => {
            for (idx, chunk) in suffixes.as_chunks::<5>().0.iter().enumerate() {
                let low = (u64::from(chunk[0]) << 32)
                    | (u64::from(chunk[1]) << 24)
                    | (u64::from(chunk[2]) << 16)
                    | (u64::from(chunk[3]) << 8)
                    | u64::from(chunk[4]);
                f(idx, prefix_base | low);
            }
        }
        6 => {
            for (idx, chunk) in suffixes.as_chunks::<6>().0.iter().enumerate() {
                let low = (u64::from(chunk[0]) << 40)
                    | (u64::from(chunk[1]) << 32)
                    | (u64::from(chunk[2]) << 24)
                    | (u64::from(chunk[3]) << 16)
                    | (u64::from(chunk[4]) << 8)
                    | u64::from(chunk[5]);
                f(idx, prefix_base | low);
            }
        }
        7 => {
            for (idx, chunk) in suffixes.as_chunks::<7>().0.iter().enumerate() {
                let low = (u64::from(chunk[0]) << 48)
                    | (u64::from(chunk[1]) << 40)
                    | (u64::from(chunk[2]) << 32)
                    | (u64::from(chunk[3]) << 24)
                    | (u64::from(chunk[4]) << 16)
                    | (u64::from(chunk[5]) << 8)
                    | u64::from(chunk[6]);
                f(idx, prefix_base | low);
            }
        }
        8 => {
            for (idx, chunk) in suffixes.as_chunks::<8>().0.iter().enumerate() {
                f(idx, u64::from_be_bytes(*chunk));
            }
        }
        _ => unreachable!("suffix_len is validated to be in 0..=8"),
    }
}

fn validate_entry_spans(
    entry: &BkdFieldDirEntry,
    dir_end: usize,
    section_len: usize,
) -> Result<(), BkdError> {
    if entry.point_count == 0 {
        if entry.inner_len != 0 || entry.leaves_len != 0 {
            return Err(BkdError::InvalidFieldBounds {
                field_id: entry.field_id,
                reason: "empty field must have zero inner_len and leaves_len",
            });
        }
        return Ok(());
    }
    let dir_end_u64 = dir_end as u64;
    let section_len_u64 = section_len as u64;

    if entry.inner_len == 0
        || entry.leaves_len == 0
        || entry.inner_offset < dir_end_u64
        || entry.leaves_offset < dir_end_u64
        || !entry.inner_offset.is_multiple_of(BKD_LEAF_ALIGN as u64)
        || !entry.leaves_offset.is_multiple_of(BKD_LEAF_ALIGN as u64)
        || !entry.leaves_len.is_multiple_of(BKD_LEAF_ALIGN as u64)
    {
        return Err(BkdError::InvalidFieldBounds {
            field_id: entry.field_id,
            reason: "inner/leaf spans misaligned or zero-length",
        });
    }
    let inner_end =
        entry
            .inner_offset
            .checked_add(entry.inner_len)
            .ok_or(BkdError::InvalidFieldBounds {
                field_id: entry.field_id,
                reason: "inner span overflow",
            })?;
    let leaves_end =
        entry
            .leaves_offset
            .checked_add(entry.leaves_len)
            .ok_or(BkdError::InvalidFieldBounds {
                field_id: entry.field_id,
                reason: "leaves span overflow",
            })?;
    if inner_end > section_len_u64 || leaves_end > section_len_u64 {
        return Err(BkdError::InvalidFieldBounds {
            field_id: entry.field_id,
            reason: "inner/leaf span exceeds section length",
        });
    }
    if !(inner_end <= entry.leaves_offset || leaves_end <= entry.inner_offset) {
        return Err(BkdError::InvalidFieldBounds {
            field_id: entry.field_id,
            reason: "inner and leaves spans overlap",
        });
    }
    Ok(())
}

/// What is checked when a field is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verify {
    /// The checksum and the inner tree.
    Everything,
    /// The inner tree.
    Structure,
    /// Only the lengths, because the same bytes were verified before.
    Lengths,
}

fn validate_inner_tree(
    entry: &BkdFieldDirEntry,
    inner_bytes: &[u8],
    leaves_bytes: &[u8],
    verify: Verify,
) -> Result<usize, BkdError> {
    let field_id = entry.field_id();
    if !leaves_bytes.len().is_multiple_of(BKD_LEAF_ALIGN) || leaves_bytes.is_empty() {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: "leaves region must be non-empty and 64B-aligned".to_owned(),
        });
    }
    if inner_bytes.len() < BKD_INNER_HEADER_LEN {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: "inner index shorter than 4-byte leaf_count header".to_owned(),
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
            reason: "leaf_count must be >= 1 for non-empty field".to_owned(),
        });
    }
    let expected_inner_len = BKD_INNER_HEADER_LEN
        .checked_add(
            (leaf_count - 1)
                .checked_mul(BKD_INNER_NODE_LEN)
                .ok_or_else(|| BkdError::CorruptInnerTree {
                    field_id,
                    reason: "inner node table size overflow".to_owned(),
                })?,
        )
        .and_then(|v| v.checked_add(leaf_count.checked_mul(4)?))
        .ok_or_else(|| BkdError::CorruptInnerTree {
            field_id,
            reason: "inner index length overflow".to_owned(),
        })?;
    if inner_bytes.len() != expected_inner_len {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: format!(
                "inner index length mismatch: expected {expected_inner_len} for {leaf_count} leaves, got {}",
                inner_bytes.len()
            ),
        });
    }

    if verify == Verify::Lengths {
        return Ok(leaf_count);
    }

    // Validate inner node split_dim and monotonic split_value bounds within [min_packed, max_packed].
    let root_min = u64::from_be_bytes(entry.min_packed);
    let root_max = u64::from_be_bytes(entry.max_packed);
    validate_subtree_splits(field_id, inner_bytes, 1, leaf_count, root_min, root_max)?;

    // Validate 64B-unit leaf offset table.
    let table_base = BKD_INNER_HEADER_LEN + (leaf_count - 1) * BKD_INNER_NODE_LEN;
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
                reason: format!("first leaf offset must be 0, got {units}"),
            });
        }
        if let Some(prev) = prev_units
            && units <= prev
        {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!(
                    "leaf offsets not strictly increasing at leaf {idx}: {prev} -> {units}"
                ),
            });
        }
        if units >= total_units {
            return Err(BkdError::CorruptInnerTree {
                field_id,
                reason: format!(
                    "leaf {idx} offset {units} (x64B) exceeds total units {total_units}"
                ),
            });
        }
        prev_units = Some(units);
    }

    Ok(leaf_count)
}

fn validate_subtree_splits(
    field_id: FieldId,
    inner_bytes: &[u8],
    node_id: usize,
    subtree_leaves: usize,
    sub_min: u64,
    sub_max: u64,
) -> Result<(), BkdError> {
    if subtree_leaves == 1 {
        return Ok(());
    }
    let pos = BKD_INNER_HEADER_LEN + (node_id - 1) * BKD_INNER_NODE_LEN;
    let split_dim = inner_bytes[pos];
    if split_dim != 0 {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: format!("invalid split_dim {split_dim} at node {node_id}; expected 0"),
        });
    }
    let split_bytes: [u8; BKD_KEY_BYTES_1D] = inner_bytes[pos + 1..pos + BKD_INNER_NODE_LEN]
        .try_into()
        .expect("validated node slice");
    let split_val = u64::from_be_bytes(split_bytes);
    if split_val < sub_min || split_val > sub_max {
        return Err(BkdError::CorruptInnerTree {
            field_id,
            reason: format!(
                "split value {split_val:#018x} outside subtree bounds [{sub_min:#018x}, {sub_max:#018x}]"
            ),
        });
    }
    let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
    validate_subtree_splits(
        field_id,
        inner_bytes,
        node_id * 2,
        left_leaves,
        sub_min,
        split_val,
    )?;
    validate_subtree_splits(
        field_id,
        inner_bytes,
        node_id * 2 + 1,
        right_leaves,
        split_val,
        sub_max,
    )
}
