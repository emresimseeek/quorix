//! Balanced 1D BKD-Tree writer emitting 64B-aligned 512-point leaves and `< 0.5%` heap-ordered
//! packed inner-node indices.
//!
//! Within each leaf:
//! - Points are first partitioned globally by sorted 8-byte Big-Endian key so every leaf owns a
//!   tight `[leaf_min, leaf_max]` interval.
//! - Inside the leaf, points are re-sorted by `(doc_id, key)` ascending so `doc_id`s are delta-coded
//!   with [`Bp128Codec`] (plus LEB128 varint tail permitting `delta == 0` for multi-valued docs)
//!   and written BEFORE prefix-compressed key suffixes. This lets `CELL_INSIDE_QUERY` decode only
//!   `doc_id`s without ever touching key bytes.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use quorix_common::FieldId;
use xxhash_rust::xxh3::Xxh3;

use crate::bkd::format::{
    BKD_1D_BYTES_PER_DIM, BKD_1D_NUM_DIMS, BKD_FIELD_DIR_ENTRY_LEN, BKD_INNER_HEADER_LEN,
    BKD_INNER_NODE_LEN, BKD_LEAF_ALIGN, BKD_LEAF_HEADER_LEN, BKD_SECTION_HEADER_LEN, BkdError,
    BkdFieldDirEntry, BkdLeafHeader, BkdSectionHeader, DEFAULT_MAX_POINTS_IN_LEAF,
    compute_field_xxh3_64,
};
use crate::bkd::keys::{
    BKD_KEY_BYTES_1D, BkdKeyKind, encode_date_millis_key, encode_f64_key, encode_i64_key,
    encode_u64_key,
};
use crate::bkd::nd::{BkdNdFieldBuilder, encode_nd_field};
use crate::dwpt::BkdPointBuffer;
use crate::postings::{BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES, encode_varint_u32};
use crate::qseg::{MAX_QSEG_DOC_COUNT, SECTION_COPY_BUF_BYTES, TempFileGuard};

/// Per-field accumulator for 1D BKD-Tree points.
#[derive(Debug, Clone)]
pub struct BkdFieldBuilder {
    field_id: FieldId,
    key_kind: BkdKeyKind,
    max_points_in_leaf: usize,
    points: Vec<(u64, u32)>,
    last_doc_id: Option<u32>,
    docs_monotonic: bool,
    monotonic_distinct_docs: u32,
    /// `points` is already in ascending `(key, doc_id)` order.
    presorted: bool,
    /// Exact distinct document count supplied with `points`.
    known_distinct_docs: Option<u32>,
}

impl BkdFieldBuilder {
    /// Creates a new field builder with [`DEFAULT_MAX_POINTS_IN_LEAF`] (`512`).
    #[must_use]
    pub fn new(field_id: FieldId, key_kind: BkdKeyKind) -> Self {
        Self {
            field_id,
            key_kind,
            max_points_in_leaf: DEFAULT_MAX_POINTS_IN_LEAF,
            points: Vec::new(),
            last_doc_id: None,
            docs_monotonic: true,
            monotonic_distinct_docs: 0,
            presorted: false,
            known_distinct_docs: None,
        }
    }

    /// Creates a new field builder with an explicit `max_points_in_leaf` (`1..=65535`).
    pub fn with_max_points_in_leaf(
        field_id: FieldId,
        key_kind: BkdKeyKind,
        max_points_in_leaf: usize,
    ) -> Result<Self, BkdError> {
        validate_max_points_in_leaf(max_points_in_leaf)?;
        Ok(Self {
            field_id,
            key_kind,
            max_points_in_leaf,
            points: Vec::new(),
            last_doc_id: None,
            docs_monotonic: true,
            monotonic_distinct_docs: 0,
            presorted: false,
            known_distinct_docs: None,
        })
    }

    /// Creates a new field builder with pre-allocated point capacity.
    #[must_use]
    pub fn with_capacity(field_id: FieldId, key_kind: BkdKeyKind, capacity: usize) -> Self {
        Self {
            field_id,
            key_kind,
            max_points_in_leaf: DEFAULT_MAX_POINTS_IN_LEAF,
            points: Vec::with_capacity(capacity),
            last_doc_id: None,
            docs_monotonic: true,
            monotonic_distinct_docs: 0,
            presorted: false,
            known_distinct_docs: None,
        }
    }

    /// Creates a builder over pre-encoded `(key, doc_id)` points, where `key` is the 8-byte
    /// Big-Endian sortable key read as a `u64`.
    ///
    /// `presorted` states that `points` already ascend by `(key, doc_id)`, which lets the
    /// encoder skip its sort; `distinct_docs` supplies the exact number of distinct document
    /// ids, which spares it the count. Adding further points discards both hints.
    pub fn from_points(
        field_id: FieldId,
        key_kind: BkdKeyKind,
        points: Vec<(u64, u32)>,
        presorted: bool,
        distinct_docs: Option<u32>,
    ) -> Result<Self, BkdError> {
        for &(_, doc_id) in &points {
            validate_doc_id(doc_id)?;
        }
        Ok(Self {
            field_id,
            key_kind,
            max_points_in_leaf: DEFAULT_MAX_POINTS_IN_LEAF,
            points,
            last_doc_id: None,
            docs_monotonic: false,
            monotonic_distinct_docs: 0,
            presorted,
            known_distinct_docs: distinct_docs,
        })
    }

    /// Returns the field identifier.
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the configured [`BkdKeyKind`].
    #[must_use]
    pub const fn key_kind(&self) -> BkdKeyKind {
        self.key_kind
    }

    /// Returns the configured maximum points per leaf.
    #[must_use]
    pub const fn max_points_in_leaf(&self) -> usize {
        self.max_points_in_leaf
    }

    /// Returns the number of indexed points accumulated so far (`NaN` values excluded).
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if no points have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Adds a signed `i64` point (permitted for [`BkdKeyKind::I64`] or [`BkdKeyKind::DateMillis`]).
    pub fn add_i64(&mut self, doc_id: u32, value: i64) -> Result<(), BkdError> {
        if !matches!(self.key_kind, BkdKeyKind::I64 | BkdKeyKind::DateMillis) {
            return Err(BkdError::KeyKindMismatch {
                field_id: self.field_id,
                expected: self.key_kind,
                actual: BkdKeyKind::I64,
            });
        }
        self.push_encoded(doc_id, u64::from_be_bytes(encode_i64_key(value)))
    }

    /// Adds an unsigned `u64` point (requires [`BkdKeyKind::U64`]).
    pub fn add_u64(&mut self, doc_id: u32, value: u64) -> Result<(), BkdError> {
        if self.key_kind != BkdKeyKind::U64 {
            return Err(BkdError::KeyKindMismatch {
                field_id: self.field_id,
                expected: self.key_kind,
                actual: BkdKeyKind::U64,
            });
        }
        self.push_encoded(doc_id, u64::from_be_bytes(encode_u64_key(value)))
    }

    /// Adds an IEEE-754 `f64` point (requires [`BkdKeyKind::F64`]).
    ///
    /// Returns `Ok(false)` when `value` is `NaN` (excluded from indexing). `-0.0` is canonicalized
    /// to `+0.0` and returns `Ok(true)`.
    pub fn add_f64(&mut self, doc_id: u32, value: f64) -> Result<bool, BkdError> {
        if self.key_kind != BkdKeyKind::F64 {
            return Err(BkdError::KeyKindMismatch {
                field_id: self.field_id,
                expected: self.key_kind,
                actual: BkdKeyKind::F64,
            });
        }
        validate_doc_id(doc_id)?;
        let Some(key) = encode_f64_key(value) else {
            return Ok(false);
        };
        self.record_doc_id(doc_id);
        self.points.push((u64::from_be_bytes(key), doc_id));
        Ok(true)
    }

    /// Adds a millisecond epoch timestamp point (requires [`BkdKeyKind::DateMillis`]).
    pub fn add_date_millis(&mut self, doc_id: u32, millis: i64) -> Result<(), BkdError> {
        if self.key_kind != BkdKeyKind::DateMillis {
            return Err(BkdError::KeyKindMismatch {
                field_id: self.field_id,
                expected: self.key_kind,
                actual: BkdKeyKind::DateMillis,
            });
        }
        self.push_encoded(doc_id, u64::from_be_bytes(encode_date_millis_key(millis)))
    }

    /// Adds a pre-encoded 8-byte Big-Endian sortable key for `doc_id`.
    pub fn add_raw_key(
        &mut self,
        doc_id: u32,
        key: [u8; BKD_KEY_BYTES_1D],
    ) -> Result<(), BkdError> {
        self.push_encoded(doc_id, u64::from_be_bytes(key))
    }

    #[inline]
    fn push_encoded(&mut self, doc_id: u32, key_u64: u64) -> Result<(), BkdError> {
        validate_doc_id(doc_id)?;
        if self.presorted || self.known_distinct_docs.is_some() {
            // Hints describe the points the builder was created with; they no longer hold.
            self.presorted = false;
            self.known_distinct_docs = None;
            self.recompute_doc_monotonicity();
        }
        self.record_doc_id(doc_id);
        self.points.push((key_u64, doc_id));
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

    /// Re-derives the monotonic-docs bookkeeping from `points` after a hinted builder is
    /// extended through the incremental `add_*` methods.
    fn recompute_doc_monotonicity(&mut self) {
        self.last_doc_id = None;
        self.docs_monotonic = true;
        self.monotonic_distinct_docs = 0;
        let docs: Vec<u32> = self.points.iter().map(|&(_, doc_id)| doc_id).collect();
        for doc_id in docs {
            self.record_doc_id(doc_id);
        }
    }

    fn compute_distinct_doc_count(&self) -> Result<u32, BkdError> {
        if self.points.is_empty() {
            return Ok(0);
        }
        if let Some(known) = self.known_distinct_docs {
            return Ok(known);
        }
        if self.docs_monotonic {
            return Ok(self.monotonic_distinct_docs);
        }
        let mut docs: Vec<u32> = self.points.iter().map(|&(_, d)| d).collect();
        docs.sort_unstable();
        docs.dedup();
        u32::try_from(docs.len()).map_err(|_| BkdError::LayoutOverflow {
            reason: "distinct doc_count exceeds u32::MAX",
        })
    }
}

/// Multi-field writer producing a complete `.qseg` Section 5 (`BKD_POINTS`) payload.
#[derive(Debug, Default)]
pub struct BkdSectionWriter {
    default_max_points_in_leaf: usize,
    fields: Vec<BkdFieldBuilder>,
    nd_fields: Vec<BkdNdFieldBuilder>,
}

impl BkdSectionWriter {
    /// Creates an empty section writer using [`DEFAULT_MAX_POINTS_IN_LEAF`] (`512`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            default_max_points_in_leaf: DEFAULT_MAX_POINTS_IN_LEAF,
            fields: Vec::new(),
            nd_fields: Vec::new(),
        }
    }

    /// Creates an empty section writer with an explicit default `max_points_in_leaf` (`1..=65535`).
    pub fn with_max_points_in_leaf(max_points_in_leaf: usize) -> Result<Self, BkdError> {
        validate_max_points_in_leaf(max_points_in_leaf)?;
        Ok(Self {
            default_max_points_in_leaf: max_points_in_leaf,
            fields: Vec::new(),
            nd_fields: Vec::new(),
        })
    }

    /// Registers a prepared [`BkdFieldBuilder`], rejecting duplicate `field_id`s.
    pub fn add_field_builder(&mut self, builder: BkdFieldBuilder) -> Result<&mut Self, BkdError> {
        if self.fields.iter().any(|f| f.field_id == builder.field_id)
            || self
                .nd_fields
                .iter()
                .any(|f| f.field_id() == builder.field_id)
        {
            return Err(BkdError::DuplicateField {
                field_id: builder.field_id,
            });
        }
        self.fields.push(builder);
        Ok(self)
    }

    /// Registers a prepared [`BkdNdFieldBuilder`], rejecting duplicate `field_id`s.
    pub fn add_nd_field_builder(
        &mut self,
        builder: BkdNdFieldBuilder,
    ) -> Result<&mut Self, BkdError> {
        if self.fields.iter().any(|f| f.field_id == builder.field_id())
            || self
                .nd_fields
                .iter()
                .any(|f| f.field_id() == builder.field_id())
        {
            return Err(BkdError::DuplicateField {
                field_id: builder.field_id(),
            });
        }
        self.nd_fields.push(builder);
        Ok(self)
    }

    /// Convenience helper encoding a slice of `(doc_id, i64)` points.
    pub fn add_i64_field(
        &mut self,
        field_id: FieldId,
        points: &[(u32, i64)],
    ) -> Result<&mut Self, BkdError> {
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(
            field_id,
            BkdKeyKind::I64,
            self.default_max_points_in_leaf,
        )?;
        builder.points.reserve(points.len());
        for &(doc_id, value) in points {
            builder.add_i64(doc_id, value)?;
        }
        self.add_field_builder(builder)
    }

    /// Convenience helper encoding a slice of `(doc_id, u64)` points.
    pub fn add_u64_field(
        &mut self,
        field_id: FieldId,
        points: &[(u32, u64)],
    ) -> Result<&mut Self, BkdError> {
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(
            field_id,
            BkdKeyKind::U64,
            self.default_max_points_in_leaf,
        )?;
        builder.points.reserve(points.len());
        for &(doc_id, value) in points {
            builder.add_u64(doc_id, value)?;
        }
        self.add_field_builder(builder)
    }

    /// Convenience helper encoding a slice of `(doc_id, f64)` points (`NaN` excluded).
    pub fn add_f64_field(
        &mut self,
        field_id: FieldId,
        points: &[(u32, f64)],
    ) -> Result<&mut Self, BkdError> {
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(
            field_id,
            BkdKeyKind::F64,
            self.default_max_points_in_leaf,
        )?;
        builder.points.reserve(points.len());
        for &(doc_id, value) in points {
            let _ = builder.add_f64(doc_id, value)?;
        }
        self.add_field_builder(builder)
    }

    /// Convenience helper encoding a slice of `(doc_id, millis)` timestamp points.
    pub fn add_date_millis_field(
        &mut self,
        field_id: FieldId,
        points: &[(u32, i64)],
    ) -> Result<&mut Self, BkdError> {
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(
            field_id,
            BkdKeyKind::DateMillis,
            self.default_max_points_in_leaf,
        )?;
        builder.points.reserve(points.len());
        for &(doc_id, millis) in points {
            builder.add_date_millis(doc_id, millis)?;
        }
        self.add_field_builder(builder)
    }

    /// Convenience helper encoding a [`BkdPointBuffer`] accumulated by `dwpt`.
    pub fn add_dwpt_buffer(
        &mut self,
        field_id: FieldId,
        key_kind: BkdKeyKind,
        buffer: &BkdPointBuffer,
    ) -> Result<&mut Self, BkdError> {
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(
            field_id,
            key_kind,
            self.default_max_points_in_leaf,
        )?;
        match (key_kind, buffer) {
            (BkdKeyKind::I64, BkdPointBuffer::Int64(pts)) => {
                builder.points.reserve(pts.len());
                for &(doc_id, v) in pts {
                    builder.add_i64(doc_id, v)?;
                }
            }
            (BkdKeyKind::DateMillis, BkdPointBuffer::Int64(pts)) => {
                builder.points.reserve(pts.len());
                for &(doc_id, v) in pts {
                    builder.add_date_millis(doc_id, v)?;
                }
            }
            (BkdKeyKind::U64, BkdPointBuffer::Uint64(pts)) => {
                builder.points.reserve(pts.len());
                for &(doc_id, v) in pts {
                    builder.add_u64(doc_id, v)?;
                }
            }
            (BkdKeyKind::F64, BkdPointBuffer::Float64(pts)) => {
                builder.points.reserve(pts.len());
                for &(doc_id, v) in pts {
                    let _ = builder.add_f64(doc_id, v)?;
                }
            }
            (_, BkdPointBuffer::Int64(_)) => {
                return Err(BkdError::KeyKindMismatch {
                    field_id,
                    expected: key_kind,
                    actual: BkdKeyKind::I64,
                });
            }
            (_, BkdPointBuffer::Uint64(_)) => {
                return Err(BkdError::KeyKindMismatch {
                    field_id,
                    expected: key_kind,
                    actual: BkdKeyKind::U64,
                });
            }
            (_, BkdPointBuffer::Float64(_)) => {
                return Err(BkdError::KeyKindMismatch {
                    field_id,
                    expected: key_kind,
                    actual: BkdKeyKind::F64,
                });
            }
        }
        self.add_field_builder(builder)
    }

    /// Builds all registered fields and emits the complete Little-Endian Section 5 payload.
    pub fn finish(self) -> Result<Vec<u8>, BkdError> {
        enum PendingField {
            OneD(BkdFieldBuilder),
            Nd(BkdNdFieldBuilder),
        }
        impl PendingField {
            fn field_id(&self) -> FieldId {
                match self {
                    Self::OneD(f) => f.field_id,
                    Self::Nd(f) => f.field_id(),
                }
            }
        }

        let mut all_fields: Vec<PendingField> =
            Vec::with_capacity(self.fields.len() + self.nd_fields.len());
        for f in self.fields {
            all_fields.push(PendingField::OneD(f));
        }
        for f in self.nd_fields {
            all_fields.push(PendingField::Nd(f));
        }
        all_fields.sort_by_key(PendingField::field_id);

        let field_count =
            u32::try_from(all_fields.len()).map_err(|_| BkdError::LayoutOverflow {
                reason: "field_count exceeds u32::MAX",
            })?;
        let dir_offset = BKD_SECTION_HEADER_LEN as u64;
        let dir_bytes_len = all_fields
            .len()
            .checked_mul(BKD_FIELD_DIR_ENTRY_LEN)
            .ok_or(BkdError::LayoutOverflow {
                reason: "directory byte length overflow",
            })?;

        let codec = Bp128Codec::new();
        let mut entries = Vec::with_capacity(all_fields.len());
        let mut out = vec![
            0u8;
            BKD_SECTION_HEADER_LEN.checked_add(dir_bytes_len).ok_or(
                BkdError::LayoutOverflow {
                    reason: "section header + directory overflow",
                }
            )?
        ];

        for field in all_fields {
            let entry = match field {
                PendingField::OneD(f) => encode_field(&codec, f, &mut out)?,
                PendingField::Nd(f) => encode_nd_field(&codec, f, &mut out)?,
            };
            entries.push(entry);
        }

        let header = BkdSectionHeader::new(field_count, dir_offset);
        out[..BKD_SECTION_HEADER_LEN].copy_from_slice(&header.to_le_bytes());
        for (idx, entry) in entries.iter().enumerate() {
            let start = BKD_SECTION_HEADER_LEN + idx * BKD_FIELD_DIR_ENTRY_LEN;
            out[start..start + BKD_FIELD_DIR_ENTRY_LEN].copy_from_slice(&entry.to_le_bytes());
        }

        Ok(out)
    }
}

/// Encodes a pre-sorted `(key: u64 LE, doc_id: u32 LE)` point file into an in-memory inner tree
/// buffer plus a streamed `leaves_guard` file, producing bytes identical to [`encode_field`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sorted_points_file(
    codec: &Bp128Codec,
    field_id: FieldId,
    key_kind: BkdKeyKind,
    max_points_in_leaf: usize,
    pts_path: &Path,
    point_count: usize,
    min_packed: [u8; BKD_KEY_BYTES_1D],
    max_packed: [u8; BKD_KEY_BYTES_1D],
    doc_count: u64,
    leaves_guard: TempFileGuard,
) -> Result<(BkdFieldDirEntry, Vec<u8>, TempFileGuard, u64), BkdError> {
    let io_err = |err: std::io::Error| BkdError::InvalidConfig {
        reason: format!("BKD spill I/O error: {err}"),
    };
    let max_points_u16 =
        u16::try_from(max_points_in_leaf).map_err(|_| BkdError::InvalidConfig {
            reason: format!("max_points_in_leaf {max_points_in_leaf} exceeds u16::MAX"),
        })?;
    if point_count == 0 {
        return Ok((
            BkdFieldDirEntry {
                field_id: field_id.as_u32(),
                key_kind: key_kind.as_u8(),
                num_dims: BKD_1D_NUM_DIMS,
                bytes_per_dim: BKD_1D_BYTES_PER_DIM,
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
            },
            Vec::new(),
            leaves_guard,
            0,
        ));
    }

    let leaf_count = point_count.div_ceil(max_points_in_leaf);
    let leaf_count_u32 = u32::try_from(leaf_count).map_err(|_| BkdError::LayoutOverflow {
        reason: "leaf_count exceeds u32::MAX",
    })?;
    let mut inner_nodes = vec![0u8; (leaf_count - 1) * BKD_INNER_NODE_LEN];
    let mut leaf_offsets: Vec<u32> = Vec::with_capacity(leaf_count);
    let mut pts_reader = BufReader::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::open(pts_path).map_err(io_err)?,
    );
    let mut leaves_out = BufWriter::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::create(leaves_guard.path()).map_err(io_err)?,
    );
    let mut leaves_len: u64 = 0;
    let mut leaf_points = Vec::with_capacity(max_points_in_leaf);
    let mut leaf_buf = Vec::new();
    let mut scratch = LeafScratch::default();
    let mut pending_first: Option<(u64, u32)> = None;

    build_subtree_from_file(
        codec,
        1,
        leaf_count,
        point_count,
        &mut pts_reader,
        &mut pending_first,
        &mut inner_nodes,
        &mut leaf_offsets,
        &mut leaf_points,
        &mut leaf_buf,
        &mut leaves_out,
        &mut leaves_len,
        &mut scratch,
    )?;
    leaves_out.flush().map_err(io_err)?;
    drop(leaves_out);
    drop(pts_reader);

    let inner_len = BKD_INNER_HEADER_LEN
        .checked_add(inner_nodes.len())
        .and_then(|v| v.checked_add(leaf_count * 4))
        .ok_or(BkdError::LayoutOverflow {
            reason: "inner index byte length overflow",
        })?;
    let mut inner_buf = Vec::with_capacity(inner_len);
    inner_buf.extend_from_slice(&leaf_count_u32.to_le_bytes());
    inner_buf.extend_from_slice(&inner_nodes);
    for off in leaf_offsets {
        inner_buf.extend_from_slice(&off.to_le_bytes());
    }

    let mut hasher = Xxh3::new();
    hasher.update(&inner_buf);
    let mut leaves_src = File::open(leaves_guard.path()).map_err(io_err)?;
    let mut copy_buf = vec![0u8; SECTION_COPY_BUF_BYTES];
    loop {
        let n = leaves_src.read(&mut copy_buf).map_err(io_err)?;
        if n == 0 {
            break;
        }
        hasher.update(&copy_buf[..n]);
    }
    let field_xxh3_64 = hasher.digest();

    let entry = BkdFieldDirEntry {
        field_id: field_id.as_u32(),
        key_kind: key_kind.as_u8(),
        num_dims: BKD_1D_NUM_DIMS,
        bytes_per_dim: BKD_1D_BYTES_PER_DIM,
        reserved0: 0,
        max_points_in_leaf: max_points_u16,
        reserved1: 0,
        doc_count: doc_count as u32,
        point_count: point_count as u64,
        min_packed,
        max_packed,
        inner_offset: 0,
        inner_len: inner_buf.len() as u64,
        leaves_offset: 0,
        leaves_len,
        field_xxh3_64,
    };
    Ok((entry, inner_buf, leaves_guard, leaves_len))
}

#[allow(clippy::too_many_arguments)]
fn build_subtree_from_file(
    codec: &Bp128Codec,
    node_id: usize,
    subtree_leaves: usize,
    subtree_points: usize,
    reader: &mut BufReader<File>,
    pending_first: &mut Option<(u64, u32)>,
    inner_nodes: &mut [u8],
    leaf_offsets: &mut Vec<u32>,
    leaf_points: &mut Vec<(u64, u32)>,
    leaf_buf: &mut Vec<u8>,
    leaves_out: &mut BufWriter<File>,
    leaves_len: &mut u64,
    scratch: &mut LeafScratch,
) -> Result<(), BkdError> {
    let io_err = |err: std::io::Error| BkdError::InvalidConfig {
        reason: format!("BKD spill I/O error: {err}"),
    };
    let read_pt = |r: &mut BufReader<File>| -> Result<(u64, u32), BkdError> {
        let mut raw = [0u8; 12];
        r.read_exact(&mut raw).map_err(io_err)?;
        let key = u64::from_le_bytes(raw[0..8].try_into().expect("8B"));
        let doc = u32::from_le_bytes(raw[8..12].try_into().expect("4B"));
        Ok((key, doc))
    };

    if subtree_leaves == 1 {
        let units = u32::try_from(*leaves_len / (BKD_LEAF_ALIGN as u64)).map_err(|_| {
            BkdError::LayoutOverflow {
                reason: "leaf region offset exceeds u32 * 64B (256 GiB)",
            }
        })?;
        leaf_offsets.push(units);
        leaf_points.clear();
        for _ in 0..subtree_points {
            let pt = match pending_first.take() {
                Some(p) => p,
                None => read_pt(reader)?,
            };
            leaf_points.push(pt);
        }
        leaf_buf.clear();
        write_leaf(codec, leaf_points, leaf_buf, scratch)?;
        leaves_out.write_all(leaf_buf).map_err(io_err)?;
        *leaves_len = leaves_len.saturating_add(leaf_buf.len() as u64);
        return Ok(());
    }

    let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
    let left_points = ((subtree_points as u128) * (left_leaves as u128))
        .div_ceil(subtree_leaves as u128) as usize;
    let right_points = subtree_points - left_points;

    build_subtree_from_file(
        codec,
        node_id * 2,
        left_leaves,
        left_points,
        reader,
        pending_first,
        inner_nodes,
        leaf_offsets,
        leaf_points,
        leaf_buf,
        leaves_out,
        leaves_len,
        scratch,
    )?;
    let first_right = match pending_first.take() {
        Some(p) => p,
        None => read_pt(reader)?,
    };
    let node_pos = (node_id - 1) * BKD_INNER_NODE_LEN;
    inner_nodes[node_pos] = 0;
    inner_nodes[node_pos + 1..node_pos + BKD_INNER_NODE_LEN]
        .copy_from_slice(&first_right.0.to_be_bytes());
    *pending_first = Some(first_right);

    build_subtree_from_file(
        codec,
        node_id * 2 + 1,
        right_leaves,
        right_points,
        reader,
        pending_first,
        inner_nodes,
        leaf_offsets,
        leaf_points,
        leaf_buf,
        leaves_out,
        leaves_len,
        scratch,
    )
}

fn encode_field(
    codec: &Bp128Codec,
    mut field: BkdFieldBuilder,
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
            num_dims: BKD_1D_NUM_DIMS,
            bytes_per_dim: BKD_1D_BYTES_PER_DIM,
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
    if !field.presorted {
        field.points.sort_unstable();
    }
    let point_count = field.points.len();
    let min_packed = field.points[0].0.to_be_bytes();
    let max_packed = field.points[point_count - 1].0.to_be_bytes();

    let leaf_count = point_count.div_ceil(field.max_points_in_leaf);
    let leaf_count_u32 = u32::try_from(leaf_count).map_err(|_| BkdError::LayoutOverflow {
        reason: "leaf_count exceeds u32::MAX",
    })?;

    let mut inner_nodes = vec![0u8; (leaf_count - 1) * BKD_INNER_NODE_LEN];
    let mut leaf_offsets: Vec<u32> = Vec::with_capacity(leaf_count);
    let mut leaves_buf: Vec<u8> = Vec::with_capacity(point_count.saturating_mul(10));
    let mut scratch = LeafScratch::default();

    build_subtree(
        codec,
        1,
        leaf_count,
        &mut field.points,
        &mut inner_nodes,
        &mut leaf_offsets,
        &mut leaves_buf,
        &mut scratch,
    )?;

    debug_assert_eq!(leaf_offsets.len(), leaf_count);
    debug_assert!(leaves_buf.len().is_multiple_of(BKD_LEAF_ALIGN));

    let inner_len = BKD_INNER_HEADER_LEN
        .checked_add(inner_nodes.len())
        .and_then(|v| v.checked_add(leaf_count * 4))
        .ok_or(BkdError::LayoutOverflow {
            reason: "inner index byte length overflow",
        })?;
    let mut inner_buf = Vec::with_capacity(inner_len);
    inner_buf.extend_from_slice(&leaf_count_u32.to_le_bytes());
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

    Ok(BkdFieldDirEntry {
        field_id: field.field_id.as_u32(),
        key_kind: field.key_kind.as_u8(),
        num_dims: BKD_1D_NUM_DIMS,
        bytes_per_dim: BKD_1D_BYTES_PER_DIM,
        reserved0: 0,
        max_points_in_leaf: max_points_u16,
        reserved1: 0,
        doc_count,
        point_count: point_count as u64,
        min_packed,
        max_packed,
        inner_offset,
        inner_len: inner_buf.len() as u64,
        leaves_offset,
        leaves_len: leaves_buf.len() as u64,
        field_xxh3_64,
    })
}

#[derive(Default)]
struct LeafScratch {
    doc_stream: Vec<u8>,
    bp_block: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn build_subtree(
    codec: &Bp128Codec,
    node_id: usize,
    subtree_leaves: usize,
    slice: &mut [(u64, u32)],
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
        write_leaf(codec, slice, leaves_buf, scratch)?;
        return Ok(());
    }

    let (left_leaves, right_leaves) = split_leaf_counts(subtree_leaves);
    let left_points =
        ((slice.len() as u128) * (left_leaves as u128)).div_ceil(subtree_leaves as u128) as usize;
    let (left, right) = slice.split_at_mut(left_points);

    let split_value = right[0].0.to_be_bytes();
    let node_pos = (node_id - 1) * BKD_INNER_NODE_LEN;
    inner_nodes[node_pos] = 0; // split_dim = 0 in 1D
    inner_nodes[node_pos + 1..node_pos + BKD_INNER_NODE_LEN].copy_from_slice(&split_value);

    build_subtree(
        codec,
        node_id * 2,
        left_leaves,
        left,
        inner_nodes,
        leaf_offsets,
        leaves_buf,
        scratch,
    )?;
    build_subtree(
        codec,
        node_id * 2 + 1,
        right_leaves,
        right,
        inner_nodes,
        leaf_offsets,
        leaves_buf,
        scratch,
    )
}

fn write_leaf(
    codec: &Bp128Codec,
    slice: &mut [(u64, u32)],
    leaves_buf: &mut Vec<u8>,
    scratch: &mut LeafScratch,
) -> Result<(), BkdError> {
    debug_assert!(!slice.is_empty());
    let first_key = slice[0].0;
    let last_key = slice[slice.len() - 1].0;
    let xor = first_key ^ last_key;
    let common_prefix_len = if xor == 0 {
        BKD_KEY_BYTES_1D as u8
    } else {
        (xor.leading_zeros() / 8) as u8
    };
    let prefix_bytes = first_key.to_be_bytes();
    let cpl = usize::from(common_prefix_len);
    let suffix_len = BKD_KEY_BYTES_1D - cpl;

    // Re-sort within leaf by (doc_id, key) ascending so doc_ids are monotonic for BP128 delta coding.
    slice.sort_unstable_by_key(|&(key, doc_id)| (doc_id, key));

    let min_doc_id = slice[0].1;
    let max_doc_id = slice[slice.len() - 1].1;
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
        for (dst, &(_, doc_id)) in block_docs.iter_mut().zip(&slice[base..base + BLOCK_LEN]) {
            *dst = doc_id;
        }
        let (bit_width, written) =
            codec.pack_doc_ids(prev_doc, &block_docs, &mut scratch.bp_block)?;
        scratch.doc_stream[block_idx] = bit_width;
        scratch
            .doc_stream
            .extend_from_slice(&scratch.bp_block[..written]);
        prev_doc = block_docs[BLOCK_LEN - 1];
    }

    // Encode < 128 remainder directly with LEB128 varints (NOT encode_vint_tail, which rejects
    // delta == 0 on multi-valued documents).
    let tail_start = num_full * BLOCK_LEN;
    for &(_, doc_id) in &slice[tail_start..tail_start + rem] {
        encode_varint_u32(doc_id - prev_doc, &mut scratch.doc_stream);
        prev_doc = doc_id;
    }

    let doc_stream_len =
        u32::try_from(scratch.doc_stream.len()).map_err(|_| BkdError::LayoutOverflow {
            reason: "leaf doc_stream_len exceeds u32::MAX",
        })?;

    let leaf_header = BkdLeafHeader {
        point_count: point_count_u16,
        common_prefix_len,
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
    leaves_buf.extend_from_slice(&prefix_bytes[..cpl]);
    if suffix_len > 0 {
        for &(key, _) in slice.iter() {
            let key_bytes = key.to_be_bytes();
            leaves_buf.extend_from_slice(&key_bytes[cpl..]);
        }
    }
    leaves_buf.resize(leaf_start + padded, 0u8);
    Ok(())
}

/// Splits `subtree_leaves >= 2` into `(left_leaves, right_leaves)` matching a 1-indexed complete
/// binary tree whose bottom level is filled strictly left-to-right.
#[inline]
pub(crate) const fn split_leaf_counts(subtree_leaves: usize) -> (usize, usize) {
    let half = subtree_leaves.next_power_of_two() >> 1;
    let candidate = subtree_leaves - (half >> 1);
    let left_leaves = if candidate < half { candidate } else { half };
    (left_leaves, subtree_leaves - left_leaves)
}

#[inline]
fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let target = buf.len().next_multiple_of(align);
    if target > buf.len() {
        buf.resize(target, 0u8);
    }
}

#[inline]
fn validate_max_points_in_leaf(max_points_in_leaf: usize) -> Result<(), BkdError> {
    if max_points_in_leaf == 0 || max_points_in_leaf > usize::from(u16::MAX) {
        return Err(BkdError::InvalidConfig {
            reason: format!(
                "max_points_in_leaf {max_points_in_leaf} out of valid range 1..={}",
                u16::MAX
            ),
        });
    }
    Ok(())
}

#[inline]
fn validate_doc_id(doc_id: u32) -> Result<(), BkdError> {
    if doc_id > MAX_QSEG_DOC_COUNT {
        return Err(BkdError::DocIdExceedsLimit { doc_id });
    }
    Ok(())
}
