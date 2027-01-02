//! Lock-free per-thread DWPT (`DocumentsWriterPerThread`) in-memory indexing buffer and
//! compact arena structures.

use std::borrow::Cow;
use std::mem::size_of;
use std::sync::Arc;

use quorix_analysis::{
    AnalysisScratch, Analyzer, AnalyzerRegistry, DEFAULT_POSITION_INCREMENT_GAP,
    DEFAULT_POSITION_OFFSET_GAP, TokenStream,
};
use quorix_common::{
    CoarseMap, FieldId, PrimaryTerm, QuorixError, QuorixResult, SegmentUlid, SeqNo,
};
use quorix_storage::SOURCE_CODEC_RAW_UTF8;
use xxhash_rust::xxh3::xxh3_64;

use crate::dwpt::norms::int_to_byte4;
use crate::dwpt::version_map::{ConcurrencyCheck, DocOpType};
use crate::id_index::{DocumentId, IdEntry, IdIndexError};
use crate::postings::{
    PostingsSectionWriter, SparsePostingInput, SparseWeightQuant, TermPostingMeta,
    validate_sparse_weight,
};
use crate::qseg::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, FieldMinMaxStats, MAX_QSEG_DOC_COUNT,
};

const NONE_INDEX: u32 = u32::MAX;
const FAST_FIELD_SLOT_LIMIT: usize = 256;
const INITIAL_HASH_SLOTS: usize = 8;
const FIRST_SLICE_BYTES: usize = 16;
const MAX_SLICE_LEVEL: u8 = 10; // 16 << 10 = 16_384 bytes
const NEXT_PTR_BYTES: usize = 4;

/// Canonical field type tag tracked per [`FieldId`] inside a [`DwptBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DwptFieldKind {
    /// Analyzed full-text field with length norms and optional positions/offsets.
    Text,
    /// Unanalyzed exact-match string field with columnar keyword doc values.
    Keyword,
    /// Signed 64-bit integer with columnar doc values and 1D BKD points.
    Long,
    /// Unsigned 64-bit integer with columnar doc values and 1D BKD points.
    UnsignedLong,
    /// IEEE-754 `f64` with columnar doc values and 1D BKD points.
    Double,
    /// Boolean with inverted `"true"`/`"false"` postings and 1-byte doc values.
    Boolean,
    /// Millisecond Unix epoch timestamp backed by `i64` doc values and 1D BKD points.
    Date,
    /// Sparse feature map (`token -> positive f32 weight`) backed by `SPARSE_WEIGHT` postings.
    RankFeatures,
    /// Sparse vector (`token -> positive f32 weight`) backed by `SPARSE_WEIGHT` postings.
    SparseVector,
}

impl DwptFieldKind {
    /// Returns the canonical OpenSearch field type name recorded in `FIELD_INFOS`.
    #[must_use]
    pub const fn as_opensearch_type(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Keyword => "keyword",
            Self::Long => "long",
            Self::UnsignedLong => "unsigned_long",
            Self::Double => "double",
            Self::Boolean => "boolean",
            Self::Date => "date",
            Self::RankFeatures => "rank_features",
            Self::SparseVector => "sparse_vector",
        }
    }
}

/// A nested document of a block: its stored source, its depth below the root (1 for the first
/// nested level) and its fields. A block lists the deepest documents first, as Lucene does.
pub type NestedChild<'a> = (&'a [u8], u8, &'a [(FieldId, &'a str, DwptFieldValue<'a>)]);

/// Typed field value passed to [`DwptBuffer::index_document`] or `DwptPool::index_document`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DwptFieldValue<'a> {
    /// Full-text string analyzed through the field's [`Analyzer`].
    Text(&'a str),
    /// Exact unanalyzed keyword string.
    Keyword(&'a str),
    /// Signed 64-bit integer.
    Long(i64),
    /// Unsigned 64-bit integer.
    UnsignedLong(u64),
    /// Double-precision floating-point number.
    Double(f64),
    /// Boolean flag.
    Boolean(bool),
    /// Timestamp encoded as epoch milliseconds.
    DateEpochMillis(i64),
    /// Sparse feature map (`token -> positive f32 weight`) for `rank_features` fields.
    RankFeatures(&'a [(Cow<'a, str>, f32)]),
    /// Sparse vector (`token -> positive f32 weight`) for `sparse_vector` / `neural_sparse` fields.
    SparseVector(&'a [(Cow<'a, str>, f32)]),
}

impl DwptFieldValue<'_> {
    /// Returns the [`DwptFieldKind`] corresponding to this value variant.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> DwptFieldKind {
        match self {
            Self::Text(_) => DwptFieldKind::Text,
            Self::Keyword(_) => DwptFieldKind::Keyword,
            Self::Long(_) => DwptFieldKind::Long,
            Self::UnsignedLong(_) => DwptFieldKind::UnsignedLong,
            Self::Double(_) => DwptFieldKind::Double,
            Self::Boolean(_) => DwptFieldKind::Boolean,
            Self::DateEpochMillis(_) => DwptFieldKind::Date,
            Self::RankFeatures(_) => DwptFieldKind::RankFeatures,
            Self::SparseVector(_) => DwptFieldKind::SparseVector,
        }
    }
}

/// Borrowed document DTO ingested into a [`DwptBuffer`] or `DwptPool` without JSON DOM allocation.
#[derive(Debug, Clone)]
pub struct DwptDocument<'a> {
    /// User-provided `_id` or server-generated [`crate::id_index::FlakeId`].
    pub id: DocumentId,
    /// Write operation type (`Index` or `Create`).
    pub op_type: DocOpType,
    /// Optimistic concurrency precondition evaluated by `LiveVersionMap`.
    pub concurrency: ConcurrencyCheck,
    /// Shard primary term stamped on this operation.
    pub primary_term: PrimaryTerm,
    /// Ordered `(field_id, field_name, value)` slice; repeated `field_id`s mark `multi_valued`.
    pub fields: &'a [(FieldId, &'a str, DwptFieldValue<'a>)],
    /// Raw canonical UTF-8 JSON `_source` bytes stored with a `0x01` codec tag prefix.
    pub raw_source: &'a [u8],
}

/// Per-term metadata stored in [`TermDictArena`] without per-term `String` allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermEntry {
    /// Byte offset inside [`TermDictArena::term_bytes`].
    pub byte_start: u32,
    /// Byte length inside [`TermDictArena::term_bytes`].
    pub byte_len: u32,
    /// Number of distinct documents containing this term.
    pub doc_freq: u32,
    /// Sum of term frequencies across all documents in this DWPT.
    pub total_term_freq: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct HashSlot {
    /// Stored `term_id + 1`; `0` marks an empty slot.
    term_id_plus_1: u32,
    /// Upper 32 bits of the term's `xxh3_64` hash to skip byte comparisons on mismatches.
    fingerprint: u32,
}

#[derive(Debug, Clone, Copy)]
struct ChainState {
    head_slice: u32,
    cursor: u32,
    rem: u16,
    level: u8,
    _pad: u8,
}

#[derive(Debug, Clone, Copy)]
struct TermState {
    chain: ChainState,
    last_doc_id: u32,
}

#[derive(Debug, Clone, Copy)]
struct OffsetState {
    chain: ChainState,
    last_start_utf16: u32,
}

/// Encoding layout fixed for all terms inside a [`TermDictArena`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ArenaMode {
    #[default]
    Unset,
    DocsOnly,
    FreqsOnly,
    Positions,
    PositionsOffsets,
}

/// Event emitted while streaming a term's postings and optional position/offset deltas out of
/// [`TermDictArena`] with zero per-term allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermDecodeEvent {
    /// Start of a document posting (`doc_id` strictly ascending).
    DocStart(u32),
    /// One occurrence within the current document (`pos_delta`, optional `(start_utf16, end_utf16)`).
    Occ(u32, Option<(u32, u32)>),
    /// End of the current document posting with its exact term frequency (`>= 1`).
    DocEnd(u32, u32),
}

const POS_MARKER_DOC_DELTA_1: u8 = 0x00;
const POS_MARKER_DOC_DELTA_VARINT: u8 = 0x01;
const POS_VALUE_OFFSET: u64 = 2;

#[inline]
const fn slice_size_for_level(level: u8) -> usize {
    FIRST_SLICE_BYTES << level
}

#[inline]
fn encode_varint_u32_stack(mut val: u32, buf: &mut [u8; 5]) -> usize {
    let mut i = 0;
    loop {
        let low = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            buf[i] = low;
            return i + 1;
        }
        buf[i] = low | 0x80;
        i += 1;
    }
}

#[inline]
fn encode_varint_u64_stack(mut val: u64, buf: &mut [u8; 10]) -> usize {
    let mut i = 0;
    loop {
        let low = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            buf[i] = low;
            return i + 1;
        }
        buf[i] = low | 0x80;
        i += 1;
    }
}

#[inline]
const fn zigzag_encode_i64(val: i64) -> u64 {
    ((val << 1) ^ (val >> 63)) as u64
}

#[inline]
const fn zigzag_decode_i64(val: u64) -> i64 {
    ((val >> 1) as i64) ^ -((val & 1) as i64)
}

#[inline]
fn term_prefix_u64(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

fn alloc_slice(arena: &mut Vec<u8>, level: u8) -> QuorixResult<ChainState> {
    let total = slice_size_for_level(level);
    let start = u32::try_from(arena.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: "DWPT posting byte arena exceeded u32::MAX".to_owned(),
    })?;
    let end = arena
        .len()
        .checked_add(total)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "DWPT posting byte arena exceeded usize::MAX".to_owned(),
        })?;
    u32::try_from(end).map_err(|_| QuorixError::IllegalArgument {
        reason: "DWPT posting byte arena exceeded u32::MAX".to_owned(),
    })?;
    arena.resize(end, 0);
    arena[end - NEXT_PTR_BYTES..end].copy_from_slice(&NONE_INDEX.to_le_bytes());
    Ok(ChainState {
        head_slice: start,
        cursor: start,
        rem: (total - NEXT_PTR_BYTES) as u16,
        level,
        _pad: 0,
    })
}

#[inline]
fn append_bytes_to_chain(
    arena: &mut Vec<u8>,
    chain: &mut ChainState,
    src: &[u8],
) -> QuorixResult<usize> {
    let rem = chain.rem as usize;
    if src.len() <= rem {
        let cur = chain.cursor as usize;
        arena[cur..cur + src.len()].copy_from_slice(src);
        chain.cursor += src.len() as u32;
        chain.rem -= src.len() as u16;
        return Ok(0);
    }
    append_bytes_slow(arena, chain, src)
}

#[cold]
fn append_bytes_slow(
    arena: &mut Vec<u8>,
    chain: &mut ChainState,
    mut src: &[u8],
) -> QuorixResult<usize> {
    let start_len = arena.len();
    while !src.is_empty() {
        let rem = chain.rem as usize;
        if rem > 0 {
            let take = rem.min(src.len());
            let cur = chain.cursor as usize;
            arena[cur..cur + take].copy_from_slice(&src[..take]);
            chain.cursor += take as u32;
            chain.rem -= take as u16;
            src = &src[take..];
        }
        if !src.is_empty() {
            let link_off = chain.cursor as usize;
            let next_level = (chain.level + 1).min(MAX_SLICE_LEVEL);
            let next = alloc_slice(arena, next_level)?;
            arena[link_off..link_off + NEXT_PTR_BYTES]
                .copy_from_slice(&next.head_slice.to_le_bytes());
            chain.cursor = next.cursor;
            chain.rem = next.rem;
            chain.level = next.level;
        }
    }
    Ok(arena.len() - start_len)
}

#[inline]
fn append_varint_u32(arena: &mut Vec<u8>, chain: &mut ChainState, val: u32) -> QuorixResult<usize> {
    let mut buf = [0u8; 5];
    let n = encode_varint_u32_stack(val, &mut buf);
    append_bytes_to_chain(arena, chain, &buf[..n])
}

#[inline]
fn append_varint_u64(arena: &mut Vec<u8>, chain: &mut ChainState, val: u64) -> QuorixResult<usize> {
    let mut buf = [0u8; 10];
    let n = encode_varint_u64_stack(val, &mut buf);
    append_bytes_to_chain(arena, chain, &buf[..n])
}

struct ChainCursor<'a> {
    arena: &'a [u8],
    cursor: usize,
    payload_end: usize,
    tail_cursor: usize,
    level: u8,
}

impl<'a> ChainCursor<'a> {
    #[inline]
    fn new(arena: &'a [u8], chain: &ChainState) -> Self {
        let head = chain.head_slice as usize;
        Self {
            arena,
            cursor: head,
            payload_end: head + slice_size_for_level(0) - NEXT_PTR_BYTES,
            tail_cursor: chain.cursor as usize,
            level: 0,
        }
    }

    #[inline]
    fn advance_slice(&mut self) -> bool {
        if self.cursor == self.tail_cursor {
            return false;
        }
        if self.cursor == self.payload_end {
            let next = u32::from_le_bytes(
                self.arena[self.cursor..self.cursor + NEXT_PTR_BYTES]
                    .try_into()
                    .expect("4-byte slice link"),
            ) as usize;
            self.level = (self.level + 1).min(MAX_SLICE_LEVEL);
            self.cursor = next;
            self.payload_end = next + slice_size_for_level(self.level) - NEXT_PTR_BYTES;
            if self.cursor == self.tail_cursor {
                return false;
            }
        }
        true
    }

    #[inline]
    fn peek_byte(&mut self) -> Option<u8> {
        if !self.advance_slice() {
            return None;
        }
        Some(self.arena[self.cursor])
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        if !self.advance_slice() {
            return None;
        }
        let b = self.arena[self.cursor];
        self.cursor += 1;
        Some(b)
    }

    #[inline]
    fn read_varint_u32(&mut self) -> Option<u32> {
        let first = self.next_byte()?;
        if first < 0x80 {
            return Some(u32::from(first));
        }
        let mut val = u32::from(first & 0x7F);
        let mut shift = 7u32;
        loop {
            let b = self.next_byte()?;
            val |= u32::from(b & 0x7F) << shift;
            if b < 0x80 {
                return Some(val);
            }
            shift += 7;
        }
    }

    #[inline]
    fn read_varint_u64(&mut self) -> Option<u64> {
        let first = self.next_byte()?;
        if first < 0x80 {
            return Some(u64::from(first));
        }
        let mut val = u64::from(first & 0x7F);
        let mut shift = 7u32;
        loop {
            let b = self.next_byte()?;
            val |= u64::from(b & 0x7F) << shift;
            if b < 0x80 {
                return Some(val);
            }
            shift += 7;
        }
    }
}

/// Compact arena storing deduplicated UTF-8 terms in one open-addressed table, variable-length
/// delta-encoded postings/positions in growing byte slices inside one arena, and optional UTF-16
/// offsets in a second slice arena allocated only for offset-enabled fields.
#[derive(Debug, Default)]
pub struct TermDictArena {
    mode: ArenaMode,
    term_bytes: Vec<u8>,
    terms: Vec<TermEntry>,
    states: Vec<TermState>,
    last_pos: Vec<u32>,
    pending_tf: Vec<u32>,
    slots: Vec<HashSlot>,
    posting_bytes: Vec<u8>,
    offset_states: Vec<OffsetState>,
    offset_bytes: Vec<u8>,
    posting_count: usize,
    position_count: usize,
}

impl TermDictArena {
    /// Creates an empty term dictionary arena whose encoding mode is fixed on the first write.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn with_mode(mode: ArenaMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    /// Inserts one occurrence of `term` in `doc_id` with optional `(position, start_utf16, end_utf16)`.
    ///
    /// Returns `(is_new_doc_for_term, estimated_bytes_added)`.
    pub fn add_occurrence(
        &mut self,
        term: &str,
        doc_id: u32,
        pos_offset: Option<(u32, u32, u32)>,
    ) -> QuorixResult<(bool, usize)> {
        match pos_offset {
            Some((position, start_utf16, end_utf16)) => {
                self.insert_occurrence(term, doc_id, Some(position), Some((start_utf16, end_utf16)))
            }
            None => self.insert_occurrence(term, doc_id, None, None),
        }
    }

    /// Inserts one occurrence of `term` in `doc_id` storing only `position` (zero offset bytes).
    ///
    /// Returns `(is_new_doc_for_term, estimated_bytes_added)`.
    pub fn add_occurrence_position(
        &mut self,
        term: &str,
        doc_id: u32,
        position: u32,
    ) -> QuorixResult<(bool, usize)> {
        self.insert_occurrence(term, doc_id, Some(position), None)
    }

    fn resolve_mode(
        &mut self,
        position: Option<u32>,
        offset: Option<(u32, u32)>,
    ) -> QuorixResult<ArenaMode> {
        let want = match (position, offset) {
            (Some(_), Some(_)) => ArenaMode::PositionsOffsets,
            (Some(_), None) => ArenaMode::Positions,
            (None, _) => ArenaMode::FreqsOnly,
        };
        match (self.mode, want) {
            (ArenaMode::Unset, _) => {
                self.mode = want;
                Ok(want)
            }
            (m, w) if m == w => Ok(m),
            (ArenaMode::DocsOnly, ArenaMode::FreqsOnly) => Ok(ArenaMode::DocsOnly),
            (ArenaMode::PositionsOffsets, ArenaMode::Positions) => Ok(ArenaMode::PositionsOffsets),
            (m, w) => Err(QuorixError::IllegalArgument {
                reason: format!("incompatible TermDictArena write mode {w:?} for arena mode {m:?}"),
            }),
        }
    }

    #[inline]
    fn find_term_id_or_empty(&self, hash: u64, raw: &[u8]) -> Result<u32, usize> {
        if self.slots.is_empty() {
            return Err(0);
        }
        let mask = self.slots.len() - 1;
        let fp = (hash >> 32) as u32;
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.term_id_plus_1 == 0 {
                return Err(idx);
            }
            if slot.fingerprint == fp {
                let id = slot.term_id_plus_1 - 1;
                let e = &self.terms[id as usize];
                let s = e.byte_start as usize;
                if &self.term_bytes[s..s + e.byte_len as usize] == raw {
                    return Ok(id);
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn grow_slots(&mut self) -> QuorixResult<usize> {
        let old_len = self.slots.len();
        let new_len = if old_len == 0 {
            INITIAL_HASH_SLOTS
        } else {
            old_len
                .checked_mul(2)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "DWPT term hash table exceeded usize::MAX".to_owned(),
                })?
        };
        let mut new_slots = vec![HashSlot::default(); new_len];
        let mask = new_len - 1;
        for (id, entry) in self.terms.iter().enumerate() {
            let s = entry.byte_start as usize;
            let hash = xxh3_64(&self.term_bytes[s..s + entry.byte_len as usize]);
            let fp = (hash >> 32) as u32;
            let mut idx = (hash as usize) & mask;
            while new_slots[idx].term_id_plus_1 != 0 {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = HashSlot {
                term_id_plus_1: id as u32 + 1,
                fingerprint: fp,
            };
        }
        self.slots = new_slots;
        Ok((new_len - old_len) * size_of::<HashSlot>())
    }

    fn insert_occurrence(
        &mut self,
        term: &str,
        doc_id: u32,
        position: Option<u32>,
        offset: Option<(u32, u32)>,
    ) -> QuorixResult<(bool, usize)> {
        let mode = self.resolve_mode(position, offset)?;
        let mut bytes_added = 0usize;
        let raw = term.as_bytes();
        let hash = xxh3_64(raw);

        let term_id = match self.find_term_id_or_empty(hash, raw) {
            Ok(id) => id as usize,
            Err(empty_slot) => {
                let byte_start = u32::try_from(self.term_bytes.len()).map_err(|_| {
                    QuorixError::IllegalArgument {
                        reason: "DWPT term byte arena exceeded u32::MAX".to_owned(),
                    }
                })?;
                let byte_len =
                    u32::try_from(raw.len()).map_err(|_| QuorixError::IllegalArgument {
                        reason: "DWPT term byte length exceeded u32::MAX".to_owned(),
                    })?;
                let new_id =
                    u32::try_from(self.terms.len()).map_err(|_| QuorixError::IllegalArgument {
                        reason: "DWPT unique term count exceeded u32::MAX".to_owned(),
                    })?;
                let id_plus_1 =
                    new_id
                        .checked_add(1)
                        .ok_or_else(|| QuorixError::IllegalArgument {
                            reason: "DWPT unique term count exceeded u32::MAX - 1".to_owned(),
                        })?;

                let slot_idx = if self.slots.is_empty()
                    || self.terms.len() >= self.slots.len() - self.slots.len() / 4
                {
                    bytes_added += self.grow_slots()?;
                    let mask = self.slots.len() - 1;
                    let mut idx = (hash as usize) & mask;
                    while self.slots[idx].term_id_plus_1 != 0 {
                        idx = (idx + 1) & mask;
                    }
                    idx
                } else {
                    empty_slot
                };

                self.term_bytes.extend_from_slice(raw);
                bytes_added += raw.len();

                let mut chain = alloc_slice(&mut self.posting_bytes, 0)?;
                bytes_added += FIRST_SLICE_BYTES;
                bytes_added += append_varint_u32(&mut self.posting_bytes, &mut chain, doc_id)?;

                self.slots[slot_idx] = HashSlot {
                    term_id_plus_1: id_plus_1,
                    fingerprint: (hash >> 32) as u32,
                };
                self.terms.push(TermEntry {
                    byte_start,
                    byte_len,
                    doc_freq: 1,
                    total_term_freq: 1,
                });
                self.states.push(TermState {
                    chain,
                    last_doc_id: doc_id,
                });
                bytes_added += size_of::<TermEntry>() + size_of::<TermState>();

                match mode {
                    ArenaMode::Unset | ArenaMode::DocsOnly => {}
                    ArenaMode::FreqsOnly => {
                        self.pending_tf.push(1);
                        bytes_added += size_of::<u32>();
                    }
                    ArenaMode::Positions => {
                        let pos = position.expect("positions mode requires position");
                        bytes_added += append_varint_u64(
                            &mut self.posting_bytes,
                            &mut self.states[new_id as usize].chain,
                            u64::from(pos) + POS_VALUE_OFFSET,
                        )?;
                        self.last_pos.push(pos);
                        self.position_count += 1;
                        bytes_added += size_of::<u32>();
                    }
                    ArenaMode::PositionsOffsets => {
                        let pos = position.expect("offsets mode requires position");
                        let (start_u16, end_u16) = offset.unwrap_or((0, 0));
                        bytes_added += append_varint_u64(
                            &mut self.posting_bytes,
                            &mut self.states[new_id as usize].chain,
                            u64::from(pos) + POS_VALUE_OFFSET,
                        )?;
                        let mut off_chain = alloc_slice(&mut self.offset_bytes, 0)?;
                        bytes_added += FIRST_SLICE_BYTES;
                        let start_zz = zigzag_encode_i64(i64::from(start_u16));
                        let span_zz = zigzag_encode_i64(i64::from(end_u16) - i64::from(start_u16));
                        bytes_added +=
                            append_varint_u64(&mut self.offset_bytes, &mut off_chain, start_zz)?;
                        bytes_added +=
                            append_varint_u64(&mut self.offset_bytes, &mut off_chain, span_zz)?;
                        self.offset_states.push(OffsetState {
                            chain: off_chain,
                            last_start_utf16: start_u16,
                        });
                        self.last_pos.push(pos);
                        self.position_count += 1;
                        bytes_added += size_of::<u32>() + size_of::<OffsetState>();
                    }
                }

                self.posting_count += 1;
                return Ok((true, bytes_added));
            }
        };

        let last_doc_id = self.states[term_id].last_doc_id;
        if doc_id < last_doc_id {
            return Err(QuorixError::IllegalArgument {
                reason: format!("DWPT posting doc_id decreased from {last_doc_id} to {doc_id}"),
            });
        }

        if doc_id == last_doc_id {
            match mode {
                ArenaMode::Unset | ArenaMode::DocsOnly => {}
                ArenaMode::FreqsOnly => {
                    self.pending_tf[term_id] = self.pending_tf[term_id].saturating_add(1);
                }
                ArenaMode::Positions => {
                    let pos = position.expect("positions mode requires position");
                    let prev_pos = self.last_pos[term_id];
                    let pos_delta = pos.checked_sub(prev_pos).ok_or_else(|| {
                        QuorixError::IllegalArgument {
                            reason: format!(
                                "DWPT position decreased from {prev_pos} to {pos} in doc {doc_id}"
                            ),
                        }
                    })?;
                    bytes_added += append_varint_u64(
                        &mut self.posting_bytes,
                        &mut self.states[term_id].chain,
                        u64::from(pos_delta) + POS_VALUE_OFFSET,
                    )?;
                    self.last_pos[term_id] = pos;
                    self.position_count += 1;
                }
                ArenaMode::PositionsOffsets => {
                    let pos = position.expect("offsets mode requires position");
                    let (start_u16, end_u16) = offset.unwrap_or((0, 0));
                    let prev_pos = self.last_pos[term_id];
                    let pos_delta = pos.checked_sub(prev_pos).ok_or_else(|| {
                        QuorixError::IllegalArgument {
                            reason: format!(
                                "DWPT position decreased from {prev_pos} to {pos} in doc {doc_id}"
                            ),
                        }
                    })?;
                    bytes_added += append_varint_u64(
                        &mut self.posting_bytes,
                        &mut self.states[term_id].chain,
                        u64::from(pos_delta) + POS_VALUE_OFFSET,
                    )?;
                    let off_state = &mut self.offset_states[term_id];
                    let start_zz = zigzag_encode_i64(
                        i64::from(start_u16) - i64::from(off_state.last_start_utf16),
                    );
                    let span_zz = zigzag_encode_i64(i64::from(end_u16) - i64::from(start_u16));
                    bytes_added +=
                        append_varint_u64(&mut self.offset_bytes, &mut off_state.chain, start_zz)?;
                    bytes_added +=
                        append_varint_u64(&mut self.offset_bytes, &mut off_state.chain, span_zz)?;
                    off_state.last_start_utf16 = start_u16;
                    self.last_pos[term_id] = pos;
                    self.position_count += 1;
                }
            }
            self.terms[term_id].total_term_freq =
                self.terms[term_id].total_term_freq.saturating_add(1);
            return Ok((false, bytes_added));
        }

        let doc_delta = doc_id - last_doc_id;
        match mode {
            ArenaMode::Unset | ArenaMode::DocsOnly => {
                bytes_added += append_varint_u32(
                    &mut self.posting_bytes,
                    &mut self.states[term_id].chain,
                    doc_delta,
                )?;
            }
            ArenaMode::FreqsOnly => {
                let prev_tf = self.pending_tf[term_id];
                bytes_added += append_varint_u32(
                    &mut self.posting_bytes,
                    &mut self.states[term_id].chain,
                    prev_tf,
                )?;
                bytes_added += append_varint_u32(
                    &mut self.posting_bytes,
                    &mut self.states[term_id].chain,
                    doc_delta,
                )?;
                self.pending_tf[term_id] = 1;
            }
            ArenaMode::Positions => {
                let pos = position.expect("positions mode requires position");
                let chain = &mut self.states[term_id].chain;
                if doc_delta == 1 {
                    bytes_added += append_bytes_to_chain(
                        &mut self.posting_bytes,
                        chain,
                        &[POS_MARKER_DOC_DELTA_1],
                    )?;
                } else {
                    bytes_added += append_bytes_to_chain(
                        &mut self.posting_bytes,
                        chain,
                        &[POS_MARKER_DOC_DELTA_VARINT],
                    )?;
                    bytes_added += append_varint_u32(&mut self.posting_bytes, chain, doc_delta)?;
                }
                bytes_added += append_varint_u64(
                    &mut self.posting_bytes,
                    chain,
                    u64::from(pos) + POS_VALUE_OFFSET,
                )?;
                self.last_pos[term_id] = pos;
                self.position_count += 1;
            }
            ArenaMode::PositionsOffsets => {
                let pos = position.expect("offsets mode requires position");
                let (start_u16, end_u16) = offset.unwrap_or((0, 0));
                let chain = &mut self.states[term_id].chain;
                if doc_delta == 1 {
                    bytes_added += append_bytes_to_chain(
                        &mut self.posting_bytes,
                        chain,
                        &[POS_MARKER_DOC_DELTA_1],
                    )?;
                } else {
                    bytes_added += append_bytes_to_chain(
                        &mut self.posting_bytes,
                        chain,
                        &[POS_MARKER_DOC_DELTA_VARINT],
                    )?;
                    bytes_added += append_varint_u32(&mut self.posting_bytes, chain, doc_delta)?;
                }
                bytes_added += append_varint_u64(
                    &mut self.posting_bytes,
                    chain,
                    u64::from(pos) + POS_VALUE_OFFSET,
                )?;
                let off_state = &mut self.offset_states[term_id];
                let start_zz = zigzag_encode_i64(i64::from(start_u16));
                let span_zz = zigzag_encode_i64(i64::from(end_u16) - i64::from(start_u16));
                bytes_added +=
                    append_varint_u64(&mut self.offset_bytes, &mut off_state.chain, start_zz)?;
                bytes_added +=
                    append_varint_u64(&mut self.offset_bytes, &mut off_state.chain, span_zz)?;
                off_state.last_start_utf16 = start_u16;
                self.last_pos[term_id] = pos;
                self.position_count += 1;
            }
        }

        self.states[term_id].last_doc_id = doc_id;
        let entry = &mut self.terms[term_id];
        entry.doc_freq = entry.doc_freq.saturating_add(1);
        entry.total_term_freq = entry.total_term_freq.saturating_add(1);
        self.posting_count += 1;
        Ok((true, bytes_added))
    }

    /// Returns the heap bytes currently allocated by this arena (vector capacities, not just
    /// bytes in use).
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.term_bytes.capacity()
            + self.terms.capacity() * size_of::<TermEntry>()
            + self.states.capacity() * size_of::<TermState>()
            + self.last_pos.capacity() * size_of::<u32>()
            + self.pending_tf.capacity() * size_of::<u32>()
            + self.slots.capacity() * size_of::<HashSlot>()
            + self.posting_bytes.capacity()
            + self.offset_states.capacity() * size_of::<OffsetState>()
            + self.offset_bytes.capacity()
    }

    /// Returns `true` when UTF-16 offsets are buffered alongside positions.
    #[inline]
    #[must_use]
    pub fn has_offsets(&self) -> bool {
        self.mode == ArenaMode::PositionsOffsets && self.position_count > 0
    }

    /// Returns the number of unique terms buffered in this field arena.
    #[inline]
    #[must_use]
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Returns the total number of `(doc_id, tf)` posting records buffered in this arena.
    #[inline]
    #[must_use]
    pub const fn posting_count(&self) -> usize {
        self.posting_count
    }

    /// Returns the total number of position records buffered in this arena.
    #[inline]
    #[must_use]
    pub const fn position_count(&self) -> usize {
        self.position_count
    }

    /// Returns the UTF-8 byte slice for `term_id`.
    #[inline]
    #[must_use]
    pub fn term_bytes(&self, term_id: u32) -> Option<&[u8]> {
        let entry = self.terms.get(term_id as usize)?;
        let start = entry.byte_start as usize;
        let end = start + entry.byte_len as usize;
        Some(&self.term_bytes[start..end])
    }

    /// Returns the UTF-8 `&str` for `term_id`.
    #[inline]
    #[must_use]
    pub fn term_str(&self, term_id: u32) -> Option<&str> {
        let bytes = self.term_bytes(term_id)?;
        std::str::from_utf8(bytes).ok()
    }

    /// Looks up the numeric `term_id` for `term`.
    #[must_use]
    pub fn lookup_term(&self, term: &str) -> Option<u32> {
        let raw = term.as_bytes();
        self.find_term_id_or_empty(xxh3_64(raw), raw).ok()
    }

    /// Returns the [`TermEntry`] metadata for `term_id`.
    #[inline]
    #[must_use]
    pub fn term_entry(&self, term_id: u32) -> Option<&TermEntry> {
        self.terms.get(term_id as usize)
    }

    /// Walks all `(doc_id, tf)` postings for `term_id` in ascending `doc_id` order without
    /// allocating a posting list.
    pub fn for_each_posting_by_id<F>(&self, term_id: u32, mut f: F) -> usize
    where
        F: FnMut(u32, u32),
    {
        let Some(state) = self.states.get(term_id as usize) else {
            return 0;
        };
        let mut cursor = ChainCursor::new(&self.posting_bytes, &state.chain);
        let Some(mut doc_id) = cursor.read_varint_u32() else {
            return 0;
        };
        let mut visited = 0usize;
        match self.mode {
            ArenaMode::Unset | ArenaMode::DocsOnly => loop {
                f(doc_id, 1);
                visited += 1;
                let Some(delta) = cursor.read_varint_u32() else {
                    break;
                };
                doc_id += delta;
            },
            ArenaMode::FreqsOnly => {
                let tail_tf = self.pending_tf[term_id as usize];
                loop {
                    let Some(tf) = cursor.read_varint_u32() else {
                        f(doc_id, tail_tf);
                        visited += 1;
                        break;
                    };
                    f(doc_id, tf);
                    visited += 1;
                    let Some(delta) = cursor.read_varint_u32() else {
                        break;
                    };
                    doc_id += delta;
                }
            }
            ArenaMode::Positions | ArenaMode::PositionsOffsets => {
                let mut tf = 0u32;
                loop {
                    match cursor.peek_byte() {
                        None => {
                            f(doc_id, tf.max(1));
                            visited += 1;
                            break;
                        }
                        Some(POS_MARKER_DOC_DELTA_1) => {
                            let _ = cursor.next_byte();
                            f(doc_id, tf.max(1));
                            visited += 1;
                            doc_id += 1;
                            tf = 0;
                        }
                        Some(POS_MARKER_DOC_DELTA_VARINT) => {
                            let _ = cursor.next_byte();
                            f(doc_id, tf.max(1));
                            visited += 1;
                            let Some(delta) = cursor.read_varint_u32() else {
                                break;
                            };
                            doc_id += delta;
                            tf = 0;
                        }
                        Some(_) => {
                            let _ = cursor.read_varint_u64();
                            tf = tf.saturating_add(1);
                        }
                    }
                }
            }
        }
        visited
    }

    fn visit_term<E, F>(&self, term_id: u32, mut f: F) -> Result<usize, E>
    where
        F: FnMut(TermDecodeEvent) -> Result<(), E>,
    {
        let Some(state) = self.states.get(term_id as usize) else {
            return Ok(0);
        };
        let mut cursor = ChainCursor::new(&self.posting_bytes, &state.chain);
        let Some(mut doc_id) = cursor.read_varint_u32() else {
            return Ok(0);
        };
        let mut visited = 0usize;
        match self.mode {
            ArenaMode::Unset | ArenaMode::DocsOnly => loop {
                f(TermDecodeEvent::DocStart(doc_id))?;
                f(TermDecodeEvent::DocEnd(doc_id, 1))?;
                visited += 1;
                let Some(delta) = cursor.read_varint_u32() else {
                    break;
                };
                doc_id += delta;
            },
            ArenaMode::FreqsOnly => {
                let tail_tf = self.pending_tf[term_id as usize];
                loop {
                    f(TermDecodeEvent::DocStart(doc_id))?;
                    let Some(tf) = cursor.read_varint_u32() else {
                        f(TermDecodeEvent::DocEnd(doc_id, tail_tf))?;
                        visited += 1;
                        break;
                    };
                    f(TermDecodeEvent::DocEnd(doc_id, tf))?;
                    visited += 1;
                    let Some(delta) = cursor.read_varint_u32() else {
                        break;
                    };
                    doc_id += delta;
                }
            }
            ArenaMode::Positions => {
                f(TermDecodeEvent::DocStart(doc_id))?;
                let mut tf = 0u32;
                loop {
                    match cursor.peek_byte() {
                        None => {
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            break;
                        }
                        Some(POS_MARKER_DOC_DELTA_1) => {
                            let _ = cursor.next_byte();
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            doc_id += 1;
                            tf = 0;
                            f(TermDecodeEvent::DocStart(doc_id))?;
                        }
                        Some(POS_MARKER_DOC_DELTA_VARINT) => {
                            let _ = cursor.next_byte();
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            let Some(delta) = cursor.read_varint_u32() else {
                                break;
                            };
                            doc_id += delta;
                            tf = 0;
                            f(TermDecodeEvent::DocStart(doc_id))?;
                        }
                        Some(_) => {
                            let Some(raw_pos) = cursor.read_varint_u64() else {
                                break;
                            };
                            let pos_delta = (raw_pos - POS_VALUE_OFFSET) as u32;
                            tf = tf.saturating_add(1);
                            f(TermDecodeEvent::Occ(pos_delta, None))?;
                        }
                    }
                }
            }
            ArenaMode::PositionsOffsets => {
                let mut off_cursor = ChainCursor::new(
                    &self.offset_bytes,
                    &self.offset_states[term_id as usize].chain,
                );
                let mut prev_start = 0i64;
                f(TermDecodeEvent::DocStart(doc_id))?;
                let mut tf = 0u32;
                loop {
                    match cursor.peek_byte() {
                        None => {
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            break;
                        }
                        Some(POS_MARKER_DOC_DELTA_1) => {
                            let _ = cursor.next_byte();
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            doc_id += 1;
                            tf = 0;
                            prev_start = 0;
                            f(TermDecodeEvent::DocStart(doc_id))?;
                        }
                        Some(POS_MARKER_DOC_DELTA_VARINT) => {
                            let _ = cursor.next_byte();
                            f(TermDecodeEvent::DocEnd(doc_id, tf.max(1)))?;
                            visited += 1;
                            let Some(delta) = cursor.read_varint_u32() else {
                                break;
                            };
                            doc_id += delta;
                            tf = 0;
                            prev_start = 0;
                            f(TermDecodeEvent::DocStart(doc_id))?;
                        }
                        Some(_) => {
                            let Some(raw_pos) = cursor.read_varint_u64() else {
                                break;
                            };
                            let Some(start_zz) = off_cursor.read_varint_u64() else {
                                break;
                            };
                            let Some(span_zz) = off_cursor.read_varint_u64() else {
                                break;
                            };
                            let pos_delta = (raw_pos - POS_VALUE_OFFSET) as u32;
                            let start = prev_start + zigzag_decode_i64(start_zz);
                            let end = start + zigzag_decode_i64(span_zz);
                            prev_start = start;
                            tf = tf.saturating_add(1);
                            f(TermDecodeEvent::Occ(
                                pos_delta,
                                Some((start as u32, end as u32)),
                            ))?;
                        }
                    }
                }
            }
        }
        Ok(visited)
    }

    /// Streams a term's postings and delta-encoded positions (plus optional UTF-16 offsets)
    /// directly from the slice chains with zero per-term allocations.
    pub fn decode_term_by_id<E, F>(&self, term_id: u32, f: F) -> Result<usize, E>
    where
        F: FnMut(TermDecodeEvent) -> Result<(), E>,
    {
        self.visit_term(term_id, f)
    }

    /// Collects all `(doc_id, tf)` postings buffered for `term` in ascending `doc_id` order.
    #[must_use]
    pub fn postings_for_term(&self, term: &str) -> Vec<(u32, u32)> {
        let Some(term_id) = self.lookup_term(term) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(self.terms[term_id as usize].doc_freq as usize);
        self.for_each_posting_by_id(term_id, |doc_id, tf| out.push((doc_id, tf)));
        out
    }

    /// Walks all `(doc_id, tf)` postings for `term_id` in a single pass, invoking
    /// `f(doc_id, tf, positions)` where `positions` yields `(position, start_utf16, end_utf16)`.
    ///
    /// Returns the number of postings visited (`0` if `term_id` is out of range).
    pub fn for_each_posting_with_positions_by_id<F>(&self, term_id: u32, mut f: F) -> usize
    where
        F: FnMut(u32, u32, &mut dyn Iterator<Item = (u32, u32, u32)>),
    {
        let mut cur_pos = 0u32;
        let mut doc_occs: Vec<(u32, u32, u32)> = Vec::new();
        self.visit_term::<std::convert::Infallible, _>(term_id, |ev| {
            match ev {
                TermDecodeEvent::DocStart(_) => {
                    cur_pos = 0;
                    doc_occs.clear();
                }
                TermDecodeEvent::Occ(pos_delta, off) => {
                    cur_pos = cur_pos.saturating_add(pos_delta);
                    let (s, e) = off.unwrap_or((0, 0));
                    doc_occs.push((cur_pos, s, e));
                }
                TermDecodeEvent::DocEnd(doc_id, tf) => {
                    let mut iter = doc_occs.drain(..);
                    f(doc_id, tf, &mut iter);
                }
            }
            Ok(())
        })
        .unwrap_or(0)
    }

    /// Walks all `(doc_id, tf)` postings for `term_id` in a single pass, invoking
    /// `f(doc_id, tf, positions)` where `positions` yields `(position, Option<(start_utf16, end_utf16)>)`.
    ///
    /// Returns the number of postings visited (`0` if `term_id` is out of range).
    pub fn for_each_posting_positions_by_id<F>(&self, term_id: u32, mut f: F) -> usize
    where
        F: FnMut(u32, u32, &mut dyn Iterator<Item = (u32, Option<(u32, u32)>)>),
    {
        let mut cur_pos = 0u32;
        let mut doc_occs: Vec<(u32, Option<(u32, u32)>)> = Vec::new();
        self.visit_term::<std::convert::Infallible, _>(term_id, |ev| {
            match ev {
                TermDecodeEvent::DocStart(_) => {
                    cur_pos = 0;
                    doc_occs.clear();
                }
                TermDecodeEvent::Occ(pos_delta, off) => {
                    cur_pos = cur_pos.saturating_add(pos_delta);
                    doc_occs.push((cur_pos, off));
                }
                TermDecodeEvent::DocEnd(doc_id, tf) => {
                    let mut iter = doc_occs.drain(..);
                    f(doc_id, tf, &mut iter);
                }
            }
            Ok(())
        })
        .unwrap_or(0)
    }

    /// Collects all `(position, start_utf16, end_utf16)` entries buffered for `(term, doc_id)`.
    #[must_use]
    pub fn positions_for_term_doc(&self, term: &str, target_doc_id: u32) -> Vec<(u32, u32, u32)> {
        let Some(term_id) = self.lookup_term(term) else {
            return Vec::new();
        };
        let mut cur_doc = 0u32;
        let mut cur_pos = 0u32;
        let mut found: Vec<(u32, u32, u32)> = Vec::new();
        let _ = self.visit_term::<(), _>(term_id, |ev| {
            match ev {
                TermDecodeEvent::DocStart(doc_id) => {
                    cur_doc = doc_id;
                    cur_pos = 0;
                    if doc_id > target_doc_id {
                        return Err(());
                    }
                }
                TermDecodeEvent::Occ(pos_delta, off) => {
                    cur_pos = cur_pos.saturating_add(pos_delta);
                    if cur_doc == target_doc_id {
                        let (s, e) = off.unwrap_or((0, 0));
                        found.push((cur_pos, s, e));
                    }
                }
                TermDecodeEvent::DocEnd(doc_id, _) => {
                    if doc_id == target_doc_id {
                        return Err(());
                    }
                }
            }
            Ok(())
        });
        found
    }

    /// Returns all buffered `term_id`s sorted lexicographically by UTF-8 bytes, sorting first by
    /// an 8-byte big-endian prefix and comparing the remaining bytes only on prefix ties.
    #[must_use]
    pub fn sorted_term_ids(&self) -> Vec<u32> {
        let term_bytes = &self.term_bytes;
        let terms = &self.terms;
        let mut keyed: Vec<(u64, u32)> = (0..terms.len() as u32)
            .map(|id| {
                let e = &terms[id as usize];
                let s = e.byte_start as usize;
                (term_prefix_u64(&term_bytes[s..s + e.byte_len as usize]), id)
            })
            .collect();
        keyed.sort_unstable_by(|&(pa, ia), &(pb, ib)| {
            pa.cmp(&pb).then_with(|| {
                let ea = &terms[ia as usize];
                let eb = &terms[ib as usize];
                let ba =
                    &term_bytes[ea.byte_start as usize..(ea.byte_start + ea.byte_len) as usize];
                let bb =
                    &term_bytes[eb.byte_start as usize..(eb.byte_start + eb.byte_len) as usize];
                if ba.len() > 8 && bb.len() > 8 {
                    ba[8..].cmp(&bb[8..])
                } else {
                    ba.cmp(bb)
                }
            })
        });
        keyed.into_iter().map(|(_, id)| id).collect()
    }
}

/// Columnar numeric doc values buffer storing parallel `doc_ids` and values.
#[derive(Debug, Default)]
pub struct NumericDocValues<T> {
    /// Segment-local document ordinals containing a value.
    pub doc_ids: Vec<u32>,
    /// Columnar values aligned 1:1 with [`Self::doc_ids`].
    pub values: Vec<T>,
}

impl<T> NumericDocValues<T> {
    /// Returns the heap bytes allocated by both columns.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.doc_ids.capacity() * size_of::<u32>() + self.values.capacity() * size_of::<T>()
    }
}

/// Columnar keyword doc values buffer storing offsets into a single contiguous byte arena.
#[derive(Debug)]
pub struct KeywordDocValues {
    /// Segment-local document ordinals containing a keyword value.
    pub doc_ids: Vec<u32>,
    /// Prefix offsets (`len == doc_ids.len() + 1`) into [`Self::bytes`].
    pub offsets: Vec<u64>,
    /// Contiguous UTF-8 keyword byte arena.
    pub bytes: Vec<u8>,
}

impl Default for KeywordDocValues {
    fn default() -> Self {
        Self {
            doc_ids: Vec::new(),
            offsets: vec![0],
            bytes: Vec::new(),
        }
    }
}

impl KeywordDocValues {
    /// Returns the heap bytes allocated by the ordinals, offsets and byte arena.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.doc_ids.capacity() * size_of::<u32>()
            + self.offsets.capacity() * size_of::<u64>()
            + self.bytes.capacity()
    }

    /// Returns the keyword slice stored at value slot `idx`.
    #[must_use]
    pub fn value_at(&self, idx: usize) -> Option<&str> {
        let start = *self.offsets.get(idx)? as usize;
        let end = *self.offsets.get(idx + 1)? as usize;
        std::str::from_utf8(&self.bytes[start..end]).ok()
    }
}

/// Per-field columnar doc values buffer accumulated inside a [`DwptBuffer`].
#[derive(Debug)]
pub enum DocValuesColumn {
    /// Signed 64-bit integer / epoch-millis date doc values.
    Long(NumericDocValues<i64>),
    /// Unsigned 64-bit integer doc values.
    UnsignedLong(NumericDocValues<u64>),
    /// IEEE-754 `f64` doc values.
    Double(NumericDocValues<f64>),
    /// Boolean doc values (`0` = false, `1` = true).
    Boolean(NumericDocValues<u8>),
    /// Unanalyzed keyword string doc values.
    Keyword(KeywordDocValues),
}

impl DocValuesColumn {
    /// Returns the heap bytes allocated by this column.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        match self {
            Self::Long(c) => c.capacity_bytes(),
            Self::UnsignedLong(c) => c.capacity_bytes(),
            Self::Double(c) => c.capacity_bytes(),
            Self::Boolean(c) => c.capacity_bytes(),
            Self::Keyword(c) => c.capacity_bytes(),
        }
    }
}

/// Per-field 1D BKD point buffer accumulated inside a [`DwptBuffer`].
#[derive(Debug)]
pub enum BkdPointBuffer {
    /// Signed 64-bit integer / date `(doc_id, value)` points.
    Int64(Vec<(u32, i64)>),
    /// Unsigned 64-bit integer `(doc_id, value)` points.
    Uint64(Vec<(u32, u64)>),
    /// Double-precision floating-point `(doc_id, value)` points.
    Float64(Vec<(u32, f64)>),
}

impl BkdPointBuffer {
    /// Returns the heap bytes allocated by the point vector.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        match self {
            Self::Int64(v) => v.capacity() * size_of::<(u32, i64)>(),
            Self::Uint64(v) => v.capacity() * size_of::<(u32, u64)>(),
            Self::Float64(v) => v.capacity() * size_of::<(u32, f64)>(),
        }
    }
}

/// Contiguous stored `_source` arena prefixing each document with `0x01` ([`SOURCE_CODEC_RAW_UTF8`]).
#[derive(Debug)]
pub struct StoredSourceArena {
    data: Vec<u8>,
    offsets: Vec<u64>,
}

impl Default for StoredSourceArena {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            offsets: vec![0],
        }
    }
}

impl StoredSourceArena {
    /// Creates an empty stored `_source` arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a raw UTF-8 JSON document prefixed with `0x01` ([`SOURCE_CODEC_RAW_UTF8`]).
    ///
    /// Returns the exact incremental byte count added to the arena and offset table.
    pub fn push_raw_utf8(&mut self, raw_source: &[u8]) -> usize {
        self.data.push(SOURCE_CODEC_RAW_UTF8);
        self.data.extend_from_slice(raw_source);
        self.offsets.push(self.data.len() as u64);
        1 + raw_source.len() + size_of::<u64>()
    }

    /// Returns the heap bytes allocated by the payload buffer and the offset table.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.data.capacity() + self.offsets.capacity() * size_of::<u64>()
    }

    /// Returns the number of documents stored in this arena.
    #[inline]
    #[must_use]
    pub fn doc_count(&self) -> u32 {
        self.offsets.len().saturating_sub(1) as u32
    }

    /// Returns `(codec_tag, payload)` for `doc_id`, if present.
    #[must_use]
    pub fn record(&self, doc_id: u32) -> Option<(u8, &[u8])> {
        let idx = doc_id as usize;
        let start = *self.offsets.get(idx)? as usize;
        let end = *self.offsets.get(idx + 1)? as usize;
        let slice = self.data.get(start..end)?;
        let (&codec, payload) = slice.split_first()?;
        Some((codec, payload))
    }

    /// Returns the raw `_source` bytes (without the leading codec tag byte) for `doc_id`.
    #[must_use]
    pub fn raw_source(&self, doc_id: u32) -> Option<&[u8]> {
        self.record(doc_id).map(|(_, payload)| payload)
    }

    /// Borrows the raw contiguous `0x01`-tagged payload byte buffer.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Borrows the prefix offset table (`len == doc_count + 1`).
    #[inline]
    #[must_use]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }
}

/// Frequency range of the terms kept in the per-document terms of a `fielddata` text field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FielddataFilter {
    /// Minimum document frequency (a fraction of the documents when `<= 1`).
    pub min: f64,
    /// Maximum document frequency (a fraction of the documents when `<= 1`).
    pub max: f64,
    /// Segments with fewer documents are not filtered.
    pub min_segment_size: i32,
}

impl FielddataFilter {
    /// Returns whether a term occurring in `doc_freq` of the `doc_count` documents that have the
    /// field is kept.
    #[must_use]
    pub fn accepts(&self, doc_freq: u32, doc_count: u32) -> bool {
        if i64::from(doc_count) < i64::from(self.min_segment_size) {
            return true;
        }
        let count = f64::from(doc_count);
        let bound = |v: f64| {
            if v > 1.0 {
                v as i64
            } else {
                (count * v) as i64
            }
        };
        let (min, max) = (bound(self.min), bound(self.max));
        if min <= 1 && max >= i64::from(doc_count) {
            return true;
        }
        (min..=max).contains(&i64::from(doc_freq))
    }
}

/// Hidden sub-field IDs generated for `search_as_you_type` fields from analysis version 2 on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaytSubfieldConfig {
    /// Configured `max_shingle_size` (clamped to `2..=4`).
    pub max_shingle_size: usize,
    /// `(shingle_size, field_id)` pairs for `_2gram`..`_<max>gram`.
    pub shingle_fields: Vec<(usize, FieldId)>,
    /// Hidden `<field>._index_prefix` field ID.
    pub prefix_field: FieldId,
}

/// Per-field indexing options of an analyzed text field (`norms`, `index_options`, ...).
#[derive(Debug, Clone, PartialEq)]
pub struct TextFieldOptions {
    /// Whether length norms are written.
    pub norms: bool,
    /// Whether term frequencies are kept (`index_options` above `docs`).
    pub freqs: bool,
    /// Whether positions are kept (`index_options` `positions` or `offsets`).
    pub positions: bool,
    /// Whether UTF-16 offsets are kept (`index_options` `offsets`).
    pub offsets: bool,
    /// `position_increment_gap` between the values of an array; `None` uses the analyzer default.
    pub position_increment_gap: Option<u32>,
    /// Segment text of the resolved similarity.
    pub similarity: Option<String>,
    /// Whether tokens with a zero position increment stay out of the field length.
    pub discount_overlaps: bool,
    /// Per-document terms are kept as doc values (`fielddata`).
    pub fielddata: Option<FielddataFilter>,
    /// Hidden `<field>._index_phrase` field allocated when `index_phrases: true`.
    pub phrase_field: Option<FieldId>,
    /// Hidden `<field>._index_prefix` field and `(min_chars, max_chars)` when `index_prefixes`
    /// is enabled.
    pub prefix_field: Option<(FieldId, u32, u32)>,
    /// Hidden `_2gram`/`_3gram`/`_index_prefix` fields for `search_as_you_type` (analysis v2+).
    pub sayt_subfields: Option<SaytSubfieldConfig>,
}

impl Default for TextFieldOptions {
    fn default() -> Self {
        Self {
            norms: true,
            freqs: true,
            positions: true,
            offsets: false,
            position_increment_gap: None,
            similarity: None,
            discount_overlaps: true,
            fielddata: None,
            phrase_field: None,
            prefix_field: None,
            sayt_subfields: None,
        }
    }
}

/// Per-field in-memory indexing state accumulated inside a [`DwptBuffer`].
#[derive(Debug)]
pub struct FieldBuffer {
    field_id: FieldId,
    name: String,
    kind: DwptFieldKind,
    indexed: bool,
    skip_term_dict: bool,
    multi_valued: bool,
    last_seen_doc_id: Option<u32>,
    last_doc_effective_len: u32,
    last_doc_pos: u32,
    last_doc_has_pos: bool,
    last_doc_utf16_offset_end: u32,
    analyzer_name: Option<String>,
    store_positions: bool,
    store_offsets: bool,
    text_opts: TextFieldOptions,
    term_dict: TermDictArena,
    norms: Vec<u8>,
    bm25_doc_count: u64,
    bm25_sum_total_term_freq: u64,
    bm25_sum_doc_freq: u64,
    doc_values: Option<DocValuesColumn>,
    bkd_points: Option<BkdPointBuffer>,
    sparse_postings: Option<CoarseMap<String, Vec<SparsePostingInput>>>,
    sparse_bytes: usize,
    min_max: FieldMinMaxStats,
}

impl FieldBuffer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        field_id: FieldId,
        name: String,
        kind: DwptFieldKind,
        analyzer_name: Option<String>,
        store_positions_offsets: bool,
        enable_doc_values: bool,
        enable_indexed: bool,
        skip_term_dict: bool,
        text_opts: TextFieldOptions,
    ) -> Self {
        let doc_values = if enable_doc_values {
            match kind {
                DwptFieldKind::Text | DwptFieldKind::RankFeatures | DwptFieldKind::SparseVector => {
                    None
                }
                DwptFieldKind::Keyword => {
                    Some(DocValuesColumn::Keyword(KeywordDocValues::default()))
                }
                DwptFieldKind::Long | DwptFieldKind::Date => {
                    Some(DocValuesColumn::Long(NumericDocValues::default()))
                }
                DwptFieldKind::UnsignedLong => {
                    Some(DocValuesColumn::UnsignedLong(NumericDocValues::default()))
                }
                DwptFieldKind::Double => Some(DocValuesColumn::Double(NumericDocValues::default())),
                DwptFieldKind::Boolean => {
                    Some(DocValuesColumn::Boolean(NumericDocValues::default()))
                }
            }
        } else {
            None
        };
        let bkd_points = if enable_indexed && !enable_doc_values {
            match kind {
                DwptFieldKind::Long | DwptFieldKind::Date => {
                    Some(BkdPointBuffer::Int64(Vec::new()))
                }
                DwptFieldKind::UnsignedLong => Some(BkdPointBuffer::Uint64(Vec::new())),
                DwptFieldKind::Double => Some(BkdPointBuffer::Float64(Vec::new())),
                DwptFieldKind::Text
                | DwptFieldKind::Keyword
                | DwptFieldKind::Boolean
                | DwptFieldKind::RankFeatures
                | DwptFieldKind::SparseVector => None,
            }
        } else {
            None
        };
        let sparse_postings = matches!(
            kind,
            DwptFieldKind::RankFeatures | DwptFieldKind::SparseVector
        )
        .then(CoarseMap::new);
        Self {
            field_id,
            name,
            kind,
            indexed: enable_indexed,
            // Only skip inverted terms when doc values exist to back the ND BKD index.
            skip_term_dict: skip_term_dict && enable_doc_values && kind == DwptFieldKind::Keyword,
            multi_valued: false,
            last_seen_doc_id: None,
            last_doc_effective_len: 0,
            last_doc_pos: 0,
            last_doc_has_pos: false,
            last_doc_utf16_offset_end: 0,
            analyzer_name,
            store_positions: store_positions_offsets
                && kind == DwptFieldKind::Text
                && text_opts.positions,
            store_offsets: store_positions_offsets
                && kind == DwptFieldKind::Text
                && text_opts.positions
                && text_opts.offsets,
            term_dict: TermDictArena::with_mode(
                if store_positions_offsets
                    && kind == DwptFieldKind::Text
                    && text_opts.positions
                    && text_opts.offsets
                {
                    ArenaMode::PositionsOffsets
                } else if store_positions_offsets
                    && kind == DwptFieldKind::Text
                    && text_opts.positions
                {
                    ArenaMode::Positions
                } else if kind == DwptFieldKind::Text && !text_opts.freqs {
                    ArenaMode::DocsOnly
                } else {
                    ArenaMode::FreqsOnly
                },
            ),
            text_opts,
            norms: Vec::new(),
            bm25_doc_count: 0,
            bm25_sum_total_term_freq: 0,
            bm25_sum_doc_freq: 0,
            doc_values,
            bkd_points,
            sparse_postings,
            sparse_bytes: 0,
            min_max: FieldMinMaxStats {
                field_id: field_id.as_u32(),
                min_i64: None,
                max_i64: None,
                min_u64: None,
                max_u64: None,
                min_f64: None,
                max_f64: None,
                min_bytes: None,
                max_bytes: None,
                doc_count: 0,
            },
        }
    }

    /// Returns the heap bytes this field currently has allocated (capacities, not lengths).
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.term_dict.capacity_bytes()
            + self.norms.capacity()
            + self
                .doc_values
                .as_ref()
                .map_or(0, DocValuesColumn::capacity_bytes)
            + self
                .bkd_points
                .as_ref()
                .map_or(0, BkdPointBuffer::capacity_bytes)
            + self.sparse_bytes
    }

    /// Returns the sparse postings map when this field is `rank_features` or `sparse_vector`.
    #[must_use]
    pub fn sparse_postings(&self) -> Option<&CoarseMap<String, Vec<SparsePostingInput>>> {
        self.sparse_postings.as_ref()
    }

    /// Returns `(doc_id, tf)` postings accumulated for `term` on this field buffer.
    #[must_use]
    pub fn postings_for_term(&self, term: &str) -> Vec<(u32, u32)> {
        self.term_dict.postings_for_term(term)
    }

    /// Flushes all accumulated sparse postings for this field into `writer` in deterministic
    /// lexicographical token order using `quant` quantization.
    pub fn flush_sparse_postings(
        &self,
        writer: &mut PostingsSectionWriter,
        quant: SparseWeightQuant,
    ) -> QuorixResult<Vec<(String, TermPostingMeta)>> {
        let Some(ref map) = self.sparse_postings else {
            return Ok(Vec::new());
        };
        let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
        keys.sort_unstable();
        let mut out = Vec::with_capacity(keys.len());
        for token in keys {
            if let Some(postings) = map.get(token)
                && !postings.is_empty()
            {
                let meta = writer.write_sparse_term(postings, quant)?;
                out.push((token.to_owned(), meta));
            }
        }
        Ok(out)
    }

    /// Returns the numeric [`FieldId`] for this field.
    #[inline]
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the field name.
    #[inline]
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the field type tag.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> DwptFieldKind {
        self.kind
    }

    /// Returns `true` if any document in this DWPT carried multiple values for this field.
    #[inline]
    #[must_use]
    pub const fn is_multi_valued(&self) -> bool {
        self.multi_valued
    }

    /// Borrows the term dictionary, postings, and optional positions/offsets arena.
    #[inline]
    #[must_use]
    pub const fn term_dict(&self) -> &TermDictArena {
        &self.term_dict
    }

    /// Number of documents that have at least one term in this field (`Text` fields).
    #[inline]
    #[must_use]
    pub fn docs_with_field(&self) -> u32 {
        u32::try_from(self.bm25_doc_count).unwrap_or(u32::MAX)
    }

    /// Indexing options of this field (`Text` fields).
    #[inline]
    #[must_use]
    pub const fn text_options(&self) -> &TextFieldOptions {
        &self.text_opts
    }

    /// Borrows the 1-byte Lucene `SmallFloat` norms array (`Text` fields only).
    #[inline]
    #[must_use]
    pub fn norms(&self) -> &[u8] {
        &self.norms
    }

    /// Borrows the columnar doc values buffer, if enabled for this field type.
    #[inline]
    #[must_use]
    pub const fn doc_values(&self) -> Option<&DocValuesColumn> {
        self.doc_values.as_ref()
    }

    /// Returns whether this field is indexed (`index: true`).
    #[inline]
    #[must_use]
    pub const fn is_indexed(&self) -> bool {
        self.indexed
    }

    /// Borrows the 1D BKD point buffer, if enabled for this field type.
    #[inline]
    #[must_use]
    pub const fn bkd_points(&self) -> Option<&BkdPointBuffer> {
        self.bkd_points.as_ref()
    }

    /// Whether this field buffers term positions.
    #[inline]
    #[must_use]
    pub const fn stores_positions(&self) -> bool {
        self.store_positions
    }

    /// Whether this field buffers UTF-16 highlight offsets alongside positions.
    #[inline]
    #[must_use]
    pub const fn stores_offsets(&self) -> bool {
        self.store_offsets
    }

    /// Computes this field's Protobuf [`FieldInfoEntry`].
    #[must_use]
    pub fn to_field_info(&self) -> FieldInfoEntry {
        let is_text = self.kind == DwptFieldKind::Text;
        let is_indexed = self.indexed
            && matches!(
                self.kind,
                DwptFieldKind::Text
                    | DwptFieldKind::Keyword
                    | DwptFieldKind::Boolean
                    | DwptFieldKind::Long
                    | DwptFieldKind::Date
                    | DwptFieldKind::UnsignedLong
                    | DwptFieldKind::Double
            );
        FieldInfoEntry {
            field_id: self.field_id.as_u32(),
            name: self.name.clone(),
            field_type: self.kind.as_opensearch_type().to_owned(),
            multi_valued: self.multi_valued || self.text_opts.fielddata.is_some(),
            indexed: is_indexed,
            doc_values: self.doc_values.is_some() || self.text_opts.fielddata.is_some(),
            stored: false,
            norms: is_text && self.text_opts.norms,
            has_positions: is_text && self.store_positions,
            has_offsets: is_text && self.store_offsets,
            analyzer: self.analyzer_name.clone(),
            similarity: if is_text {
                Some(
                    self.text_opts
                        .similarity
                        .clone()
                        .unwrap_or_else(|| "BM25".to_owned()),
                )
            } else {
                self.text_opts.similarity.clone()
            },
        }
    }

    /// Computes this field's segment-level BM25 statistics (`Text` fields only).
    #[must_use]
    pub fn to_bm25_stats(&self) -> Option<FieldBm25Stats> {
        (self.kind == DwptFieldKind::Text).then_some(FieldBm25Stats {
            field_id: self.field_id.as_u32(),
            doc_count: self.bm25_doc_count,
            // Without frequencies every posting counts once, as in Lucene.
            sum_total_term_freq: if self.text_opts.freqs {
                self.bm25_sum_total_term_freq
            } else {
                self.bm25_sum_doc_freq
            },
            sum_doc_freq: self.bm25_sum_doc_freq,
        })
    }

    /// Returns a cloned copy of this field's min/max pruning statistics.
    #[must_use]
    pub fn min_max_stats(&self) -> FieldMinMaxStats {
        self.min_max.clone()
    }
}

/// Single-owner per-thread indexing buffer (`DocumentsWriterPerThread`).
///
/// Requires zero locks during tokenization, term interning, norm calculation, doc-value appends,
/// BKD buffering, and stored `_source` buffering.
pub struct DwptBuffer {
    segment_ulid: SegmentUlid,
    schema_version: u32,
    doc_count: u32,
    store_positions_offsets: bool,
    scratch: AnalysisScratch,
    default_analyzer_name: String,
    default_analyzer: Arc<Analyzer>,
    field_analyzers: CoarseMap<FieldId, (String, Arc<Analyzer>)>,
    disabled_doc_values: CoarseMap<FieldId, ()>,
    disabled_indexed: CoarseMap<FieldId, ()>,
    skip_term_dict_fields: CoarseMap<FieldId, ()>,
    text_options: CoarseMap<FieldId, TextFieldOptions>,
    fields: Vec<FieldBuffer>,
    fast_field_slots: Vec<u32>,
    overflow_field_slots: CoarseMap<FieldId, u32>,
    stored_sources: StoredSourceArena,
    primary_ids: Vec<(String, IdEntry)>,
    /// Lowest sequence number of the buffered documents (`i64::MAX` while empty).
    min_seq_no: i64,
    nested_parent_flags: Option<Vec<bool>>,
    /// Nesting depth (root is 0) of the documents deeper than the first nested level.
    deep_nested_docs: Vec<(u32, u8)>,
    /// Bytes of the document ids held in `primary_ids` and of the fixed per-field state.
    fixed_bytes: usize,
    /// Running sum of the incremental per-document byte estimates.
    logical_bytes: usize,
    /// Heap bytes actually allocated by the buffered data at the end of the last indexed document.
    accounted_bytes: usize,
    /// `FieldBuffer::capacity_bytes` of each field as of the last time the field was written,
    /// parallel to `fields`.
    field_capacity: Vec<usize>,
    /// Sum of `field_capacity`.
    field_capacity_total: usize,
}

impl std::fmt::Debug for DwptBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DwptBuffer")
            .field("segment_ulid", &self.segment_ulid)
            .field("doc_count", &self.doc_count)
            .field("field_count", &self.fields.len())
            .field("estimated_bytes", &self.estimated_bytes())
            .finish_non_exhaustive()
    }
}

impl DwptBuffer {
    /// Creates a new empty [`DwptBuffer`] using the built-in `"standard"` analyzer.
    #[must_use]
    pub fn new(segment_ulid: SegmentUlid) -> Self {
        Self::with_analyzer(
            segment_ulid,
            "standard",
            AnalyzerRegistry::default_standard_analyzer(),
        )
    }

    /// Creates a new empty [`DwptBuffer`] with a custom default [`Analyzer`].
    #[must_use]
    pub fn with_analyzer(
        segment_ulid: SegmentUlid,
        analyzer_name: impl Into<String>,
        analyzer: Arc<Analyzer>,
    ) -> Self {
        Self {
            segment_ulid,
            schema_version: 1,
            doc_count: 0,
            store_positions_offsets: true,
            scratch: AnalysisScratch::with_capacity(0, 0, 0, 0),
            default_analyzer_name: analyzer_name.into(),
            default_analyzer: analyzer,
            field_analyzers: CoarseMap::new(),
            disabled_doc_values: CoarseMap::new(),
            disabled_indexed: CoarseMap::new(),
            skip_term_dict_fields: CoarseMap::new(),
            text_options: CoarseMap::new(),
            fields: Vec::new(),
            fast_field_slots: Vec::new(),
            overflow_field_slots: CoarseMap::new(),
            stored_sources: StoredSourceArena::new(),
            primary_ids: Vec::new(),
            min_seq_no: i64::MAX,
            nested_parent_flags: None,
            deep_nested_docs: Vec::new(),
            fixed_bytes: 0,
            logical_bytes: 0,
            accounted_bytes: 0,
            field_capacity: Vec::new(),
            field_capacity_total: 0,
        }
    }

    /// Configures the schema version stamped into `FIELD_INFOS` on flush.
    #[must_use]
    pub const fn with_schema_version(mut self, schema_version: u32) -> Self {
        self.schema_version = schema_version;
        self
    }

    /// Controls whether analyzed `Text` fields buffer term positions and UTF-16 offsets.
    #[must_use]
    pub const fn with_positions_offsets(mut self, enabled: bool) -> Self {
        self.store_positions_offsets = enabled;
        self
    }

    /// Registers a field-specific [`Analyzer`] override for `field_id`.
    pub fn set_field_analyzer(
        &mut self,
        field_id: FieldId,
        analyzer_name: impl Into<String>,
        analyzer: Arc<Analyzer>,
    ) {
        self.field_analyzers
            .insert(field_id, (analyzer_name.into(), analyzer));
    }

    /// Configures whether columnar doc values are built for newly created buffers of `field_id`.
    pub fn set_field_doc_values(&mut self, field_id: FieldId, enabled: bool) {
        if enabled {
            self.disabled_doc_values.remove(&field_id);
        } else {
            self.disabled_doc_values.insert(field_id, ());
        }
    }

    /// Configures whether `field_id` is indexed (controls BKD buffering/building) for newly
    /// created buffers.
    pub fn set_field_indexed(&mut self, field_id: FieldId, enabled: bool) {
        if enabled {
            self.disabled_indexed.remove(&field_id);
        } else {
            self.disabled_indexed.insert(field_id, ());
        }
    }

    /// Configures whether keyword-backed `field_id` skips `TermDictArena` when doc values are
    /// enabled (e.g. `ip` fields queried through their ND BKD tree).
    pub fn set_field_skip_term_dict(&mut self, field_id: FieldId, skip: bool) {
        if skip {
            self.skip_term_dict_fields.insert(field_id, ());
        } else {
            self.skip_term_dict_fields.remove(&field_id);
        }
    }

    /// Configures the indexing options of the text field `field_id` for buffers created later.
    pub fn set_field_text_options(&mut self, field_id: FieldId, options: TextFieldOptions) {
        if options == TextFieldOptions::default() {
            self.text_options.remove(&field_id);
        } else {
            self.text_options.insert(field_id, options);
        }
    }

    /// Returns the immutable segment ULID reserved for this buffer when flushed.
    #[inline]
    #[must_use]
    pub const fn segment_ulid(&self) -> SegmentUlid {
        self.segment_ulid
    }

    /// Returns the schema version stamped into `FIELD_INFOS`.
    #[inline]
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns the number of documents buffered in this DWPT (`<= i32::MAX`).
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns `true` when zero documents have been indexed into this DWPT.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.doc_count == 0
    }

    /// Returns the byte usage of this buffer: the heap capacity of every arena, column and map
    /// (not just the bytes in use, so vector growth slack counts), plus per-field state; never
    /// below the incrementally tracked logical size.
    #[inline]
    #[must_use]
    pub const fn estimated_bytes(&self) -> usize {
        if self.accounted_bytes > self.logical_bytes {
            self.accounted_bytes
        } else {
            self.logical_bytes
        }
    }

    /// Returns `true` when appending `extra_raw_bytes` to `stored_sources.data` would reallocate
    /// it and push this buffer's capacity to or past `threshold`.
    #[inline]
    #[must_use]
    pub fn would_overflow_source_growth(&self, extra_raw_bytes: usize, threshold: usize) -> bool {
        if self.doc_count == 0 {
            return false;
        }
        let cap = self.stored_sources.data.capacity();
        if self
            .stored_sources
            .data
            .len()
            .saturating_add(extra_raw_bytes)
            <= cap
        {
            return false;
        }
        let growth = cap.max(extra_raw_bytes);
        self.estimated_bytes().saturating_add(growth) >= threshold
    }

    /// Re-reads the allocated capacity of the field in `slot` after a value was appended to it.
    /// Only fields a document wrote can have grown, so the per-document cost does not depend on
    /// how many fields the buffer has seen.
    #[inline]
    fn sync_field_capacity(&mut self, slot: usize) {
        let now = self.fields[slot].capacity_bytes();
        let prev = std::mem::replace(&mut self.field_capacity[slot], now);
        self.field_capacity_total = self
            .field_capacity_total
            .saturating_sub(prev)
            .saturating_add(now);
    }

    /// Recomputes the allocated-capacity total after a document was appended.
    fn refresh_accounted_bytes(&mut self) {
        self.accounted_bytes = self
            .stored_sources
            .capacity_bytes()
            .saturating_add(self.primary_ids.capacity() * size_of::<(String, IdEntry)>())
            .saturating_add(self.nested_parent_flags.as_ref().map_or(0, Vec::capacity))
            .saturating_add(self.deep_nested_docs.capacity() * size_of::<(u32, u8)>())
            .saturating_add(self.fixed_bytes)
            .saturating_add(self.field_capacity_total);
    }

    /// Borrows a buffered [`FieldBuffer`] by numeric [`FieldId`], if seen in this DWPT.
    #[must_use]
    pub fn field(&self, field_id: FieldId) -> Option<&FieldBuffer> {
        let slot = self.lookup_field_slot(field_id)?;
        self.fields.get(slot)
    }

    /// Borrows all buffered [`FieldBuffer`]s in insertion order.
    #[inline]
    #[must_use]
    pub fn fields(&self) -> &[FieldBuffer] {
        &self.fields
    }

    /// Borrows the contiguous `0x01`-tagged stored `_source` arena.
    #[inline]
    #[must_use]
    pub const fn stored_sources(&self) -> &StoredSourceArena {
        &self.stored_sources
    }

    /// Returns the highest sequence number that is below every buffered document, `i64::MAX`
    /// while the buffer is empty. Every operation at or below it is not in this buffer.
    #[inline]
    #[must_use]
    pub const fn seq_no_floor(&self) -> i64 {
        if self.min_seq_no == i64::MAX {
            i64::MAX
        } else {
            self.min_seq_no.saturating_sub(1)
        }
    }

    /// Borrows all buffered `(_id, IdEntry)` pairs queued for Section 10 `ID_PRIMARY_INDEX`.
    #[inline]
    #[must_use]
    pub fn primary_ids(&self) -> &[(String, IdEntry)] {
        &self.primary_ids
    }

    /// Validates `doc` against buffer limits and existing field types without mutating `self`.
    pub fn validate_document(&self, doc: &DwptDocument<'_>) -> QuorixResult<()> {
        if doc.op_type == DocOpType::Delete {
            return Err(QuorixError::IllegalArgument {
                reason: "DocOpType::Delete cannot be indexed into DwptBuffer".to_owned(),
            });
        }
        if doc.id.with_str(str::is_empty) {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        if self.doc_count >= MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!("DWPT segment doc_count limit reached ({MAX_QSEG_DOC_COUNT})"),
            });
        }

        for &(field_id, name, value) in doc.fields {
            let incoming_kind = value.kind();
            if let Some(existing) = self.field(field_id)
                && existing.kind != incoming_kind
            {
                return Err(QuorixError::MapperParsing {
                    reason: format!(
                        "failed to parse field [{name}] (field_id {field_id}): expected [{}], got [{}]",
                        existing.kind.as_opensearch_type(),
                        incoming_kind.as_opensearch_type()
                    ),
                    index: None,
                    caused_by: None,
                });
            }
            if let DwptFieldValue::RankFeatures(entries) | DwptFieldValue::SparseVector(entries) =
                value
            {
                for (token, weight) in entries {
                    let (token, weight) = (token.as_ref(), *weight);
                    if token.is_empty() {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "sparse field [{name}] does not allow empty token keys"
                            ),
                        });
                    }
                    validate_sparse_weight(weight).map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "sparse field [{name}] feature [{token}] weight must be finite and strictly positive (> 0.0), got [{weight}]"
                        ),
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Analyzes and appends `doc` to this single-owner buffer, returning its segment-local `doc_id`.
    ///
    /// Guarantees zero mutation if [`Self::validate_document`] fails.
    pub fn index_document(
        &mut self,
        doc: &DwptDocument<'_>,
        seq_no: SeqNo,
        version: u64,
    ) -> QuorixResult<u32> {
        self.validate_document(doc)?;
        let id_string = doc.id.to_id_string();
        self.index_document_validated_owned_id(doc, id_string, seq_no, version)
    }

    /// Appends a pre-validated `doc` using the caller's owned `id_string`, avoiding a second
    /// validation pass and `_id` string formatting/allocation.
    pub(crate) fn index_document_validated_owned_id(
        &mut self,
        doc: &DwptDocument<'_>,
        id_string: String,
        seq_no: SeqNo,
        version: u64,
    ) -> QuorixResult<u32> {
        let doc_id = self.doc_count;
        let id_entry = IdEntry::new(doc_id, version, seq_no, doc.primary_term)?;
        let mut bytes_delta = 0usize;

        for &(field_id, name, value) in doc.fields {
            let kind = value.kind();
            let (slot, created_bytes) = self.get_or_create_field_slot(field_id, name, kind)?;
            bytes_delta += created_bytes;
            self.fixed_bytes = self.fixed_bytes.saturating_add(created_bytes);

            match value {
                DwptFieldValue::Text(text) => {
                    bytes_delta +=
                        self.index_text_with_subfields(field_id, name, slot, doc_id, text)?;
                }
                DwptFieldValue::Keyword(kw) => {
                    bytes_delta += index_keyword_value(&mut self.fields[slot], doc_id, kw)?;
                }
                DwptFieldValue::Long(v) | DwptFieldValue::DateEpochMillis(v) => {
                    bytes_delta += index_i64_value(&mut self.fields[slot], doc_id, v);
                }
                DwptFieldValue::UnsignedLong(v) => {
                    bytes_delta += index_u64_value(&mut self.fields[slot], doc_id, v);
                }
                DwptFieldValue::Double(v) => {
                    bytes_delta += index_f64_value(&mut self.fields[slot], doc_id, v);
                }
                DwptFieldValue::Boolean(v) => {
                    bytes_delta += index_bool_value(&mut self.fields[slot], doc_id, v)?;
                }
                DwptFieldValue::RankFeatures(entries) | DwptFieldValue::SparseVector(entries) => {
                    bytes_delta += index_sparse_value(&mut self.fields[slot], doc_id, entries)?;
                }
            }
            self.sync_field_capacity(slot);
        }

        bytes_delta += self.stored_sources.push_raw_utf8(doc.raw_source);
        let id_len = id_string.len();
        self.fixed_bytes = self.fixed_bytes.saturating_add(id_string.capacity());
        self.min_seq_no = self.min_seq_no.min(seq_no.as_i64());
        self.primary_ids.push((id_string, id_entry));
        bytes_delta += size_of::<(String, IdEntry)>() + id_len;
        if let Some(flags) = &mut self.nested_parent_flags {
            flags.push(true);
            bytes_delta += size_of::<bool>();
        }

        self.doc_count = doc_id + 1;
        self.logical_bytes = self.logical_bytes.saturating_add(bytes_delta);
        self.refresh_accounted_bytes();
        Ok(doc_id)
    }

    /// Returns `true` if this buffer has Block-Join parent/child boundaries recorded.
    #[must_use]
    pub fn has_block_join(&self) -> bool {
        self.nested_parent_flags.is_some()
    }

    /// Builds the root-level (level 0) `parent_bitset` for `BLOCK_JOIN_META` when this buffer
    /// contains nested child documents.
    #[must_use]
    pub fn block_join_parent_bitset(&self) -> Option<quorix_common::FixedBitset> {
        let flags = self.nested_parent_flags.as_ref()?;
        let mut bs = quorix_common::FixedBitset::new_empty(self.doc_count);
        for (doc_id, &is_parent) in flags.iter().enumerate() {
            if is_parent && let Ok(id) = u32::try_from(doc_id) {
                bs.set(id);
            }
        }
        Some(bs)
    }

    /// The parent bitsets of the nesting levels below the root, for buffers that hold nested
    /// documents more than one level deep. Level `k` marks every document of depth `k` or less.
    #[must_use]
    pub fn block_join_nested_level_bitsets(&self) -> Vec<quorix_common::FixedBitset> {
        let max_depth = self
            .deep_nested_docs
            .iter()
            .map(|&(_, d)| d)
            .max()
            .unwrap_or(0);
        (1..max_depth)
            .map(|level| {
                let mut bs = quorix_common::FixedBitset::new_empty(self.doc_count);
                for doc_id in 0..self.doc_count {
                    bs.set(doc_id);
                }
                for &(doc_id, depth) in &self.deep_nested_docs {
                    if depth > level {
                        bs.clear(doc_id);
                    }
                }
                bs
            })
            .collect()
    }

    /// Indexes contiguous nested child documents immediately followed by their root parent `doc`
    /// inside the same segment buffer so `parent_bitset` Block-Join invariants hold atomically.
    pub fn index_document_with_nested_children(
        &mut self,
        doc: &DwptDocument<'_>,
        nested_children: &[NestedChild<'_>],
        seq_no: SeqNo,
        version: u64,
    ) -> QuorixResult<u32> {
        self.validate_document(doc)?;

        let total_new =
            u32::try_from(nested_children.len() + 1).map_err(|_| QuorixError::IllegalArgument {
                reason: "nested child document count exceeds u32::MAX".to_owned(),
            })?;
        if self.doc_count.saturating_add(total_new) > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DWPT document count exceeds maximum supported segment size ({MAX_QSEG_DOC_COUNT})"
                ),
            });
        }

        self.nested_parent_flags
            .get_or_insert_with(|| vec![true; self.doc_count as usize]);
        let mut bytes_delta = 0usize;

        for &(child_source, child_depth, child_fields) in nested_children {
            let child_doc_id = self.doc_count;
            if child_depth > 1 {
                self.deep_nested_docs.push((child_doc_id, child_depth));
            }
            for &(field_id, name, value) in child_fields {
                let kind = value.kind();
                let (slot, created_bytes) = self.get_or_create_field_slot(field_id, name, kind)?;
                bytes_delta += created_bytes;
                self.fixed_bytes = self.fixed_bytes.saturating_add(created_bytes);
                match value {
                    DwptFieldValue::Text(text) => {
                        bytes_delta += self.index_text_with_subfields(
                            field_id,
                            name,
                            slot,
                            child_doc_id,
                            text,
                        )?;
                    }
                    DwptFieldValue::Keyword(kw) => {
                        bytes_delta +=
                            index_keyword_value(&mut self.fields[slot], child_doc_id, kw)?;
                    }
                    DwptFieldValue::Long(v) | DwptFieldValue::DateEpochMillis(v) => {
                        bytes_delta += index_i64_value(&mut self.fields[slot], child_doc_id, v);
                    }
                    DwptFieldValue::UnsignedLong(v) => {
                        bytes_delta += index_u64_value(&mut self.fields[slot], child_doc_id, v);
                    }
                    DwptFieldValue::Double(v) => {
                        bytes_delta += index_f64_value(&mut self.fields[slot], child_doc_id, v);
                    }
                    DwptFieldValue::Boolean(v) => {
                        bytes_delta += index_bool_value(&mut self.fields[slot], child_doc_id, v)?;
                    }
                    DwptFieldValue::RankFeatures(entries)
                    | DwptFieldValue::SparseVector(entries) => {
                        bytes_delta +=
                            index_sparse_value(&mut self.fields[slot], child_doc_id, entries)?;
                    }
                }
                self.sync_field_capacity(slot);
            }
            bytes_delta += self.stored_sources.push_raw_utf8(child_source);
            if let Some(flags) = self.nested_parent_flags.as_mut() {
                flags.push(false);
            }
            bytes_delta += size_of::<bool>();
            self.doc_count = child_doc_id + 1;
        }

        let parent_doc_id = self.doc_count;
        let id_string = doc.id.to_id_string();
        let id_entry = IdEntry::new(parent_doc_id, version, seq_no, doc.primary_term)?;
        for &(field_id, name, value) in doc.fields {
            let kind = value.kind();
            let (slot, created_bytes) = self.get_or_create_field_slot(field_id, name, kind)?;
            bytes_delta += created_bytes;
            self.fixed_bytes = self.fixed_bytes.saturating_add(created_bytes);
            match value {
                DwptFieldValue::Text(text) => {
                    bytes_delta +=
                        self.index_text_with_subfields(field_id, name, slot, parent_doc_id, text)?;
                }
                DwptFieldValue::Keyword(kw) => {
                    bytes_delta += index_keyword_value(&mut self.fields[slot], parent_doc_id, kw)?;
                }
                DwptFieldValue::Long(v) | DwptFieldValue::DateEpochMillis(v) => {
                    bytes_delta += index_i64_value(&mut self.fields[slot], parent_doc_id, v);
                }
                DwptFieldValue::UnsignedLong(v) => {
                    bytes_delta += index_u64_value(&mut self.fields[slot], parent_doc_id, v);
                }
                DwptFieldValue::Double(v) => {
                    bytes_delta += index_f64_value(&mut self.fields[slot], parent_doc_id, v);
                }
                DwptFieldValue::Boolean(v) => {
                    bytes_delta += index_bool_value(&mut self.fields[slot], parent_doc_id, v)?;
                }
                DwptFieldValue::RankFeatures(entries) | DwptFieldValue::SparseVector(entries) => {
                    bytes_delta +=
                        index_sparse_value(&mut self.fields[slot], parent_doc_id, entries)?;
                }
            }
            self.sync_field_capacity(slot);
        }
        bytes_delta += self.stored_sources.push_raw_utf8(doc.raw_source);
        let id_len = id_string.len();
        self.fixed_bytes = self.fixed_bytes.saturating_add(id_string.capacity());
        self.min_seq_no = self.min_seq_no.min(seq_no.as_i64());
        self.primary_ids.push((id_string, id_entry));
        bytes_delta += size_of::<(String, IdEntry)>() + id_len;
        if let Some(flags) = self.nested_parent_flags.as_mut() {
            flags.push(true);
        }
        bytes_delta += size_of::<bool>();

        self.doc_count = parent_doc_id + 1;
        self.logical_bytes = self.logical_bytes.saturating_add(bytes_delta);
        self.refresh_accounted_bytes();
        Ok(parent_doc_id)
    }

    /// Builds a deterministic `FIELD_INFOS` Protobuf message sorted by `field_id`.
    #[must_use]
    pub fn build_field_infos(&self) -> FieldInfosProto {
        let mut fields: Vec<FieldInfoEntry> =
            self.fields.iter().map(FieldBuffer::to_field_info).collect();
        fields.sort_unstable_by_key(|entry| entry.field_id);
        FieldInfosProto {
            fields,
            schema_version: self.schema_version,
        }
    }

    /// Builds deterministic per-field BM25 corpus statistics sorted by `field_id`.
    #[must_use]
    pub fn build_bm25_stats(&self) -> Vec<FieldBm25Stats> {
        let mut stats: Vec<FieldBm25Stats> = self
            .fields
            .iter()
            .filter_map(FieldBuffer::to_bm25_stats)
            .collect();
        stats.sort_unstable_by_key(|entry| entry.field_id);
        stats
    }

    /// Builds deterministic per-field min/max statistics sorted by `field_id`.
    #[must_use]
    pub fn build_min_max_stats(&self) -> Vec<FieldMinMaxStats> {
        let mut stats: Vec<FieldMinMaxStats> =
            self.fields.iter().map(FieldBuffer::min_max_stats).collect();
        stats.sort_unstable_by_key(|entry| entry.field_id);
        stats
    }

    #[inline]
    fn lookup_field_slot(&self, field_id: FieldId) -> Option<usize> {
        let raw = field_id.as_u32() as usize;
        if raw < self.fast_field_slots.len() {
            let slot = self.fast_field_slots[raw];
            if slot != NONE_INDEX {
                return Some(slot as usize);
            }
            return None;
        }
        self.overflow_field_slots
            .get(&field_id)
            .map(|&slot| slot as usize)
    }

    fn get_or_create_field_slot(
        &mut self,
        field_id: FieldId,
        name: &str,
        kind: DwptFieldKind,
    ) -> QuorixResult<(usize, usize)> {
        if let Some(slot) = self.lookup_field_slot(field_id) {
            return Ok((slot, 0));
        }

        let slot = u32::try_from(self.fields.len()).map_err(|_| QuorixError::IllegalArgument {
            reason: "DWPT field count exceeded u32::MAX".to_owned(),
        })?;
        let analyzer_name = if kind == DwptFieldKind::Text {
            Some(
                self.field_analyzers
                    .get(&field_id)
                    .map_or_else(|| self.default_analyzer_name.clone(), |(n, _)| n.clone()),
            )
        } else {
            None
        };
        let owned_name = name.to_owned();
        let meta_bytes = size_of::<FieldBuffer>()
            + owned_name.len()
            + analyzer_name.as_ref().map_or(0, String::len);
        let enable_doc_values = !self.disabled_doc_values.contains_key(&field_id);
        let enable_indexed = !self.disabled_indexed.contains_key(&field_id);
        let skip_term_dict = self.skip_term_dict_fields.contains_key(&field_id);
        let text_opts = if matches!(kind, DwptFieldKind::Text | DwptFieldKind::Keyword) {
            self.text_options
                .get(&field_id)
                .cloned()
                .unwrap_or_default()
        } else {
            TextFieldOptions::default()
        };
        self.fields.push(FieldBuffer::new(
            field_id,
            owned_name,
            kind,
            analyzer_name,
            self.store_positions_offsets,
            enable_doc_values,
            enable_indexed,
            skip_term_dict,
            text_opts,
        ));
        self.field_capacity.push(0);

        let raw = field_id.as_u32() as usize;
        let slot_bytes = if raw < FAST_FIELD_SLOT_LIMIT {
            if raw >= self.fast_field_slots.len() {
                let old_len = self.fast_field_slots.len();
                self.fast_field_slots.resize(raw + 1, NONE_INDEX);
                (self.fast_field_slots.len() - old_len) * size_of::<u32>()
            } else {
                0
            }
        } else {
            self.overflow_field_slots.insert(field_id, slot);
            size_of::<FieldId>() + size_of::<u32>() + 1
        };
        if raw < FAST_FIELD_SLOT_LIMIT {
            self.fast_field_slots[raw] = slot;
        }

        Ok((slot as usize, meta_bytes + slot_bytes))
    }

    fn index_text_with_subfields(
        &mut self,
        field_id: FieldId,
        name: &str,
        slot: usize,
        doc_id: u32,
        text: &str,
    ) -> QuorixResult<usize> {
        let analyzer = self
            .field_analyzers
            .get(&field_id)
            .map_or(&self.default_analyzer, |(_, a)| a);
        let mut bytes_delta = index_text_value(
            &mut self.fields[slot],
            analyzer.as_ref(),
            &mut self.scratch,
            doc_id,
            text,
        )?;
        let phrase_field = self.fields[slot].text_opts.phrase_field;
        let prefix_field = self.fields[slot].text_opts.prefix_field;
        let sayt_subfields = self.fields[slot].text_opts.sayt_subfields.clone();
        if phrase_field.is_none() && prefix_field.is_none() && sayt_subfields.is_none() {
            return Ok(bytes_delta);
        }

        let parent_opts = self.fields[slot].text_opts.clone();
        let phrase_opts = TextFieldOptions {
            offsets: false,
            fielddata: None,
            phrase_field: None,
            prefix_field: None,
            sayt_subfields: None,
            ..parent_opts.clone()
        };
        // TextFieldMapper.buildPrefixMapper omits norms and drops freqs when positions are off.
        let prefix_opts = TextFieldOptions {
            norms: false,
            freqs: parent_opts.freqs && parent_opts.positions,
            offsets: false,
            fielddata: None,
            phrase_field: None,
            prefix_field: None,
            sayt_subfields: None,
            ..parent_opts
        };

        let analyzer = self
            .field_analyzers
            .get(&field_id)
            .map_or(&self.default_analyzer, |(_, a)| a);
        let mut tokens: Vec<(String, u32, u32, u32)> = Vec::new();
        {
            let mut pipeline = analyzer.pipeline(text, &mut self.scratch);
            while let Some(tok) = pipeline.next_token() {
                tokens.push((
                    tok.text.to_owned(),
                    tok.pos_inc,
                    tok.start_utf16,
                    tok.end_utf16,
                ));
            }
        }

        if let Some(phrase_fid) = phrase_field {
            self.set_field_text_options(phrase_fid, phrase_opts);
            let phrase_name = format!("{name}._index_phrase");
            let (p_slot, created) =
                self.get_or_create_field_slot(phrase_fid, &phrase_name, DwptFieldKind::Text)?;
            bytes_delta += created;
            self.fixed_bytes = self.fixed_bytes.saturating_add(created);
            let shingles = build_fixed_shingles(&tokens);
            bytes_delta += index_emitted_tokens(&mut self.fields[p_slot], &shingles, doc_id)?;
            self.sync_field_capacity(p_slot);
        }

        if let Some((prefix_fid, min_chars, max_chars)) = prefix_field {
            self.set_field_text_options(prefix_fid, prefix_opts);
            let prefix_name = format!("{name}._index_prefix");
            let (p_slot, created) =
                self.get_or_create_field_slot(prefix_fid, &prefix_name, DwptFieldKind::Text)?;
            bytes_delta += created;
            self.fixed_bytes = self.fixed_bytes.saturating_add(created);
            let grams = build_edge_ngrams(&tokens, min_chars, max_chars);
            bytes_delta += index_emitted_tokens(&mut self.fields[p_slot], &grams, doc_id)?;
            self.sync_field_capacity(p_slot);
        }

        if let Some(sayt_cfg) = sayt_subfields {
            let parent_analyzer = self.fields[slot]
                .analyzer_name
                .clone()
                .unwrap_or_else(|| self.default_analyzer_name.clone());
            let word_refs: Vec<&str> = tokens.iter().map(|(t, _, _, _)| t.as_str()).collect();
            let sayt = crate::mapping::codecs::generate_search_as_you_type_tokens_from_words_opt(
                &word_refs,
                sayt_cfg.max_shingle_size,
                false,
            );
            let shingle_opts = TextFieldOptions {
                norms: true,
                freqs: true,
                positions: true,
                offsets: false,
                fielddata: None,
                phrase_field: None,
                prefix_field: None,
                sayt_subfields: None,
                ..TextFieldOptions::default()
            };
            let mut shingle_src = quorix_analysis::TokenBuffer::new();
            for (tok_text, pos_inc, start, end) in &tokens {
                shingle_src.push_token(
                    tok_text,
                    *start,
                    *end,
                    *pos_inc,
                    1,
                    quorix_analysis::TokenKind::Word,
                );
            }
            let mut shingle_dst = quorix_analysis::TokenBuffer::new();
            for (size, shingle_fid) in &sayt_cfg.shingle_fields {
                if let Ok(shingle_filter) =
                    quorix_analysis::ShingleFilter::new(quorix_analysis::ShingleConfig {
                        min_shingle_size: *size,
                        max_shingle_size: *size,
                        output_unigrams: false,
                        output_unigrams_if_no_shingles: false,
                        token_separator: " ".to_owned(),
                        filler_token: String::new(),
                    })
                {
                    shingle_dst.clear();
                    quorix_analysis::TokenFilter::apply_stream(
                        &shingle_filter,
                        &shingle_src,
                        &mut shingle_dst,
                    );
                    self.set_field_text_options(*shingle_fid, shingle_opts.clone());
                    let s_name = format!("{name}._{size}gram");
                    let (s_slot, created) =
                        self.get_or_create_field_slot(*shingle_fid, &s_name, DwptFieldKind::Text)?;
                    bytes_delta += created;
                    self.fixed_bytes = self.fixed_bytes.saturating_add(created);
                    self.fields[s_slot].analyzer_name = Some(format!(
                        "{}{size}:{parent_analyzer}",
                        quorix_analysis::SAYT_SHINGLE_PREFIX
                    ));
                    let emitted: Vec<(String, u32, u32, u32)> = shingle_dst
                        .iter_tokens()
                        .map(|t| (t.text.to_owned(), t.pos_inc, t.start_utf16, t.end_utf16))
                        .collect();
                    bytes_delta +=
                        index_emitted_tokens(&mut self.fields[s_slot], &emitted, doc_id)?;
                    self.sync_field_capacity(s_slot);
                }
            }
            let sayt_prefix_opts = TextFieldOptions {
                norms: false,
                freqs: true,
                positions: false,
                offsets: false,
                fielddata: None,
                phrase_field: None,
                prefix_field: None,
                sayt_subfields: None,
                ..TextFieldOptions::default()
            };
            self.set_field_text_options(sayt_cfg.prefix_field, sayt_prefix_opts);
            let p_name = format!("{name}._index_prefix");
            let (p_slot, created) =
                self.get_or_create_field_slot(sayt_cfg.prefix_field, &p_name, DwptFieldKind::Text)?;
            bytes_delta += created;
            self.fixed_bytes = self.fixed_bytes.saturating_add(created);
            self.fields[p_slot].analyzer_name = Some(parent_analyzer);
            let emitted: Vec<(String, u32, u32, u32)> = sayt
                .index_prefixes
                .into_iter()
                .map(|g| (g, 1, 0, 0))
                .collect();
            bytes_delta += index_emitted_tokens(&mut self.fields[p_slot], &emitted, doc_id)?;
            self.sync_field_capacity(p_slot);
        }

        Ok(bytes_delta)
    }
}

/// Builds 2-token shingles matching Lucene 10.6.0 `FixedShingleFilter(stream, 2)`.
///
/// Groups tokens by position so stacked tokens (`pos_inc == 0`) pair across adjacent positions
/// rather than with each other, and fills position gaps (`pos_inc > 1`) with `"_"`.
fn build_fixed_shingles(tokens: &[(String, u32, u32, u32)]) -> Vec<(String, u32, u32, u32)> {
    type PosSlot<'a> = (u32, Vec<(&'a str, u32, u32)>);
    let mut slots: Vec<PosSlot<'_>> = Vec::new();
    let mut abs_pos = 0u32;
    for (idx, (tok_text, pos_inc, start, end)) in tokens.iter().enumerate() {
        if idx > 0 {
            abs_pos = abs_pos.saturating_add(*pos_inc);
        }
        if let Some((last_pos, terms)) = slots.last_mut()
            && *last_pos == abs_pos
        {
            terms.push((tok_text.as_str(), *start, *end));
        } else {
            slots.push((abs_pos, vec![(tok_text.as_str(), *start, *end)]));
        }
    }

    let mut out = Vec::with_capacity(tokens.len());
    let mut last_emitted_pos: Option<u32> = None;
    let mut emit = |text: String, pos: u32, start: u32, end: u32| {
        let inc = match last_emitted_pos {
            None => 1,
            Some(prev) => pos.saturating_sub(prev),
        };
        last_emitted_pos = Some(pos);
        out.push((text, inc, start, end));
    };

    for pair in slots.windows(2) {
        let (p0, ref terms0) = pair[0];
        let (p1, ref terms1) = pair[1];
        let gap = p1.saturating_sub(p0);
        if gap == 1 {
            for &(t0, s0, _) in terms0 {
                for &(t1, _, e1) in terms1 {
                    emit(format!("{t0} {t1}"), p0, s0, e1);
                }
            }
        } else if gap > 1 {
            // Lucene FixedShingleFilter only starts shingles at real base tokens; it fills gaps
            // within a shingle with "_" but never starts a shingle on a filler token.
            for &(t0, s0, e0) in terms0 {
                emit(format!("{t0} _"), p0, s0, e0);
            }
        }
    }
    out
}

/// Builds edge n-grams matching Lucene 10.6.0 `EdgeNGramTokenFilter(stream, min, max, false)`.
fn build_edge_ngrams(
    tokens: &[(String, u32, u32, u32)],
    min_chars: u32,
    max_chars: u32,
) -> Vec<(String, u32, u32, u32)> {
    let min_c = min_chars.max(1) as usize;
    let max_c = max_chars.max(min_chars.max(1)) as usize;
    let mut out = Vec::new();
    let mut cur_pos_inc = 0u32;
    for (tok_text, pos_inc, start, end) in tokens {
        cur_pos_inc = cur_pos_inc.saturating_add(*pos_inc);
        let char_ends: Vec<usize> = tok_text
            .char_indices()
            .map(|(idx, ch)| idx + ch.len_utf8())
            .collect();
        let char_len = char_ends.len();
        if char_len < min_c {
            continue;
        }
        let hi = max_c.min(char_len);
        for n in min_c..=hi {
            let end_byte = char_ends[n - 1];
            out.push((tok_text[..end_byte].to_owned(), cur_pos_inc, *start, *end));
            cur_pos_inc = 0;
        }
    }
    out
}

fn index_emitted_tokens(
    field: &mut FieldBuffer,
    tokens: &[(String, u32, u32, u32)],
    doc_id: u32,
) -> QuorixResult<usize> {
    let mut bytes_delta = 0usize;
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let pos_gap = if !is_first_for_doc && field.last_doc_has_pos {
        field
            .text_opts
            .position_increment_gap
            .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP)
    } else {
        0
    };
    let offset_base = if !is_first_for_doc {
        field
            .last_doc_utf16_offset_end
            .saturating_add(DEFAULT_POSITION_OFFSET_GAP)
    } else {
        0
    };

    let mut value_has_token = false;
    let mut value_first_token = true;
    let had_doc_token = field.last_doc_has_pos;
    for (tok_text, pos_inc, start_u16, end_u16) in tokens {
        value_has_token = true;
        let pos = if !field.last_doc_has_pos {
            field.last_doc_has_pos = true;
            pos_inc.saturating_sub(1)
        } else {
            let gap = if value_first_token { pos_gap } else { 0 };
            field
                .last_doc_pos
                .saturating_add(gap)
                .saturating_add(*pos_inc)
        };
        field.last_doc_pos = pos;
        value_first_token = false;

        let (is_new_doc_for_term, added) = if field.store_offsets {
            let start_utf16 = offset_base.saturating_add(*start_u16);
            let end_utf16 = offset_base.saturating_add(*end_u16);
            if end_utf16 > field.last_doc_utf16_offset_end {
                field.last_doc_utf16_offset_end = end_utf16;
            }
            field
                .term_dict
                .add_occurrence(tok_text, doc_id, Some((pos, start_utf16, end_utf16)))?
        } else if field.store_positions {
            field
                .term_dict
                .add_occurrence_position(tok_text, doc_id, pos)?
        } else {
            field.term_dict.add_occurrence(tok_text, doc_id, None)?
        };
        bytes_delta += added;
        if (*pos_inc > 0 || !field.text_opts.discount_overlaps)
            && (field.text_opts.freqs || is_new_doc_for_term)
        {
            field.last_doc_effective_len = field.last_doc_effective_len.saturating_add(1);
        }
        field.bm25_sum_total_term_freq = field.bm25_sum_total_term_freq.saturating_add(1);
        if is_new_doc_for_term {
            field.bm25_sum_doc_freq = field.bm25_sum_doc_freq.saturating_add(1);
        }
    }

    if value_has_token && !had_doc_token {
        field.bm25_doc_count = field.bm25_doc_count.saturating_add(1);
    }

    if !field.text_opts.norms {
        return Ok(bytes_delta);
    }
    let required_len = doc_id as usize + 1;
    if field.norms.len() < required_len {
        let old_len = field.norms.len();
        field.norms.resize(required_len, 0u8);
        bytes_delta += required_len - old_len;
    }
    field.norms[doc_id as usize] = int_to_byte4(field.last_doc_effective_len);
    Ok(bytes_delta)
}

fn mark_doc_value_seen(field: &mut FieldBuffer, doc_id: u32) -> bool {
    let is_first_for_doc = field.last_seen_doc_id != Some(doc_id);
    if is_first_for_doc {
        field.last_seen_doc_id = Some(doc_id);
        field.last_doc_effective_len = 0;
        field.last_doc_pos = 0;
        field.last_doc_has_pos = false;
        field.last_doc_utf16_offset_end = 0;
    } else {
        field.multi_valued = true;
    }
    is_first_for_doc
}

fn index_text_value(
    field: &mut FieldBuffer,
    analyzer: &Analyzer,
    scratch: &mut AnalysisScratch,
    doc_id: u32,
    text: &str,
) -> QuorixResult<usize> {
    let mut bytes_delta = 0usize;
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let pos_gap = if !is_first_for_doc && field.last_doc_has_pos {
        field
            .text_opts
            .position_increment_gap
            .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP)
    } else {
        0
    };
    let offset_base = if !is_first_for_doc {
        field
            .last_doc_utf16_offset_end
            .saturating_add(DEFAULT_POSITION_OFFSET_GAP)
    } else {
        0
    };

    let mut value_has_token = false;
    let mut value_first_token = true;
    let had_doc_token = field.last_doc_has_pos;
    let store_offsets = field.store_offsets;
    let store_positions = field.store_positions;
    let visit = |tok: quorix_analysis::TokenRef<'_>| -> QuorixResult<()> {
        value_has_token = true;

        let pos = if !field.last_doc_has_pos {
            field.last_doc_has_pos = true;
            tok.pos_inc.saturating_sub(1)
        } else {
            let gap = if value_first_token { pos_gap } else { 0 };
            field
                .last_doc_pos
                .saturating_add(gap)
                .saturating_add(tok.pos_inc)
        };
        field.last_doc_pos = pos;
        value_first_token = false;

        let (is_new_doc_for_term, added) = if store_offsets {
            let start_utf16 = offset_base.saturating_add(tok.start_utf16);
            let end_utf16 = offset_base.saturating_add(tok.end_utf16);
            if end_utf16 > field.last_doc_utf16_offset_end {
                field.last_doc_utf16_offset_end = end_utf16;
            }
            field
                .term_dict
                .add_occurrence(tok.text, doc_id, Some((pos, start_utf16, end_utf16)))?
        } else if store_positions {
            field
                .term_dict
                .add_occurrence_position(tok.text, doc_id, pos)?
        } else {
            field.term_dict.add_occurrence(tok.text, doc_id, None)?
        };
        bytes_delta += added;
        // Lucene 10 discountOverlaps: only pos_inc > 0 counts toward length norms, unless the
        // field similarity turns it off. A field without frequencies counts each term once.
        if (tok.pos_inc > 0 || !field.text_opts.discount_overlaps)
            && (field.text_opts.freqs || is_new_doc_for_term)
        {
            field.last_doc_effective_len = field.last_doc_effective_len.saturating_add(1);
        }
        field.bm25_sum_total_term_freq = field.bm25_sum_total_term_freq.saturating_add(1);
        if is_new_doc_for_term {
            field.bm25_sum_doc_freq = field.bm25_sum_doc_freq.saturating_add(1);
        }
        Ok(())
    };
    if store_offsets {
        analyzer.try_for_each_token(text, scratch, visit)?;
    } else {
        analyzer.try_for_each_token_without_offsets(text, scratch, visit)?;
    }

    if value_has_token && !had_doc_token {
        field.bm25_doc_count = field.bm25_doc_count.saturating_add(1);
    }

    if !field.text_opts.norms {
        return Ok(bytes_delta);
    }
    let required_len = doc_id as usize + 1;
    if field.norms.len() < required_len {
        let old_len = field.norms.len();
        field.norms.resize(required_len, 0u8);
        bytes_delta += required_len - old_len;
    }
    field.norms[doc_id as usize] = int_to_byte4(field.last_doc_effective_len);
    Ok(bytes_delta)
}

fn index_keyword_value(field: &mut FieldBuffer, doc_id: u32, keyword: &str) -> QuorixResult<usize> {
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let mut bytes_delta = if field.skip_term_dict {
        0
    } else {
        field.term_dict.add_occurrence(keyword, doc_id, None)?.1
    };

    if let Some(DocValuesColumn::Keyword(dv)) = field.doc_values.as_mut() {
        dv.doc_ids.push(doc_id);
        dv.bytes.extend_from_slice(keyword.as_bytes());
        dv.offsets.push(dv.bytes.len() as u64);
        bytes_delta += size_of::<u32>() + size_of::<u64>() + keyword.len();
    }

    let raw = keyword.as_bytes();
    if field
        .min_max
        .min_bytes
        .as_deref()
        .is_none_or(|cur| raw < cur)
    {
        let prev_len = field.min_max.min_bytes.as_ref().map_or(0, Vec::len);
        field.min_max.min_bytes = Some(raw.to_vec());
        bytes_delta += raw.len().saturating_sub(prev_len);
    }
    if field
        .min_max
        .max_bytes
        .as_deref()
        .is_none_or(|cur| raw > cur)
    {
        let prev_len = field.min_max.max_bytes.as_ref().map_or(0, Vec::len);
        field.min_max.max_bytes = Some(raw.to_vec());
        bytes_delta += raw.len().saturating_sub(prev_len);
    }
    if is_first_for_doc {
        field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    }
    Ok(bytes_delta)
}

fn index_i64_value(field: &mut FieldBuffer, doc_id: u32, value: i64) -> usize {
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let mut bytes_delta = 0usize;

    if let Some(DocValuesColumn::Long(dv)) = field.doc_values.as_mut() {
        dv.doc_ids.push(doc_id);
        dv.values.push(value);
        bytes_delta += size_of::<u32>() + size_of::<i64>();
    }
    if let Some(BkdPointBuffer::Int64(points)) = field.bkd_points.as_mut() {
        points.push((doc_id, value));
        bytes_delta += size_of::<(u32, i64)>();
    }

    field.min_max.min_i64 = Some(field.min_max.min_i64.map_or(value, |cur| cur.min(value)));
    field.min_max.max_i64 = Some(field.min_max.max_i64.map_or(value, |cur| cur.max(value)));
    if is_first_for_doc {
        field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    }
    bytes_delta
}

fn index_u64_value(field: &mut FieldBuffer, doc_id: u32, value: u64) -> usize {
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let mut bytes_delta = 0usize;

    if let Some(DocValuesColumn::UnsignedLong(dv)) = field.doc_values.as_mut() {
        dv.doc_ids.push(doc_id);
        dv.values.push(value);
        bytes_delta += size_of::<u32>() + size_of::<u64>();
    }
    if let Some(BkdPointBuffer::Uint64(points)) = field.bkd_points.as_mut() {
        points.push((doc_id, value));
        bytes_delta += size_of::<(u32, u64)>();
    }

    field.min_max.min_u64 = Some(field.min_max.min_u64.map_or(value, |cur| cur.min(value)));
    field.min_max.max_u64 = Some(field.min_max.max_u64.map_or(value, |cur| cur.max(value)));
    if is_first_for_doc {
        field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    }
    bytes_delta
}

fn index_f64_value(field: &mut FieldBuffer, doc_id: u32, value: f64) -> usize {
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let mut bytes_delta = 0usize;

    if let Some(DocValuesColumn::Double(dv)) = field.doc_values.as_mut() {
        dv.doc_ids.push(doc_id);
        dv.values.push(value);
        bytes_delta += size_of::<u32>() + size_of::<f64>();
    }
    if let Some(BkdPointBuffer::Float64(points)) = field.bkd_points.as_mut() {
        points.push((doc_id, value));
        bytes_delta += size_of::<(u32, f64)>();
    }

    if !value.is_nan() {
        field.min_max.min_f64 = Some(field.min_max.min_f64.map_or(value, |cur| cur.min(value)));
        field.min_max.max_f64 = Some(field.min_max.max_f64.map_or(value, |cur| cur.max(value)));
    }
    if is_first_for_doc {
        field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    }
    bytes_delta
}

fn index_sparse_value(
    field: &mut FieldBuffer,
    doc_id: u32,
    entries: &[(Cow<'_, str>, f32)],
) -> QuorixResult<usize> {
    let map = field.sparse_postings.get_or_insert_with(CoarseMap::new);
    let mut bytes_delta = 0usize;
    for (token, weight) in entries {
        let (token, weight) = (token.as_ref(), *weight);
        validate_sparse_weight(weight)?;
        if let Some(list) = map.get_mut(token) {
            if let Some(last) = list.last_mut()
                && last.doc_id == doc_id
            {
                last.weight = (last.weight + weight).max(weight);
            } else {
                list.push(SparsePostingInput::new(doc_id, weight));
                bytes_delta += size_of::<SparsePostingInput>();
            }
        } else {
            map.insert(
                token.to_owned(),
                vec![SparsePostingInput::new(doc_id, weight)],
            );
            bytes_delta += size_of::<String>() + token.len() + size_of::<SparsePostingInput>();
        }
    }
    field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    field.sparse_bytes = field.sparse_bytes.saturating_add(bytes_delta);
    Ok(bytes_delta)
}

fn index_bool_value(field: &mut FieldBuffer, doc_id: u32, value: bool) -> QuorixResult<usize> {
    let is_first_for_doc = mark_doc_value_seen(field, doc_id);
    let term = if value { "true" } else { "false" };
    let (_is_new_doc, mut bytes_delta) = field.term_dict.add_occurrence(term, doc_id, None)?;

    if let Some(DocValuesColumn::Boolean(dv)) = field.doc_values.as_mut() {
        dv.doc_ids.push(doc_id);
        dv.values.push(u8::from(value));
        bytes_delta += size_of::<u32>() + size_of::<u8>();
    }
    if is_first_for_doc {
        field.min_max.doc_count = field.min_max.doc_count.saturating_add(1);
    }
    Ok(bytes_delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwpt::norms::byte4_to_int;
    use quorix_analysis::{TokenEmitter, TokenFilter, TokenRef, WhitespaceTokenizer};
    use quorix_common::BitsetView;

    struct SynonymFilter;

    impl TokenFilter for SynonymFilter {
        fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
            out.emit(token);
            if token.text == "fast" {
                out.emit_synonym(token, "quick", 1);
            }
        }
    }

    #[test]
    fn nested_levels_mark_every_document_of_that_depth_or_less() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([0xCD; 16]));
        let f = [(FieldId::new(0), "k", DwptFieldValue::Keyword("v"))];
        // Block: reply(2), comment(1), reply(2), reply(2), comment(1), comment(1), root.
        let children: Vec<NestedChild<'_>> = [2u8, 1, 2, 2, 1, 1]
            .iter()
            .map(|&depth| (&b"{}"[..], depth, &f[..]))
            .collect();
        let doc = DwptDocument {
            id: DocumentId::user_provided("a").expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &f,
            raw_source: b"{}",
        };
        dwpt.index_document_with_nested_children(&doc, &children, SeqNo::new(0).expect("seq"), 1)
            .expect("index");
        let roots = dwpt.block_join_parent_bitset().expect("roots");
        assert!(roots.contains(6) && !roots.contains(1));
        let levels = dwpt.block_join_nested_level_bitsets();
        assert_eq!(levels.len(), 1);
        let ones: Vec<u32> = (0..7).filter(|&d| levels[0].contains(d)).collect();
        assert_eq!(ones, vec![1, 4, 5, 6]);
    }

    #[test]
    fn dwpt_buffer_indexes_all_types_norms_positions_and_sources() {
        let syn_analyzer = Arc::new(
            Analyzer::builder(WhitespaceTokenizer::new())
                .token_filter(SynonymFilter)
                .build(),
        );
        let ulid = SegmentUlid::from_bytes([0xAB; 16]);
        let mut dwpt = DwptBuffer::new(ulid).with_schema_version(2);
        dwpt.set_field_analyzer(FieldId::new(0), "syn", syn_analyzer);
        assert!(dwpt.is_empty());
        assert_eq!(dwpt.estimated_bytes(), 0);

        let f0 = [
            (FieldId::new(0), "msg", DwptFieldValue::Text("fast rust")),
            (FieldId::new(0), "msg", DwptFieldValue::Text("search")),
            (FieldId::new(1), "svc", DwptFieldValue::Keyword("ingest")),
            (FieldId::new(2), "latency", DwptFieldValue::Long(42)),
            (FieldId::new(3), "bytes", DwptFieldValue::UnsignedLong(9001)),
            (FieldId::new(4), "ratio", DwptFieldValue::Double(0.75)),
            (FieldId::new(5), "ok", DwptFieldValue::Boolean(true)),
            (
                FieldId::new(6),
                "@timestamp",
                DwptFieldValue::DateEpochMillis(1_700_000_000_000),
            ),
        ];
        let raw = br#"{"msg":["fast rust","search"],"svc":"ingest"}"#;
        let doc = DwptDocument {
            id: DocumentId::user_provided("doc-1").expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &f0,
            raw_source: raw,
        };
        let d0 = dwpt
            .index_document(&doc, SeqNo::new(0).expect("seq"), 1)
            .expect("index doc");
        assert_eq!(d0, 0);
        assert_eq!(dwpt.doc_count(), 1);
        assert!(dwpt.estimated_bytes() > raw.len());

        let msg = dwpt.field(FieldId::new(0)).expect("msg field");
        assert!(msg.is_multi_valued());
        // Tokens: "fast" (pos_inc=1), "quick" (pos_inc=0 synonym), "rust" (pos_inc=1), "search" (pos_inc=1 + gap 100).
        // Effective length under discountOverlaps=true must be 3 (not 4).
        assert_eq!(byte4_to_int(msg.norms()[0]), 3);
        assert!(!msg.term_dict().has_offsets());
        assert!(msg.to_field_info().has_positions && !msg.to_field_info().has_offsets);
        assert_eq!(
            msg.term_dict().positions_for_term_doc("fast", 0),
            vec![(0, 0, 0)]
        );
        assert_eq!(
            msg.term_dict().positions_for_term_doc("quick", 0),
            vec![(0, 0, 0)]
        );
        assert_eq!(
            msg.term_dict().positions_for_term_doc("rust", 0),
            vec![(1, 0, 0)]
        );
        assert_eq!(
            msg.term_dict().positions_for_term_doc("search", 0),
            vec![(102, 0, 0)]
        );
        assert_eq!(
            msg.to_bm25_stats().expect("bm25"),
            FieldBm25Stats {
                field_id: 0,
                doc_count: 1,
                sum_total_term_freq: 4,
                sum_doc_freq: 4,
            }
        );

        let (codec, stored) = dwpt.stored_sources().record(0).expect("stored source");
        assert_eq!(codec, SOURCE_CODEC_RAW_UTF8);
        assert_eq!(stored, raw);

        // Incompatible field type fails atomically with MapperParsing without mutating state.
        let bad_fields = [(FieldId::new(2), "latency", DwptFieldValue::Keyword("bad"))];
        let bad_doc = DwptDocument {
            id: DocumentId::user_provided("doc-2").expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &bad_fields,
            raw_source: b"{}",
        };
        let bytes_before = dwpt.estimated_bytes();
        let err = dwpt
            .index_document(&bad_doc, SeqNo::new(1).expect("seq"), 1)
            .expect_err("type conflict");
        assert!(matches!(err, QuorixError::MapperParsing { .. }));
        assert_eq!(dwpt.doc_count(), 1);
        assert_eq!(dwpt.estimated_bytes(), bytes_before);

        let infos = dwpt.build_field_infos();
        assert_eq!(infos.schema_version, 2);
        assert_eq!(infos.fields.len(), 7);
        assert!(infos.field_by_id(0).expect("msg info").multi_valued);
        assert_eq!(dwpt.build_min_max_stats().len(), 7);
    }

    #[test]
    fn estimated_bytes_counts_allocated_capacity_and_never_shrinks() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([7; 16]));
        let raw = br#"{"n":1,"k":"some-keyword","t":"alpha beta"}"#;
        let mut last = 0usize;
        for i in 0..2_000u32 {
            let fields = [
                (FieldId::new(0), "n", DwptFieldValue::Long(i64::from(i))),
                (
                    FieldId::new(1),
                    "k",
                    DwptFieldValue::Keyword("some-keyword"),
                ),
                (FieldId::new(2), "t", DwptFieldValue::Text("alpha beta")),
            ];
            let doc = DwptDocument {
                id: DocumentId::user_provided(format!("doc-{i}")).expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: raw,
            };
            dwpt.index_document(&doc, SeqNo::new(i.into()).expect("seq"), 1)
                .expect("index");
            let now = dwpt.estimated_bytes();
            assert!(now >= last, "estimate shrank from {last} to {now}");
            last = now;
        }

        let allocated = dwpt.stored_sources().capacity_bytes()
            + dwpt
                .fields()
                .iter()
                .map(FieldBuffer::capacity_bytes)
                .sum::<usize>();
        assert!(dwpt.estimated_bytes() >= allocated);
        // Vector growth slack is part of the estimate: it covers the reserved storage, not only
        // the bytes written.
        assert!(dwpt.stored_sources().capacity_bytes() >= dwpt.stored_sources().data().len());
        assert!(dwpt.estimated_bytes() > dwpt.stored_sources().data().len());
    }

    #[test]
    fn capacity_tracking_matches_a_full_recount_with_sparse_fields() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([8; 16]));
        let raw = br#"{"x":1}"#;
        let names: Vec<String> = (0..64).map(|i| format!("f{i}")).collect();
        for i in 0..600u32 {
            // Each document writes two of the 64 fields, so most fields stay untouched for
            // long stretches.
            let a = (i as usize * 7) % 64;
            let b = (i as usize * 13 + 1) % 64;
            let fields = [
                (
                    FieldId::new(a as u32),
                    names[a].as_str(),
                    DwptFieldValue::Long(i64::from(i)),
                ),
                (
                    FieldId::new(b as u32),
                    names[b].as_str(),
                    DwptFieldValue::Long(i64::from(i)),
                ),
            ];
            if a == b {
                continue;
            }
            let doc = DwptDocument {
                id: DocumentId::user_provided(format!("doc-{i}")).expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: raw,
            };
            dwpt.index_document(&doc, SeqNo::new(i.into()).expect("seq"), 1)
                .expect("index");
        }
        let recount: usize = dwpt.fields().iter().map(FieldBuffer::capacity_bytes).sum();
        assert_eq!(dwpt.field_capacity_total, recount);
    }

    #[test]
    fn text_field_options_change_norms_frequencies_positions_and_gap() {
        let fields = [
            (FieldId::new(0), "a", DwptFieldValue::Text("x y x")),
            (FieldId::new(0), "a", DwptFieldValue::Text("z")),
            (FieldId::new(1), "b", DwptFieldValue::Text("x y x")),
            (FieldId::new(1), "b", DwptFieldValue::Text("z")),
        ];
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([0xCD; 16]));
        dwpt.set_field_text_options(
            FieldId::new(0),
            TextFieldOptions {
                norms: false,
                freqs: false,
                positions: false,
                ..TextFieldOptions::default()
            },
        );
        dwpt.set_field_text_options(
            FieldId::new(1),
            TextFieldOptions {
                position_increment_gap: Some(5),
                ..TextFieldOptions::default()
            },
        );
        let doc = DwptDocument {
            id: DocumentId::user_provided("d").expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &fields,
            raw_source: b"{}",
        };
        dwpt.index_document(&doc, SeqNo::new(0).expect("seq"), 1)
            .expect("index");

        let a = dwpt.field(FieldId::new(0)).expect("a");
        let info = a.to_field_info();
        assert!(!info.norms && !info.has_positions);
        assert!(a.norms().is_empty());
        // Without frequencies a posting counts once: x, y and z.
        assert_eq!(a.to_bm25_stats().expect("stats").sum_total_term_freq, 3);

        let b = dwpt.field(FieldId::new(1)).expect("b");
        // Last position 2, then the gap of five and one more increment.
        assert_eq!(b.term_dict().positions_for_term_doc("z", 0)[0].0, 8);
        assert!(b.to_field_info().norms);
    }

    #[test]
    fn index_phrases_and_index_prefixes_emit_hidden_subfields() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([0xCE; 16]));
        dwpt.set_field_text_options(
            FieldId::new(0),
            TextFieldOptions {
                phrase_field: Some(FieldId::new(1)),
                prefix_field: Some((FieldId::new(2), 2, 4)),
                ..TextFieldOptions::default()
            },
        );
        let fields = [(
            FieldId::new(0),
            "t",
            DwptFieldValue::Text("quick brown fox"),
        )];
        let doc = DwptDocument {
            id: DocumentId::user_provided("d1").expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &fields,
            raw_source: b"{}",
        };
        dwpt.index_document(&doc, SeqNo::new(0).expect("seq"), 1)
            .expect("index");

        let phrase = dwpt.field(FieldId::new(1)).expect("phrase subfield");
        assert_eq!(phrase.name(), "t._index_phrase");
        assert_eq!(
            phrase.term_dict().positions_for_term_doc("quick brown", 0)[0].0,
            0
        );
        assert_eq!(
            phrase.term_dict().positions_for_term_doc("brown fox", 0)[0].0,
            1
        );
        assert_eq!(
            phrase.to_bm25_stats().expect("stats").sum_total_term_freq,
            2
        );

        let prefix = dwpt.field(FieldId::new(2)).expect("prefix subfield");
        assert_eq!(prefix.name(), "t._index_prefix");
        assert!(!prefix.to_field_info().norms);
        assert!(prefix.norms().is_empty());
        assert!(
            !prefix
                .term_dict()
                .positions_for_term_doc("qu", 0)
                .is_empty()
        );
        assert!(
            !prefix
                .term_dict()
                .positions_for_term_doc("qui", 0)
                .is_empty()
        );
        assert!(
            !prefix
                .term_dict()
                .positions_for_term_doc("quic", 0)
                .is_empty()
        );
        assert!(
            prefix
                .term_dict()
                .positions_for_term_doc("quick", 0)
                .is_empty()
        );
        assert!(
            !prefix
                .term_dict()
                .positions_for_term_doc("fo", 0)
                .is_empty()
        );
        assert!(
            !prefix
                .term_dict()
                .positions_for_term_doc("fox", 0)
                .is_empty()
        );
        // 3 n-grams for "quick", 3 for "brown", 2 for "fox" = 8 total terms.
        assert_eq!(
            prefix.to_bm25_stats().expect("stats").sum_total_term_freq,
            8
        );
    }

    #[test]
    fn fixed_shingles_insert_filler_on_gap() {
        let tokens = vec![("quick".to_owned(), 1, 0, 5), ("fox".to_owned(), 2, 9, 12)];
        let shingles = build_fixed_shingles(&tokens);
        let texts: Vec<&str> = shingles.iter().map(|t| t.0.as_str()).collect();
        assert_eq!(texts, vec!["quick _"]);

        let gap3 = vec![("quick".to_owned(), 1, 0, 5), ("fox".to_owned(), 3, 12, 15)];
        let texts3: Vec<String> = build_fixed_shingles(&gap3)
            .into_iter()
            .map(|t| t.0)
            .collect();
        assert_eq!(texts3, vec!["quick _"]);
    }

    #[test]
    fn fixed_shingles_pair_stacked_tokens_across_adjacent_positions() {
        // Position 0: ["a", "syn"], Position 1: ["next", "alt"]
        let tokens = vec![
            ("a".to_owned(), 1, 0, 1),
            ("syn".to_owned(), 0, 0, 1),
            ("next".to_owned(), 1, 2, 6),
            ("alt".to_owned(), 0, 2, 6),
        ];
        let shingles = build_fixed_shingles(&tokens);
        let texts: Vec<&str> = shingles.iter().map(|t| t.0.as_str()).collect();
        assert_eq!(texts, vec!["a next", "a alt", "syn next", "syn alt"]);
        assert_eq!(shingles[0].1, 1);
        assert_eq!(shingles[1].1, 0);
        assert_eq!(shingles[2].1, 0);
        assert_eq!(shingles[3].1, 0);
    }

    #[test]
    fn fixed_shingles_exact_phrase_matches_parent_on_random_stacked_streams() {
        // Deterministic LCG over stacked tokens and gaps.
        let vocab = ["a", "b", "c", "d"];
        let mut seed = 0x5EED_CAFE_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize
        };
        for _ in 0..50 {
            let len = 2 + (next() % 6);
            let mut tokens = Vec::new();
            let mut pos_terms: Vec<(u32, Vec<String>)> = Vec::new();
            let mut abs_pos = 0u32;
            for i in 0..len {
                let inc = if i == 0 {
                    1
                } else {
                    match next() % 5 {
                        0 | 1 => 0, // stacked synonym
                        2 => 2,     // gap of 1
                        _ => 1,
                    }
                };
                if i > 0 {
                    abs_pos += inc;
                }
                let word = vocab[next() % vocab.len()].to_owned();
                tokens.push((word.clone(), inc, i as u32, i as u32 + 1));
                if let Some((p, v)) = pos_terms.last_mut()
                    && *p == abs_pos
                {
                    v.push(word);
                } else {
                    pos_terms.push((abs_pos, vec![word]));
                }
            }
            let shingles = build_fixed_shingles(&tokens);
            let mut shingle_pos: std::collections::BTreeMap<String, Vec<u32>> =
                std::collections::BTreeMap::new();
            let mut cur = 0u32;
            for (idx, (text, inc, _, _)) in shingles.iter().enumerate() {
                if idx > 0 {
                    cur += inc;
                }
                shingle_pos.entry(text.clone()).or_default().push(cur);
            }
            // Check every adjacent gap-1 pair matches on both parent and shingle index.
            for w in pos_terms.windows(2) {
                if w[1].0 - w[0].0 != 1 {
                    continue;
                }
                for a in &w[0].1 {
                    for b in &w[1].1 {
                        let key = format!("{a} {b}");
                        assert!(
                            shingle_pos.get(&key).is_some_and(|ps| ps.contains(&w[0].0)),
                            "missing shingle {key:?} at pos {} for {tokens:?}",
                            w[0].0
                        );
                    }
                }
            }
        }
    }
}
