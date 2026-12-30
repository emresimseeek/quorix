//! Two-level fixed-chunk script arena (`256 × 64 KiB` = 16 MiB hard cap).
//!
//! Every dynamic script object (string, list header/segments, map header/entries)
//! lives inside lazily allocated fixed `64 KiB` chunks; no payload buffer ever
//! bypasses the arena cap. The arena is 100% safe Rust: all object headers and
//! values are encoded/decoded through little-endian byte slices (`to_le_bytes` /
//! `from_le_bytes`), so it is clean under Miri Strict Provenance.

#![deny(unsafe_code)]

use std::fmt;

use crate::runtime_error::ScriptError;
use crate::value::{ChunkHandle, DefValue, ValueTag};

/// Size of each fixed arena chunk (64 KiB).
pub const SCRIPT_ARENA_CHUNK_BYTES: usize = 64 * 1024;
/// Maximum number of chunks in the default 16 MiB script arena.
pub const SCRIPT_ARENA_MAX_CHUNKS: usize = 256;
/// Default hard memory cap (`script.painless.memory.limit`): 16 MiB.
pub const SCRIPT_ARENA_DEFAULT_BYTES: usize = SCRIPT_ARENA_CHUNK_BYTES * SCRIPT_ARENA_MAX_CHUNKS;

/// Closure header byte count (`func_idx: u32` + `capture_count: u32`).
const CLOSURE_HEADER_BYTES: usize = 8;
/// Maximum captured values stored inline in a single closure record.
pub const SCRIPT_ARENA_MAX_CAPTURES: usize =
    (SCRIPT_ARENA_CHUNK_BYTES - CLOSURE_HEADER_BYTES) / DEF_VALUE_BYTES;

/// String header byte count (`len: u32` + `is_ascii: u8`).
const STRING_HEADER_BYTES: usize = 5;
/// Sentinel `len` marking a large string stored outside fixed 64 KiB chunks (counted against
/// the arena's byte limit). Header layout: `[marker: u32][is_ascii: u8][index: u32]`.
const LARGE_STRING_MARKER: u32 = u32::MAX;
const LARGE_STRING_HEADER_BYTES: usize = 9;
/// Maximum UTF-8 payload bytes that fit in one chunk-backed string object.
pub const SCRIPT_ARENA_MAX_STRING_BYTES: usize = SCRIPT_ARENA_CHUNK_BYTES - STRING_HEADER_BYTES;

/// Collection header byte count (`len: u32` + `head: u32` + `tail: u32`).
const AGG_HEADER_BYTES: usize = 12;
/// Segment header byte count (`count: u16` + `cap: u16` + `next: u32`).
const SEG_HEADER_BYTES: usize = 8;
/// Sentinel segment reference stored in chunk headers (`next == NO_SEG`).
const NO_SEG: u32 = u32::MAX;

/// Encoded size of one `DefValue`.
const DEF_VALUE_BYTES: usize = 16;
/// Size of one list slot (`DefValue`).
const LIST_SLOT_BYTES: usize = DEF_VALUE_BYTES;
/// Initial list segment capacity.
const LIST_INITIAL_SEG_CAP: usize = 8;
/// Maximum list slots that fit in one 64 KiB chunk segment.
const LIST_MAX_SEG_CAP: usize = (SCRIPT_ARENA_CHUNK_BYTES - SEG_HEADER_BYTES) / LIST_SLOT_BYTES;
/// Size of one map entry (key `DefValue` + value `DefValue`).
const MAP_ENTRY_BYTES: usize = DEF_VALUE_BYTES * 2;
/// Initial map entry segment capacity.
const MAP_INITIAL_SEG_CAP: usize = 8;
/// Maximum map entries that fit in one 64 KiB chunk segment.
const MAP_MAX_SEG_CAP: usize = (SCRIPT_ARENA_CHUNK_BYTES - SEG_HEADER_BYTES) / MAP_ENTRY_BYTES;

const _: () = assert!(SCRIPT_ARENA_MAX_STRING_BYTES < SCRIPT_ARENA_CHUNK_BYTES);
const _: () =
    assert!(LIST_MAX_SEG_CAP * LIST_SLOT_BYTES + SEG_HEADER_BYTES <= SCRIPT_ARENA_CHUNK_BYTES);
const _: () =
    assert!(MAP_MAX_SEG_CAP * MAP_ENTRY_BYTES + SEG_HEADER_BYTES <= SCRIPT_ARENA_CHUNK_BYTES);

/// Decodes a 16-byte little-endian [`DefValue`] from the start of `bytes`.
#[must_use]
pub fn read_def_value(bytes: &[u8]) -> Option<DefValue> {
    let raw: [u8; DEF_VALUE_BYTES] = bytes.get(..DEF_VALUE_BYTES)?.try_into().ok()?;
    Some(DefValue::from_le_bytes(raw))
}

/// Encodes `value` as 16 little-endian bytes at the start of `dst`.
///
/// The caller must provide a slot of at least 16 bytes; all arena callers use
/// fixed 16-byte slot slices.
pub fn write_def_value(dst: &mut [u8], value: DefValue) {
    let slot = &mut dst[..DEF_VALUE_BYTES];
    slot.copy_from_slice(&value.to_le_bytes());
}

#[derive(Debug, Copy, Clone)]
struct AggHeader {
    len: u32,
    head: Option<ChunkHandle>,
    tail: Option<ChunkHandle>,
}

#[derive(Debug, Copy, Clone)]
struct SegHeader {
    count: u16,
    cap: u16,
    next: Option<ChunkHandle>,
}

const fn encode_seg(handle: Option<ChunkHandle>) -> u32 {
    match handle {
        Some(handle) => ((handle.chunk_idx as u32) << 16) | (handle.offset as u32),
        None => NO_SEG,
    }
}

const fn decode_seg(raw: u32) -> Option<Option<ChunkHandle>> {
    if raw == NO_SEG {
        Some(None)
    } else if (raw & 0xFF00_0000) != 0 {
        None
    } else {
        Some(Some(ChunkHandle::new((raw >> 16) as u8, raw as u16)))
    }
}

/// Deepest nesting of lists and maps that leaves a script.
pub const MAX_VALUE_DEPTH: usize = 256;

/// Largest unfolded size of a value that leaves a script, in units of 16 bytes.
const MAX_VALUE_COST: usize = 4 * 1024 * 1024;

/// Reason of the error for a list or map that contains itself.
pub const SELF_REFERENCE_MESSAGE: &str = "Iterable object is self-referencing itself";

/// Bytes of a [`ScriptArena`] at one moment, see [`ScriptArena::image`].
#[derive(Debug, Clone)]
pub struct ArenaImage(Box<[u8]>);

/// Per-script bounded arena backed by lazily allocated fixed 64 KiB chunks.
pub struct ScriptArena {
    chunks: Vec<Box<[u8; SCRIPT_ARENA_CHUNK_BYTES]>>,
    active_chunks: usize,
    offsets: [u32; SCRIPT_ARENA_MAX_CHUNKS],
    used_bytes: usize,
    max_chunks: usize,
    frozen_maps: Vec<ChunkHandle>,
    freeze_enabled: bool,
    error_offset: Option<u32>,
    pub(crate) scratch: Option<Box<crate::vm::Scratch>>,
    /// Library objects of the interpreter that values refer to by index.
    pub(crate) natives: Vec<crate::vm::ext::Native>,
    /// Lists and maps that are more than an `ArrayList` or a `HashMap`.
    pub(crate) kinds: std::collections::HashMap<u64, crate::vm::ext::Kind>,
    /// Opt-in overflow strings larger than [`SCRIPT_ARENA_MAX_STRING_BYTES`], strictly accounted
    /// against `limit_bytes()`. Disabled by default for ordinary scripts.
    large_strings_enabled: bool,
    large_strings: Vec<(String, bool)>,
}

impl fmt::Debug for ScriptArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptArena")
            .field("used_bytes", &self.used_bytes)
            .field("allocated_chunks", &self.allocated_chunks())
            .field("allocated_bytes", &self.allocated_bytes())
            .field("limit_bytes", &self.limit_bytes())
            .field("max_chunks", &self.max_chunks)
            .finish()
    }
}

impl Default for ScriptArena {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            active_chunks: 0,
            offsets: [0; SCRIPT_ARENA_MAX_CHUNKS],
            used_bytes: 0,
            max_chunks: SCRIPT_ARENA_MAX_CHUNKS,
            frozen_maps: Vec::new(),
            freeze_enabled: false,
            error_offset: None,
            scratch: None,
            natives: Vec::new(),
            kinds: std::collections::HashMap::new(),
            large_strings_enabled: false,
            large_strings: Vec::new(),
        }
    }
}

impl ScriptArena {
    /// Creates an arena bounded to `max_chunks` fixed 64 KiB chunks (`1..=256`).
    ///
    /// Returns [`ScriptError::IllegalArgument`] when `max_chunks` is zero or
    /// exceeds [`SCRIPT_ARENA_MAX_CHUNKS`].
    pub fn new(max_chunks: usize) -> Result<Self, ScriptError> {
        if !(1..=SCRIPT_ARENA_MAX_CHUNKS).contains(&max_chunks) {
            return Err(ScriptError::IllegalArgument);
        }
        Ok(Self {
            chunks: Vec::new(),
            active_chunks: 0,
            offsets: [0; SCRIPT_ARENA_MAX_CHUNKS],
            used_bytes: 0,
            max_chunks,
            frozen_maps: Vec::new(),
            freeze_enabled: false,
            error_offset: None,
            scratch: None,
            natives: Vec::new(),
            kinds: std::collections::HashMap::new(),
            large_strings_enabled: false,
            large_strings: Vec::new(),
        })
    }

    /// Creates an arena with the default `256 × 64 KiB` (16 MiB) limit.
    #[must_use]
    pub fn with_default_limits() -> Self {
        Self::default()
    }

    /// Allows strings larger than [`SCRIPT_ARENA_MAX_STRING_BYTES`] to be stored in an overflow
    /// table while still counting every byte against [`Self::limit_bytes`].
    #[must_use]
    pub const fn with_large_strings(mut self) -> Self {
        self.large_strings_enabled = true;
        self
    }

    /// Returns whether overflow large strings are enabled on this arena.
    #[must_use]
    pub const fn allows_large_strings(&self) -> bool {
        self.large_strings_enabled
    }

    /// Maximum single-string byte length accepted by this arena.
    #[must_use]
    pub fn max_string_bytes(&self) -> usize {
        if self.large_strings_enabled {
            self.limit_bytes()
        } else {
            SCRIPT_ARENA_MAX_STRING_BYTES
        }
    }

    /// Bytes currently allocated in the active document.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Number of backing chunk slabs currently allocated (high-water mark).
    #[must_use]
    pub fn allocated_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Backing heap bytes currently retained by chunk slabs.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.chunks.len() * SCRIPT_ARENA_CHUNK_BYTES
    }

    /// Configured hard memory limit in bytes.
    #[must_use]
    pub fn limit_bytes(&self) -> usize {
        self.max_chunks * SCRIPT_ARENA_CHUNK_BYTES
    }

    /// Configured maximum chunk count (`1..=256`).
    #[must_use]
    pub fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    /// Fixed size of each arena chunk.
    #[must_use]
    pub const fn chunk_bytes(&self) -> usize {
        SCRIPT_ARENA_CHUNK_BYTES
    }

    /// Resets the arena between documents in O(1), retaining allocated chunk
    /// slabs for zero-allocation reuse on the next document.
    pub fn reset(&mut self) {
        self.error_offset = None;
        self.frozen_maps.clear();
        self.active_chunks = 0;
        self.used_bytes = 0;
        if !self.natives.is_empty() {
            self.natives.clear();
        }
        if !self.kinds.is_empty() {
            self.kinds.clear();
        }
        if !self.large_strings.is_empty() {
            self.large_strings.clear();
        }
    }

    pub(crate) fn native(&self, value: DefValue) -> Option<&crate::vm::ext::Native> {
        self.natives.get(value.as_object()? as usize)
    }

    /// Copies everything allocated since the last reset, when it fits into `max_bytes` of the
    /// first chunk. [`Self::restore`] brings it back without allocating the values again.
    #[must_use]
    pub fn image(&self, max_bytes: usize) -> Option<ArenaImage> {
        let len = self.used_bytes;
        if self.active_chunks != 1
            || !self.large_strings.is_empty()
            || len > max_bytes
            || self.offsets[0] as usize != len
        {
            return None;
        }
        Some(ArenaImage(self.chunks.first()?.get(..len)?.into()))
    }

    /// Resets the arena to the state `image` was taken in; handles of that state are valid again.
    ///
    /// # Errors
    /// [`ScriptError::MemoryLimitExceeded`] when the image does not fit into this arena.
    pub fn restore(&mut self, image: &ArenaImage) -> Result<(), ScriptError> {
        self.reset();
        let len = image.0.len();
        if len == 0 {
            return Ok(());
        }
        let handle = self.bump_alloc(len)?;
        self.slice_mut(handle, len)
            .ok_or(ScriptError::IllegalState)?
            .copy_from_slice(&image.0);
        Ok(())
    }

    /// Source offset of the instruction at which the last run failed, when it is known.
    #[must_use]
    pub const fn error_offset(&self) -> Option<u32> {
        self.error_offset
    }

    /// Records the source offset of a failing instruction.
    pub fn set_error_offset(&mut self, offset: Option<u32>) {
        self.error_offset = offset;
    }

    /// Releases all backing chunk slabs and resets the arena.
    pub fn release_chunks(&mut self) {
        self.frozen_maps.clear();
        self.chunks.clear();
        self.chunks.shrink_to_fit();
        self.large_strings.clear();
        self.large_strings.shrink_to_fit();
        self.active_chunks = 0;
        self.used_bytes = 0;
    }

    fn allocate_chunk() -> Result<Box<[u8; SCRIPT_ARENA_CHUNK_BYTES]>, ScriptError> {
        vec![0_u8; SCRIPT_ARENA_CHUNK_BYTES]
            .into_boxed_slice()
            .try_into()
            .map_err(|_| ScriptError::IllegalState)
    }

    fn activate_next_chunk(&mut self, requested: usize) -> Result<(), ScriptError> {
        if self.active_chunks >= self.max_chunks {
            return Err(ScriptError::MemoryLimitExceeded {
                requested,
                limit: self.limit_bytes(),
                used: self.used_bytes,
            });
        }
        let index = self.active_chunks;
        if index >= self.chunks.len() {
            self.chunks.push(Self::allocate_chunk()?);
        }
        self.offsets[index] = 0;
        self.active_chunks += 1;
        Ok(())
    }

    fn bump_alloc(&mut self, len: usize) -> Result<ChunkHandle, ScriptError> {
        let limit = self.limit_bytes();
        if len > SCRIPT_ARENA_CHUNK_BYTES
            || self
                .used_bytes
                .checked_add(len)
                .is_none_or(|next| next > limit)
        {
            return Err(ScriptError::MemoryLimitExceeded {
                requested: len,
                limit,
                used: self.used_bytes,
            });
        }
        if self.active_chunks == 0 {
            self.activate_next_chunk(len)?;
        }
        loop {
            let index = self.active_chunks - 1;
            let offset = self.offsets[index] as usize;
            if offset + len <= SCRIPT_ARENA_CHUNK_BYTES {
                self.offsets[index] = (offset + len) as u32;
                self.used_bytes += len;
                let chunk_idx = u8::try_from(index).map_err(|_| ScriptError::IllegalState)?;
                let offset = u16::try_from(offset).map_err(|_| ScriptError::IllegalState)?;
                return Ok(ChunkHandle::new(chunk_idx, offset));
            }
            self.activate_next_chunk(len)?;
        }
    }

    fn bytes_at(&self, chunk_idx: u8, start: usize, len: usize) -> Option<&[u8]> {
        let index = usize::from(chunk_idx);
        if index >= self.active_chunks {
            return None;
        }
        let chunk = self.chunks.get(index)?;
        let end = start.checked_add(len)?;
        if end > SCRIPT_ARENA_CHUNK_BYTES {
            return None;
        }
        chunk.as_slice().get(start..end)
    }

    fn bytes_at_mut(&mut self, chunk_idx: u8, start: usize, len: usize) -> Option<&mut [u8]> {
        let index = usize::from(chunk_idx);
        if index >= self.active_chunks {
            return None;
        }
        let chunk = self.chunks.get_mut(index)?;
        let end = start.checked_add(len)?;
        if end > SCRIPT_ARENA_CHUNK_BYTES {
            return None;
        }
        chunk.as_mut_slice().get_mut(start..end)
    }

    fn slice(&self, handle: ChunkHandle, len: usize) -> Option<&[u8]> {
        self.bytes_at(handle.chunk_idx, usize::from(handle.offset), len)
    }

    fn slice_mut(&mut self, handle: ChunkHandle, len: usize) -> Option<&mut [u8]> {
        self.bytes_at_mut(handle.chunk_idx, usize::from(handle.offset), len)
    }

    // ------------------------------------------------------------------
    // Strings (`[len: u32][is_ascii: u8][utf8 bytes...]`)
    // ------------------------------------------------------------------

    /// Allocates a UTF-8 string inside one chunk and returns a `Str` [`DefValue`].
    ///
    /// Returns [`ScriptError::StringTooLong`] when the payload exceeds
    /// [`SCRIPT_ARENA_MAX_STRING_BYTES`], or [`ScriptError::MemoryLimitExceeded`]
    /// when the arena cap would be exceeded.
    pub fn alloc_str(&mut self, value: &str) -> Result<DefValue, ScriptError> {
        let len = value.len();
        if len > SCRIPT_ARENA_MAX_STRING_BYTES {
            if !self.large_strings_enabled {
                return Err(ScriptError::StringTooLong);
            }
            let limit = self.limit_bytes();
            let total_charge = LARGE_STRING_HEADER_BYTES
                .checked_add(len)
                .ok_or(ScriptError::StringTooLong)?;
            if self
                .used_bytes
                .checked_add(total_charge)
                .is_none_or(|next| next > limit)
            {
                return Err(ScriptError::MemoryLimitExceeded {
                    requested: total_charge,
                    limit,
                    used: self.used_bytes,
                });
            }
            let index =
                u32::try_from(self.large_strings.len()).map_err(|_| ScriptError::StringTooLong)?;
            let handle = self.bump_alloc(LARGE_STRING_HEADER_BYTES)?;
            let is_ascii = value.is_ascii();
            let mut header = [0_u8; LARGE_STRING_HEADER_BYTES];
            header[..4].copy_from_slice(&LARGE_STRING_MARKER.to_le_bytes());
            header[4] = u8::from(is_ascii);
            header[5..9].copy_from_slice(&index.to_le_bytes());
            let Some(buf) = self.slice_mut(handle, LARGE_STRING_HEADER_BYTES) else {
                return Err(ScriptError::IllegalState);
            };
            buf.copy_from_slice(&header);
            self.large_strings.push((value.to_owned(), is_ascii));
            self.used_bytes += len;
            return Ok(DefValue::from_chunk_ref(ValueTag::Str, handle));
        }
        let total = STRING_HEADER_BYTES + len;
        let handle = self.bump_alloc(total)?;
        let len_u32 = u32::try_from(len).map_err(|_| ScriptError::StringTooLong)?;
        let mut header = [0_u8; STRING_HEADER_BYTES];
        header[..4].copy_from_slice(&len_u32.to_le_bytes());
        header[4] = u8::from(value.is_ascii());
        let Some(buf) = self.slice_mut(handle, total) else {
            return Err(ScriptError::IllegalState);
        };
        let (head, body) = buf.split_at_mut(STRING_HEADER_BYTES);
        head.copy_from_slice(&header);
        body.copy_from_slice(value.as_bytes());
        Ok(DefValue::from_chunk_ref(ValueTag::Str, handle))
    }

    fn large_str_index(&self, handle: ChunkHandle) -> Option<usize> {
        let header = self.slice(handle, LARGE_STRING_HEADER_BYTES)?;
        let idx = u32::from_le_bytes(header[5..9].try_into().ok()?) as usize;
        (idx < self.large_strings.len()).then_some(idx)
    }

    fn str_header(&self, handle: ChunkHandle) -> Option<(usize, bool)> {
        let header = self.slice(handle, STRING_HEADER_BYTES)?;
        let raw_len = u32::from_le_bytes(header[0..4].try_into().ok()?);
        if raw_len == LARGE_STRING_MARKER {
            let idx = self.large_str_index(handle)?;
            let (s, is_ascii) = self.large_strings.get(idx)?;
            return Some((s.len(), *is_ascii));
        }
        let len = raw_len as usize;
        if len > SCRIPT_ARENA_MAX_STRING_BYTES {
            return None;
        }
        Some((len, header[4] != 0))
    }

    /// Reads a chunk-backed or overflow-backed string as a borrowed `&str`.
    #[must_use]
    pub fn get_str(&self, handle: ChunkHandle) -> Option<&str> {
        let header = self.slice(handle, STRING_HEADER_BYTES)?;
        let raw_len = u32::from_le_bytes(header[0..4].try_into().ok()?);
        if raw_len == LARGE_STRING_MARKER {
            let idx = self.large_str_index(handle)?;
            return self.large_strings.get(idx).map(|(s, _)| s.as_str());
        }
        let len = raw_len as usize;
        if len > SCRIPT_ARENA_MAX_STRING_BYTES {
            return None;
        }
        let bytes = self.slice(handle, STRING_HEADER_BYTES + len)?;
        std::str::from_utf8(bytes.get(STRING_HEADER_BYTES..)?).ok()
    }

    /// Returns whether the string is pure ASCII (O(1) UTF-8 == UTF-16 index fast path).
    #[must_use]
    pub fn str_is_ascii(&self, handle: ChunkHandle) -> Option<bool> {
        self.str_header(handle).map(|(_, is_ascii)| is_ascii)
    }

    /// Returns the UTF-8 byte length of the string.
    #[must_use]
    pub fn str_byte_len(&self, handle: ChunkHandle) -> Option<usize> {
        self.str_header(handle).map(|(len, _)| len)
    }

    // ------------------------------------------------------------------
    // Collection headers (shared by lists and maps)
    // ------------------------------------------------------------------

    fn read_agg_header(&self, handle: ChunkHandle) -> Option<AggHeader> {
        let bytes = self.slice(handle, AGG_HEADER_BYTES)?;
        let len = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let head = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let tail = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        Some(AggHeader {
            len,
            head: decode_seg(head)?,
            tail: decode_seg(tail)?,
        })
    }

    fn write_agg_header(&mut self, handle: ChunkHandle, header: AggHeader) -> bool {
        let mut bytes = [0_u8; AGG_HEADER_BYTES];
        bytes[0..4].copy_from_slice(&header.len.to_le_bytes());
        bytes[4..8].copy_from_slice(&encode_seg(header.head).to_le_bytes());
        bytes[8..12].copy_from_slice(&encode_seg(header.tail).to_le_bytes());
        let Some(dst) = self.slice_mut(handle, AGG_HEADER_BYTES) else {
            return false;
        };
        dst.copy_from_slice(&bytes);
        true
    }

    fn read_seg_header(&self, seg: ChunkHandle) -> Option<SegHeader> {
        let bytes = self.slice(seg, SEG_HEADER_BYTES)?;
        let count = u16::from_le_bytes(bytes[0..2].try_into().ok()?);
        let cap = u16::from_le_bytes(bytes[2..4].try_into().ok()?);
        let next = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        Some(SegHeader {
            count,
            cap,
            next: decode_seg(next)?,
        })
    }

    fn write_seg_header(&mut self, seg: ChunkHandle, header: SegHeader) -> bool {
        let mut bytes = [0_u8; SEG_HEADER_BYTES];
        bytes[0..2].copy_from_slice(&header.count.to_le_bytes());
        bytes[2..4].copy_from_slice(&header.cap.to_le_bytes());
        bytes[4..8].copy_from_slice(&encode_seg(header.next).to_le_bytes());
        let Some(dst) = self.slice_mut(seg, SEG_HEADER_BYTES) else {
            return false;
        };
        dst.copy_from_slice(&bytes);
        true
    }

    fn alloc_segment(&mut self, cap: usize, slot_bytes: usize) -> Result<ChunkHandle, ScriptError> {
        let cap_u16 = u16::try_from(cap).map_err(|_| ScriptError::IllegalArgument)?;
        let payload = cap
            .checked_mul(slot_bytes)
            .ok_or(ScriptError::IllegalArgument)?;
        let total = SEG_HEADER_BYTES
            .checked_add(payload)
            .ok_or(ScriptError::IllegalArgument)?;
        let seg = self.bump_alloc(total)?;
        if !self.write_seg_header(
            seg,
            SegHeader {
                count: 0,
                cap: cap_u16,
                next: None,
            },
        ) {
            return Err(ScriptError::IllegalState);
        }
        Ok(seg)
    }

    // ------------------------------------------------------------------
    // Lists (chunk-stored header + linked segment chain of DefValue slots)
    // ------------------------------------------------------------------

    /// Allocates an empty arena-backed list and returns a `List` [`DefValue`].
    pub fn alloc_list(&mut self) -> Result<DefValue, ScriptError> {
        let handle = self.bump_alloc(AGG_HEADER_BYTES)?;
        let header = AggHeader {
            len: 0,
            head: None,
            tail: None,
        };
        if !self.write_agg_header(handle, header) {
            return Err(ScriptError::IllegalState);
        }
        Ok(DefValue::from_chunk_ref(ValueTag::List, handle))
    }

    /// Returns the logical number of elements in a list.
    #[must_use]
    pub fn list_len(&self, list: ChunkHandle) -> Option<u32> {
        self.read_agg_header(list).map(|header| header.len)
    }

    fn locate_list_slot(&self, list: ChunkHandle, index: u32) -> Option<(u8, usize)> {
        let header = self.read_agg_header(list)?;
        if index >= header.len {
            return None;
        }
        let mut remaining = index;
        let mut seg = header.head;
        while let Some(current) = seg {
            let seg_header = self.read_seg_header(current)?;
            let count = u32::from(seg_header.count);
            if remaining < count {
                let offset = usize::from(current.offset)
                    + SEG_HEADER_BYTES
                    + remaining as usize * LIST_SLOT_BYTES;
                self.bytes_at(current.chunk_idx, offset, LIST_SLOT_BYTES)?;
                return Some((current.chunk_idx, offset));
            }
            remaining -= count;
            seg = seg_header.next;
        }
        None
    }

    /// Returns the element at `index`.
    #[must_use]
    pub fn list_get(&self, list: ChunkHandle, index: u32) -> Option<DefValue> {
        let (chunk_idx, offset) = self.locate_list_slot(list, index)?;
        let bytes = self.bytes_at(chunk_idx, offset, LIST_SLOT_BYTES)?;
        read_def_value(bytes)
    }

    /// Key (`index` 0) or value (`index` 1) of a `Map.entrySet()` entry, which is stored as a
    /// two-element list; `None` for lists of any other length.
    #[must_use]
    pub fn map_entry_part(&self, entry: ChunkHandle, index: u32) -> Option<DefValue> {
        if self.list_len(entry)? != 2 {
            return None;
        }
        self.list_get(entry, index)
    }

    /// Overwrites the element at `index`.
    pub fn list_set(
        &mut self,
        list: ChunkHandle,
        index: u32,
        value: DefValue,
    ) -> Result<(), ScriptError> {
        if self.read_agg_header(list).is_none() {
            return Err(ScriptError::IllegalState);
        }
        let Some((chunk_idx, offset)) = self.locate_list_slot(list, index) else {
            return Err(ScriptError::IndexOutOfBounds);
        };
        let Some(slot) = self.bytes_at_mut(chunk_idx, offset, LIST_SLOT_BYTES) else {
            return Err(ScriptError::IllegalState);
        };
        write_def_value(slot, value);
        Ok(())
    }

    fn write_list_slot(
        &mut self,
        chunk_idx: u8,
        offset: usize,
        value: DefValue,
    ) -> Result<(), ScriptError> {
        let Some(slot) = self.bytes_at_mut(chunk_idx, offset, LIST_SLOT_BYTES) else {
            return Err(ScriptError::IllegalState);
        };
        write_def_value(slot, value);
        Ok(())
    }

    /// Removes and returns the last element of a list, or `None` when empty.
    pub fn list_pop(&mut self, list: ChunkHandle) -> Result<Option<DefValue>, ScriptError> {
        let Some(agg) = self.read_agg_header(list) else {
            return Err(ScriptError::IllegalState);
        };
        if agg.len == 0 {
            return Ok(None);
        }
        let index = agg.len - 1;
        let Some((chunk_idx, offset)) = self.locate_list_slot(list, index) else {
            return Err(ScriptError::IllegalState);
        };
        let Some(bytes) = self.bytes_at(chunk_idx, offset, LIST_SLOT_BYTES) else {
            return Err(ScriptError::IllegalState);
        };
        let Some(value) = read_def_value(bytes) else {
            return Err(ScriptError::IllegalState);
        };
        let mut remaining = index;
        let mut seg = agg.head;
        let mut found_seg = false;
        while let Some(current) = seg {
            let Some(seg_header) = self.read_seg_header(current) else {
                return Err(ScriptError::IllegalState);
            };
            let count = u32::from(seg_header.count);
            if remaining < count {
                let updated_seg = SegHeader {
                    count: seg_header.count - 1,
                    ..seg_header
                };
                if !self.write_seg_header(current, updated_seg) {
                    return Err(ScriptError::IllegalState);
                }
                found_seg = true;
                break;
            }
            remaining -= count;
            seg = seg_header.next;
        }
        if !found_seg {
            return Err(ScriptError::IllegalState);
        }
        let updated_agg = AggHeader { len: index, ..agg };
        if !self.write_agg_header(list, updated_agg) {
            return Err(ScriptError::IllegalState);
        }
        Ok(Some(value))
    }

    /// Appends `value` to a list, growing across chunks/segments as needed.
    ///
    /// Every segment allocation is charged against the arena memory cap; on
    /// exhaustion the list remains unmodified and [`ScriptError::MemoryLimitExceeded`]
    /// is returned.
    pub fn list_push(&mut self, list: ChunkHandle, value: DefValue) -> Result<(), ScriptError> {
        let Some(agg) = self.read_agg_header(list) else {
            return Err(ScriptError::IllegalState);
        };
        let next_len = agg.len.checked_add(1).ok_or(ScriptError::IllegalState)?;
        if let Some(tail) = agg.tail {
            let Some(tail_header) = self.read_seg_header(tail) else {
                return Err(ScriptError::IllegalState);
            };
            if tail_header.count < tail_header.cap {
                let offset = usize::from(tail.offset)
                    + SEG_HEADER_BYTES
                    + usize::from(tail_header.count) * LIST_SLOT_BYTES;
                self.write_list_slot(tail.chunk_idx, offset, value)?;
                let updated_seg = SegHeader {
                    count: tail_header.count + 1,
                    ..tail_header
                };
                if !self.write_seg_header(tail, updated_seg) {
                    return Err(ScriptError::IllegalState);
                }
                let updated_agg = AggHeader {
                    len: next_len,
                    ..agg
                };
                if !self.write_agg_header(list, updated_agg) {
                    return Err(ScriptError::IllegalState);
                }
                return Ok(());
            }
            let new_cap = usize::from(tail_header.cap)
                .saturating_mul(2)
                .clamp(LIST_INITIAL_SEG_CAP, LIST_MAX_SEG_CAP);
            let new_seg = self.alloc_segment(new_cap, LIST_SLOT_BYTES)?;
            let slot_offset = usize::from(new_seg.offset) + SEG_HEADER_BYTES;
            self.write_list_slot(new_seg.chunk_idx, slot_offset, value)?;
            let cap = u16::try_from(new_cap).map_err(|_| ScriptError::IllegalState)?;
            if !self.write_seg_header(
                new_seg,
                SegHeader {
                    count: 1,
                    cap,
                    next: None,
                },
            ) {
                return Err(ScriptError::IllegalState);
            }
            let linked_seg = SegHeader {
                next: Some(new_seg),
                ..tail_header
            };
            if !self.write_seg_header(tail, linked_seg) {
                return Err(ScriptError::IllegalState);
            }
            let updated_agg = AggHeader {
                len: next_len,
                head: agg.head,
                tail: Some(new_seg),
            };
            if !self.write_agg_header(list, updated_agg) {
                return Err(ScriptError::IllegalState);
            }
            return Ok(());
        }

        let new_seg = self.alloc_segment(LIST_INITIAL_SEG_CAP, LIST_SLOT_BYTES)?;
        let slot_offset = usize::from(new_seg.offset) + SEG_HEADER_BYTES;
        self.write_list_slot(new_seg.chunk_idx, slot_offset, value)?;
        let cap = u16::try_from(LIST_INITIAL_SEG_CAP).map_err(|_| ScriptError::IllegalState)?;
        if !self.write_seg_header(
            new_seg,
            SegHeader {
                count: 1,
                cap,
                next: None,
            },
        ) {
            return Err(ScriptError::IllegalState);
        }
        let updated_agg = AggHeader {
            len: next_len,
            head: Some(new_seg),
            tail: Some(new_seg),
        };
        if !self.write_agg_header(list, updated_agg) {
            return Err(ScriptError::IllegalState);
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Maps (chunk-stored header + linked segment chain of key/value entries)
    // ------------------------------------------------------------------

    /// Allocates an empty arena-backed map and returns a `Map` [`DefValue`].
    pub fn alloc_map(&mut self) -> Result<DefValue, ScriptError> {
        let handle = self.bump_alloc(AGG_HEADER_BYTES)?;
        let header = AggHeader {
            len: 0,
            head: None,
            tail: None,
        };
        if !self.write_agg_header(handle, header) {
            return Err(ScriptError::IllegalState);
        }
        Ok(DefValue::from_chunk_ref(ValueTag::Map, handle))
    }

    /// Returns the number of entries in a map.
    #[must_use]
    pub fn map_len(&self, map: ChunkHandle) -> Option<u32> {
        self.read_agg_header(map).map(|header| header.len)
    }

    fn locate_map_entry(&self, map: ChunkHandle, key: &DefValue) -> Option<(u8, usize)> {
        let agg = self.read_agg_header(map)?;
        let mut seg = agg.head;
        while let Some(current) = seg {
            let seg_header = self.read_seg_header(current)?;
            for index in 0..usize::from(seg_header.count) {
                let offset =
                    usize::from(current.offset) + SEG_HEADER_BYTES + index * MAP_ENTRY_BYTES;
                let bytes = self.bytes_at(current.chunk_idx, offset, MAP_ENTRY_BYTES)?;
                let entry_key = read_def_value(bytes)?;
                if key.structural_eq(&entry_key, self) {
                    return Some((current.chunk_idx, offset));
                }
            }
            seg = seg_header.next;
        }
        None
    }

    fn write_map_entry(
        &mut self,
        chunk_idx: u8,
        offset: usize,
        key: DefValue,
        value: DefValue,
    ) -> bool {
        let Some(entry) = self.bytes_at_mut(chunk_idx, offset, MAP_ENTRY_BYTES) else {
            return false;
        };
        write_def_value(&mut entry[..DEF_VALUE_BYTES], key);
        write_def_value(&mut entry[DEF_VALUE_BYTES..], value);
        true
    }

    /// Looks up `key` with structural equality and returns its value.
    #[must_use]
    pub fn map_get(&self, map: ChunkHandle, key: &DefValue) -> Option<DefValue> {
        let (chunk_idx, offset) = self.locate_map_entry(map, key)?;
        let bytes = self.bytes_at(chunk_idx, offset + DEF_VALUE_BYTES, DEF_VALUE_BYTES)?;
        read_def_value(bytes)
    }

    /// Returns `true` when `key` exists in the map under structural equality.
    #[must_use]
    pub fn map_contains_key(&self, map: ChunkHandle, key: &DefValue) -> bool {
        self.locate_map_entry(map, key).is_some()
    }

    /// Makes `map` unmodifiable: later writes fail with `UnsupportedOperation`.
    pub fn freeze_map(&mut self, map: ChunkHandle) {
        if self.freeze_enabled && !self.frozen_maps.contains(&map) {
            self.frozen_maps.push(map);
        }
    }

    /// Chooses whether [`Self::freeze_map`] has an effect for the next run.
    pub fn set_freeze_enabled(&mut self, enabled: bool) {
        self.freeze_enabled = enabled;
    }

    /// Makes every frozen map writable again.
    pub fn thaw_maps(&mut self) {
        self.frozen_maps.clear();
    }

    /// Returns `true` when `map` was frozen with [`Self::freeze_map`].
    #[must_use]
    pub fn is_frozen_map(&self, map: ChunkHandle) -> bool {
        !self.frozen_maps.is_empty() && self.frozen_maps.contains(&map)
    }

    /// Inserts or updates `(key, value)` using structural key equality.
    ///
    /// Returns `Ok(true)` when a new entry was inserted and `Ok(false)` when an
    /// existing entry was updated. Enforces the arena cap on every grow.
    pub fn map_insert(
        &mut self,
        map: ChunkHandle,
        key: DefValue,
        value: DefValue,
    ) -> Result<bool, ScriptError> {
        if self.is_frozen_map(map) {
            return Err(ScriptError::UnsupportedOperation);
        }
        let Some(agg) = self.read_agg_header(map) else {
            return Err(ScriptError::IllegalState);
        };
        if let Some((chunk_idx, offset)) = self.locate_map_entry(map, &key) {
            let Some(slot) =
                self.bytes_at_mut(chunk_idx, offset + DEF_VALUE_BYTES, DEF_VALUE_BYTES)
            else {
                return Err(ScriptError::IllegalState);
            };
            write_def_value(slot, value);
            return Ok(false);
        }
        let next_len = agg.len.checked_add(1).ok_or(ScriptError::IllegalState)?;
        if let Some(tail) = agg.tail {
            let Some(tail_header) = self.read_seg_header(tail) else {
                return Err(ScriptError::IllegalState);
            };
            if tail_header.count < tail_header.cap {
                let offset = usize::from(tail.offset)
                    + SEG_HEADER_BYTES
                    + usize::from(tail_header.count) * MAP_ENTRY_BYTES;
                if !self.write_map_entry(tail.chunk_idx, offset, key, value) {
                    return Err(ScriptError::IllegalState);
                }
                let updated_seg = SegHeader {
                    count: tail_header.count + 1,
                    ..tail_header
                };
                if !self.write_seg_header(tail, updated_seg) {
                    return Err(ScriptError::IllegalState);
                }
                let updated_agg = AggHeader {
                    len: next_len,
                    ..agg
                };
                if !self.write_agg_header(map, updated_agg) {
                    return Err(ScriptError::IllegalState);
                }
                return Ok(true);
            }
            let new_cap = usize::from(tail_header.cap)
                .saturating_mul(2)
                .clamp(MAP_INITIAL_SEG_CAP, MAP_MAX_SEG_CAP);
            let new_seg = self.alloc_segment(new_cap, MAP_ENTRY_BYTES)?;
            let entry_offset = usize::from(new_seg.offset) + SEG_HEADER_BYTES;
            if !self.write_map_entry(new_seg.chunk_idx, entry_offset, key, value) {
                return Err(ScriptError::IllegalState);
            }
            let cap = u16::try_from(new_cap).map_err(|_| ScriptError::IllegalState)?;
            if !self.write_seg_header(
                new_seg,
                SegHeader {
                    count: 1,
                    cap,
                    next: None,
                },
            ) {
                return Err(ScriptError::IllegalState);
            }
            let linked_seg = SegHeader {
                next: Some(new_seg),
                ..tail_header
            };
            if !self.write_seg_header(tail, linked_seg) {
                return Err(ScriptError::IllegalState);
            }
            let updated_agg = AggHeader {
                len: next_len,
                head: agg.head,
                tail: Some(new_seg),
            };
            if !self.write_agg_header(map, updated_agg) {
                return Err(ScriptError::IllegalState);
            }
            return Ok(true);
        }

        let new_seg = self.alloc_segment(MAP_INITIAL_SEG_CAP, MAP_ENTRY_BYTES)?;
        let entry_offset = usize::from(new_seg.offset) + SEG_HEADER_BYTES;
        if !self.write_map_entry(new_seg.chunk_idx, entry_offset, key, value) {
            return Err(ScriptError::IllegalState);
        }
        let cap = u16::try_from(MAP_INITIAL_SEG_CAP).map_err(|_| ScriptError::IllegalState)?;
        if !self.write_seg_header(
            new_seg,
            SegHeader {
                count: 1,
                cap,
                next: None,
            },
        ) {
            return Err(ScriptError::IllegalState);
        }
        let updated_agg = AggHeader {
            len: next_len,
            head: Some(new_seg),
            tail: Some(new_seg),
        };
        if !self.write_agg_header(map, updated_agg) {
            return Err(ScriptError::IllegalState);
        }
        Ok(true)
    }

    /// Removes `key` (structural equality), returning its previous value.
    pub fn map_remove(&mut self, map: ChunkHandle, key: &DefValue) -> Option<DefValue> {
        if self.is_frozen_map(map) {
            return None;
        }
        let agg = self.read_agg_header(map)?;
        let mut seg = agg.head;
        while let Some(current) = seg {
            let seg_header = self.read_seg_header(current)?;
            let count = usize::from(seg_header.count);
            for index in 0..count {
                let offset =
                    usize::from(current.offset) + SEG_HEADER_BYTES + index * MAP_ENTRY_BYTES;
                let bytes = self.bytes_at(current.chunk_idx, offset, MAP_ENTRY_BYTES)?;
                let entry_key = read_def_value(bytes)?;
                if !key.structural_eq(&entry_key, self) {
                    continue;
                }
                let removed = read_def_value(&bytes[DEF_VALUE_BYTES..])?;
                let last_index = count - 1;
                if index != last_index {
                    let last_offset = usize::from(current.offset)
                        + SEG_HEADER_BYTES
                        + last_index * MAP_ENTRY_BYTES;
                    let last_bytes =
                        self.bytes_at(current.chunk_idx, last_offset, MAP_ENTRY_BYTES)?;
                    let last_key = read_def_value(last_bytes)?;
                    let last_value = read_def_value(&last_bytes[DEF_VALUE_BYTES..])?;
                    let slot = self.bytes_at_mut(current.chunk_idx, offset, MAP_ENTRY_BYTES)?;
                    write_def_value(&mut slot[..DEF_VALUE_BYTES], last_key);
                    write_def_value(&mut slot[DEF_VALUE_BYTES..], last_value);
                }
                let updated_seg = SegHeader {
                    count: seg_header.count - 1,
                    ..seg_header
                };
                self.write_seg_header(current, updated_seg);
                let updated_agg = AggHeader {
                    len: agg.len.checked_sub(1)?,
                    ..agg
                };
                self.write_agg_header(map, updated_agg);
                return Some(removed);
            }
            seg = seg_header.next;
        }
        None
    }

    /// Collects all `(key, value)` entries in segment order.
    #[must_use]
    pub fn map_entries(&self, map: ChunkHandle) -> Option<Vec<(DefValue, DefValue)>> {
        let agg = self.read_agg_header(map)?;
        let mut entries = Vec::new();
        let mut seg = agg.head;
        while let Some(current) = seg {
            let seg_header = self.read_seg_header(current)?;
            for index in 0..usize::from(seg_header.count) {
                let offset =
                    usize::from(current.offset) + SEG_HEADER_BYTES + index * MAP_ENTRY_BYTES;
                let bytes = self.bytes_at(current.chunk_idx, offset, MAP_ENTRY_BYTES)?;
                let key = read_def_value(bytes)?;
                let value = read_def_value(&bytes[DEF_VALUE_BYTES..])?;
                entries.push((key, value));
            }
            seg = seg_header.next;
        }
        if entries.len() != usize::try_from(agg.len).ok()? {
            return None;
        }
        Some(entries)
    }

    /// Charges `bytes` of temporary native memory (`Vec`, `String`, stream buffers) against this
    /// script's arena memory limit before the allocation grows.
    pub fn charge_native(&mut self, bytes: usize) -> Result<(), ScriptError> {
        let limit = self.limit_bytes();
        let next = self
            .used_bytes
            .checked_add(bytes)
            .ok_or(ScriptError::MemoryLimitExceeded {
                requested: bytes,
                limit,
                used: self.used_bytes,
            })?;
        if next > limit {
            return Err(ScriptError::MemoryLimitExceeded {
                requested: bytes,
                limit,
                used: self.used_bytes,
            });
        }
        self.used_bytes = next;
        Ok(())
    }

    /// Allocates a closure record (`func_idx` + captured [`DefValue`]s) in the arena.
    pub fn alloc_function(
        &mut self,
        func_idx: u32,
        captures: &[DefValue],
    ) -> Result<DefValue, ScriptError> {
        if captures.len() > SCRIPT_ARENA_MAX_CAPTURES {
            return Err(ScriptError::MemoryLimitExceeded {
                requested: CLOSURE_HEADER_BYTES + captures.len() * DEF_VALUE_BYTES,
                limit: self.limit_bytes(),
                used: self.used_bytes,
            });
        }
        let total_bytes = CLOSURE_HEADER_BYTES + captures.len() * DEF_VALUE_BYTES;
        let handle = self.bump_alloc(total_bytes)?;
        let chunk = &mut self.chunks[handle.chunk_idx as usize];
        let start = handle.offset as usize;
        chunk[start..start + 4].copy_from_slice(&func_idx.to_le_bytes());
        chunk[start + 4..start + 8].copy_from_slice(&(captures.len() as u32).to_le_bytes());
        for (i, cap) in captures.iter().enumerate() {
            let slot = start + CLOSURE_HEADER_BYTES + i * DEF_VALUE_BYTES;
            write_def_value(&mut chunk[slot..slot + DEF_VALUE_BYTES], *cap);
        }
        Ok(DefValue::from_function(handle))
    }

    /// Reads `(func_idx, captures)` for a closure handle allocated in this arena.
    #[must_use]
    pub fn get_function(&self, handle: ChunkHandle) -> Option<(u32, Vec<DefValue>)> {
        let chunk = self.chunks.get(handle.chunk_idx as usize)?;
        let start = handle.offset as usize;
        let header_end = start.checked_add(CLOSURE_HEADER_BYTES)?;
        if header_end > chunk.len() {
            return None;
        }
        let func_idx = u32::from_le_bytes(chunk[start..start + 4].try_into().ok()?);
        let count = u32::from_le_bytes(chunk[start + 4..start + 8].try_into().ok()?) as usize;
        let body_end = header_end.checked_add(count.checked_mul(DEF_VALUE_BYTES)?)?;
        if body_end > chunk.len() {
            return None;
        }
        let mut captures = Vec::with_capacity(count);
        for i in 0..count {
            let slot = header_end + i * DEF_VALUE_BYTES;
            captures.push(read_def_value(&chunk[slot..slot + DEF_VALUE_BYTES])?);
        }
        Some((func_idx, captures))
    }

    /// Checks that `value` can be walked by a recursive function: it does not contain itself,
    /// is not nested deeper than [`MAX_VALUE_DEPTH`], and does not unfold (values that are
    /// shared count each time) to more than [`MAX_VALUE_COST`]. A script can build all three
    /// with a few operations, and the walk would overflow the stack or never end.
    pub fn check_walkable(&self, value: DefValue) -> Result<(), ScriptError> {
        enum Items {
            List(ChunkHandle, u32, u32),
            Map(std::vec::IntoIter<(DefValue, DefValue)>, Option<DefValue>),
        }
        fn next_item(arena: &ScriptArena, items: &mut Items) -> Option<DefValue> {
            match items {
                Items::List(handle, index, len) => {
                    let item = (*index < *len).then(|| arena.list_get(*handle, *index))?;
                    *index += 1;
                    item
                }
                Items::Map(entries, waiting) => waiting.take().or_else(|| {
                    let (key, value) = entries.next()?;
                    *waiting = Some(value);
                    Some(key)
                }),
            }
        }

        // The containers above the current value, outermost first.
        let mut path: Vec<(ChunkHandle, Items)> = Vec::new();
        let mut cost = 0usize;
        let mut current = Some(value);
        loop {
            if let Some(value) = current.take() {
                cost += 1;
                match (value.tag(), value.as_chunk_ref()) {
                    (ValueTag::Function, _) => {
                        return Err(ScriptError::IllegalArgumentMessage(
                            "cannot return or export a function value".to_owned(),
                        ));
                    }
                    (ValueTag::Object, _)
                        if matches!(self.native(value), Some(crate::vm::ext::Native::Char(_))) =>
                    {
                        return Err(ScriptError::IllegalArgumentMessage(
                            "cannot write xcontent for unknown value of type class java.lang.Character"
                                .to_owned(),
                        ));
                    }
                    (ValueTag::Str, Some(handle)) => {
                        cost += self.str_byte_len(handle).unwrap_or(0) / DEF_VALUE_BYTES;
                    }
                    (tag @ (ValueTag::List | ValueTag::Map), Some(handle)) => {
                        if path.iter().any(|(above, _)| *above == handle) {
                            return Err(ScriptError::IllegalArgumentMessage(
                                SELF_REFERENCE_MESSAGE.to_owned(),
                            ));
                        }
                        if path.len() >= MAX_VALUE_DEPTH {
                            return Err(ScriptError::IllegalArgumentMessage(format!(
                                "the value of the script is nested deeper than [{MAX_VALUE_DEPTH}] levels"
                            )));
                        }
                        let items = if tag == ValueTag::List {
                            Items::List(handle, 0, self.list_len(handle).unwrap_or(0))
                        } else {
                            let entries = self.map_entries(handle).unwrap_or_default();
                            Items::Map(entries.into_iter(), None)
                        };
                        path.push((handle, items));
                    }
                    _ => {}
                }
                if cost > MAX_VALUE_COST {
                    return Err(ScriptError::IllegalArgumentMessage(
                        "the value of the script is too large".to_owned(),
                    ));
                }
            }
            let Some((_, items)) = path.last_mut() else {
                return Ok(());
            };
            current = next_item(self, items);
            if current.is_none() {
                path.pop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_brings_back_the_values_a_script_changed() {
        let mut arena = ScriptArena::default();
        let map = arena.alloc_map().expect("map");
        let handle = map.as_chunk_ref().expect("handle");
        let key = arena.alloc_str("a").expect("key");
        arena
            .map_insert(handle, key, DefValue::from_i64(1))
            .expect("insert");
        let image = arena.image(4096).expect("image");
        for _ in 0..3 {
            arena.restore(&image).expect("restore");
            assert_eq!(arena.map_len(handle), Some(1));
            let other = arena.alloc_str("b").expect("key");
            arena
                .map_insert(handle, other, DefValue::from_i64(2))
                .expect("insert");
            assert_eq!(arena.map_len(handle), Some(2));
        }
        assert!(arena.image(8).is_none());
    }

    #[test]
    fn values_that_cannot_be_walked_are_refused() {
        let handle = |v: DefValue| v.as_chunk_ref().expect("container");
        let reason = |arena: &ScriptArena, v| arena.check_walkable(v).map_err(|e| e.to_string());
        let mut arena = ScriptArena::with_default_limits();

        // Shared values are fine, a value inside itself is not, at any distance.
        let shared = arena.alloc_list().expect("list");
        let map = arena.alloc_map().expect("map");
        for name in ["a", "b"] {
            let key = arena.alloc_str(name).expect("key");
            arena.map_insert(handle(map), key, shared).expect("insert");
        }
        assert_eq!(reason(&arena, map), Ok(()));
        arena.list_push(handle(shared), map).expect("push");
        for value in [map, shared] {
            let text = reason(&arena, value).expect_err("contains itself");
            assert!(text.contains(SELF_REFERENCE_MESSAGE), "{text}");
        }

        // Every list holds the one before it.
        let mut chain = arena.alloc_list().expect("list");
        for _ in 1..MAX_VALUE_DEPTH {
            let outer = arena.alloc_list().expect("list");
            arena.list_push(handle(outer), chain).expect("push");
            chain = outer;
        }
        assert_eq!(reason(&arena, chain), Ok(()));
        let outer = arena.alloc_list().expect("list");
        arena.list_push(handle(outer), chain).expect("push");
        assert!(reason(&arena, outer).is_err(), "one level too deep");

        // Every list holds the one before it twice: 40 lists unfold to 2^40 values.
        let mut double = arena.alloc_list().expect("list");
        for _ in 0..40 {
            let outer = arena.alloc_list().expect("list");
            arena.list_push(handle(outer), double).expect("push");
            arena.list_push(handle(outer), double).expect("push");
            double = outer;
        }
        if !cfg!(miri) {
            assert!(reason(&arena, double).is_err(), "too large");
        }
    }

    #[test]
    fn layout_constants_are_consistent() {
        assert_eq!(SCRIPT_ARENA_CHUNK_BYTES, 65_536);
        assert_eq!(SCRIPT_ARENA_MAX_CHUNKS, 256);
        assert_eq!(SCRIPT_ARENA_DEFAULT_BYTES, 16 * 1024 * 1024);
        assert_eq!(SCRIPT_ARENA_MAX_STRING_BYTES, 65_531);
        assert_eq!(LIST_MAX_SEG_CAP, 4095);
        assert_eq!(MAP_MAX_SEG_CAP, 2047);
    }

    #[test]
    fn large_strings_are_opt_in_and_counted_against_limit() {
        let big = "a".repeat(350_000);
        let mut default_arena = ScriptArena::with_default_limits();
        assert_eq!(
            default_arena.alloc_str(&big),
            Err(ScriptError::StringTooLong)
        );

        let mut arena = ScriptArena::new(8)
            .expect("8-chunk arena")
            .with_large_strings();
        let dv = arena.alloc_str(&big).expect("fits in 512 KiB arena");
        let handle = dv.as_chunk_ref().expect("handle");
        assert_eq!(arena.get_str(handle), Some(big.as_str()));
        assert_eq!(arena.str_byte_len(handle), Some(350_000));
        assert_eq!(arena.str_is_ascii(handle), Some(true));
        assert!(arena.used_bytes() >= 350_000 + LARGE_STRING_HEADER_BYTES);
        assert!(matches!(
            arena.alloc_str(&big),
            Err(ScriptError::MemoryLimitExceeded { .. })
        ));
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert!(arena.alloc_str(&big).is_ok());
    }

    #[test]
    fn invalid_max_chunks_is_rejected() {
        assert!(matches!(
            ScriptArena::new(0),
            Err(ScriptError::IllegalArgument)
        ));
        assert!(matches!(
            ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS + 1),
            Err(ScriptError::IllegalArgument)
        ));
        assert!(ScriptArena::new(1).is_ok());
        assert!(ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS).is_ok());
    }

    #[test]
    fn def_value_slice_codec_round_trips() {
        let value = DefValue::from_i64(-42);
        let mut slot = [0_u8; DEF_VALUE_BYTES];
        write_def_value(&mut slot, value);
        assert_eq!(read_def_value(&slot), Some(value));
        assert_eq!(read_def_value(&slot[..15]), None);
    }
}
