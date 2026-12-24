//! Per-document `bumpalo` arena last-key-wins deduplication and lossless number types.
//!
//! Models an immutable-after-build, zero-`Drop` document tree backed by a reusable
//! per-worker `bumpalo::Bump` arena (`64 KiB` initial slab) and a depth-indexed pool
//! of `hashbrown::HashTable<usize>` instances, matching OpenSearch/Jackson last-key-wins
//! field semantics at every nesting depth.

use std::fmt;
use std::hash::BuildHasher;
use std::ops::Range;

use bumpalo::{Bump, collections::Vec as BumpVec};
use hashbrown::{DefaultHashBuilder, HashTable};

use super::{SMALL_OBJECT_LINEAR_LIMIT, SOURCE_CODEC_RAW_UTF8};

const DEFAULT_ARENA_CAPACITY_BYTES: usize = 64 * 1024;
const DEFAULT_TABLE_POOL_DEPTH: usize = 8;
const DEFAULT_STR_BUF_CAPACITY: usize = 128;

/// Lossless JSON number preserving the exact validated lexical slice from the input buffer.
///
/// Captures `u64::MAX`, `i64::MIN`, and arbitrary-precision decimal literals verbatim without
/// intermediate `f64` conversion or precision loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArenaNumber<'a> {
    raw: &'a str,
}

impl<'a> ArenaNumber<'a> {
    /// Wraps a JSON-validated lexical number slice.
    #[inline]
    pub const fn new(raw: &'a str) -> Self {
        Self { raw }
    }

    /// Returns the exact lexical JSON number slice.
    #[inline]
    pub const fn as_raw_str(&self) -> &'a str {
        self.raw
    }

    /// Interprets the number as an exact `u64` if representable without loss.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        self.raw.parse::<u64>().ok()
    }

    /// Interprets the number as an exact `i64` if representable without loss.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        self.raw.parse::<i64>().ok()
    }

    /// Interprets the number as a finite IEEE-754 `f64`.
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        self.raw.parse::<f64>().ok().filter(|v| v.is_finite())
    }

    /// Returns `true` if the lexical representation contains a fraction or exponent.
    #[inline]
    pub fn is_float(&self) -> bool {
        self.raw
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'.' | b'e' | b'E'))
    }

    /// Returns `true` if the lexical representation begins with `-`.
    #[inline]
    pub fn is_negative(&self) -> bool {
        self.raw.starts_with('-')
    }

    /// Converts this lexical slice into a [`sonic_rs::RawNumber`].
    pub fn to_raw_number(&self) -> Result<sonic_rs::RawNumber, sonic_rs::Error> {
        sonic_rs::from_str(self.raw)
    }
}

impl fmt::Display for ArenaNumber<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.raw)
    }
}

/// Arena-allocated JSON value with zero `Drop` overhead (`Bump::reset` safe).
#[derive(Debug, PartialEq)]
pub enum ArenaValue<'a> {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Lossless lexical JSON number.
    Number(ArenaNumber<'a>),
    /// Borrowed zero-copy `&'a str` when unescaped, or arena-copied when unescaping was required.
    Str(&'a str),
    /// Arena-backed array of values.
    Array(BumpVec<'a, ArenaValue<'a>>),
    /// Deduplicated object obeying OpenSearch/Jackson last-key-wins semantics.
    Object(DedupObject<'a>),
}

impl<'a> ArenaValue<'a> {
    /// Returns `true` if this value is JSON `null`.
    #[inline]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the inner boolean if this value is [`Self::Bool`].
    #[inline]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the inner number if this value is [`Self::Number`].
    #[inline]
    pub const fn as_number(&self) -> Option<ArenaNumber<'a>> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns the inner string slice if this value is [`Self::Str`].
    #[inline]
    pub const fn as_str(&self) -> Option<&'a str> {
        match self {
            Self::Str(s) => Some(*s),
            _ => None,
        }
    }

    /// The text of a scalar as it was written; `None` for `null`, arrays and objects.
    #[inline]
    pub fn scalar_text(&self) -> Option<&'a str> {
        match self {
            Self::Str(s) => Some(*s),
            Self::Number(n) => Some(n.as_raw_str()),
            Self::Bool(true) => Some("true"),
            Self::Bool(false) => Some("false"),
            _ => None,
        }
    }

    /// Returns a slice of array elements if this value is [`Self::Array`].
    #[inline]
    pub fn as_array(&self) -> Option<&[ArenaValue<'a>]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns a reference to the object if this value is [`Self::Object`].
    #[inline]
    pub const fn as_object(&self) -> Option<&DedupObject<'a>> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }
}

/// Single surviving `(key, value)` entry inside a [`DedupObject`].
#[derive(Debug, PartialEq)]
pub struct DedupField<'a> {
    /// Unescaped field key name.
    pub key: &'a str,
    /// Winning value after last-key-wins deduplication.
    pub value: ArenaValue<'a>,
}

/// Deduplicated JSON object preserving insertion order of surviving keys and replacing
/// duplicate keys in place (last-key-wins, without merging nested objects).
#[derive(Debug, PartialEq)]
pub struct DedupObject<'a> {
    /// Ordered surviving fields after last-key-wins deduplication.
    pub fields: BumpVec<'a, DedupField<'a>>,
}

impl<'a> DedupObject<'a> {
    /// Looks up a field value by exact key name.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&ArenaValue<'a>> {
        self.fields
            .iter()
            .find_map(|field| (field.key == key).then_some(&field.value))
    }

    /// Returns the number of surviving deduplicated fields.
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` if this object has no fields.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Iterates over surviving fields in insertion order.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, DedupField<'a>> {
        self.fields.iter()
    }

    /// Returns the surviving fields as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[DedupField<'a>] {
        self.fields.as_slice()
    }
}

/// `_source` persistence eligibility result for a parsed document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceCodecPath<'a> {
    /// Valid UTF-8 document with zero duplicate keys at any depth; eligible for raw `0x01`
    /// storage without JSON re-serialization.
    RawUtf8ZeroReencode {
        /// Codec byte written to WAL and stored fields (`0x01`).
        codec: u8,
        /// Zero-copy slice into the original UTF-8 JSON payload.
        bytes: &'a [u8],
    },
    /// At least one duplicate key was overwritten (`last-key-wins`); caller must re-encode
    /// canonical deduplicated JSON from [`ParsedDocument::root`].
    ReencodeRequired {
        /// Total duplicate key overwrites performed across root and nested objects.
        duplicate_overrides: u32,
    },
}

/// Result of parsing and deduplicating a single JSON object document inside a [`DocArenaPool`].
#[derive(Debug)]
pub struct ParsedDocument<'a> {
    /// Deduplicated root JSON object.
    pub root: DedupObject<'a>,
    /// `0x01` raw UTF-8 fast-path eligibility.
    pub codec_path: SourceCodecPath<'a>,
    /// Exact byte range of the root object (`{...}`) within the input buffer.
    pub source_range: Range<usize>,
    /// Total field occurrences scanned before deduplication.
    pub raw_field_count: u64,
    /// Total surviving fields after deduplication across root and nested objects.
    pub dedup_field_count: u64,
    /// Number of duplicate key overwrites across root and nested objects.
    pub duplicate_overrides: u32,
}

/// Reusable per-worker scratch pool for per-document arena deduplication.
///
/// Reuses a `64 KiB` `bumpalo::Bump` slab, depth-indexed `hashbrown::HashTable<usize>`
/// tables, and an unescape scratch buffer across documents for O(1) reset and zero
/// steady-state heap allocations.
pub struct DocArenaPool {
    arena: Bump,
    tables: Vec<HashTable<usize>>,
    hash_builder: DefaultHashBuilder,
    str_buf: Vec<u8>,
}

impl Default for DocArenaPool {
    fn default() -> Self {
        Self::new()
    }
}

impl DocArenaPool {
    /// Creates a new arena pool with a `64 KiB` initial bump slab.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_ARENA_CAPACITY_BYTES)
    }

    /// Creates a new arena pool with a custom initial bump slab size in bytes.
    #[must_use]
    pub fn with_capacity(arena_bytes: usize) -> Self {
        Self {
            arena: Bump::with_capacity(arena_bytes),
            tables: Vec::with_capacity(DEFAULT_TABLE_POOL_DEPTH),
            hash_builder: DefaultHashBuilder::default(),
            str_buf: Vec::with_capacity(DEFAULT_STR_BUF_CAPACITY),
        }
    }

    /// Returns the number of bytes currently allocated inside the arena slab.
    #[inline]
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    /// Resets the arena and pooled scratch buffers in O(1) steady-state time.
    #[inline]
    pub(crate) fn reset_and_begin(&mut self) -> DocScratch<'_> {
        self.arena.reset();
        for table in &mut self.tables {
            if !table.is_empty() {
                table.clear();
            }
        }
        self.str_buf.clear();
        DocScratch {
            arena: &self.arena,
            tables: &mut self.tables,
            hash_builder: &self.hash_builder,
            str_buf: &mut self.str_buf,
            duplicate_overrides: 0,
            raw_fields: 0,
            dedup_fields: 0,
        }
    }
}

/// Active per-document scratch state borrowed from [`DocArenaPool`].
pub(crate) struct DocScratch<'pool> {
    pub(crate) arena: &'pool Bump,
    tables: &'pool mut Vec<HashTable<usize>>,
    hash_builder: &'pool DefaultHashBuilder,
    pub(crate) str_buf: &'pool mut Vec<u8>,
    pub(crate) duplicate_overrides: u32,
    pub(crate) raw_fields: u64,
    pub(crate) dedup_fields: u64,
}

impl<'pool> DocScratch<'pool> {
    /// Inserts or overwrites `(key, value)` inside `fields` at nesting `depth` (`>= 1`)
    /// using OpenSearch/Jackson last-key-wins semantics.
    ///
    /// Uses a linear scan while `fields.len() < SMALL_OBJECT_LINEAR_LIMIT` and upgrades
    /// transparently to a pooled `hashbrown::HashTable<usize>` once more than 16 fields
    /// are inserted into an object.
    /// Returns `true` if `key` already existed and its value was overwritten.
    #[inline]
    pub(crate) fn upsert_field(
        &mut self,
        depth: usize,
        fields: &mut BumpVec<'pool, DedupField<'pool>>,
        key: &'pool str,
        value: ArenaValue<'pool>,
    ) -> bool {
        self.raw_fields += 1;

        if fields.len() < SMALL_OBJECT_LINEAR_LIMIT {
            if let Some(existing_idx) = fields.iter().position(|field| field.key == key) {
                fields[existing_idx].value = value;
                self.duplicate_overrides = self.duplicate_overrides.saturating_add(1);
                return true;
            }
            fields.push(DedupField { key, value });
            self.dedup_fields += 1;
            return false;
        }

        self.upsert_large(depth, fields, key, value)
    }

    /// Clears the depth-indexed hash table (if active) once an object finishes parsing.
    #[inline]
    pub(crate) fn finish_object(&mut self, depth: usize) {
        let slot = depth.saturating_sub(1);
        if let Some(table) = self.tables.get_mut(slot)
            && !table.is_empty()
        {
            table.clear();
        }
    }

    /// Finalizes [`SourceCodecPath`] and [`ParsedDocument`] for the completed root object.
    #[inline]
    pub(crate) fn into_doc(
        self,
        root: DedupObject<'pool>,
        raw_bytes: &'pool [u8],
        source_range: Range<usize>,
    ) -> ParsedDocument<'pool> {
        let codec_path = if self.duplicate_overrides == 0 {
            SourceCodecPath::RawUtf8ZeroReencode {
                codec: SOURCE_CODEC_RAW_UTF8,
                bytes: raw_bytes,
            }
        } else {
            SourceCodecPath::ReencodeRequired {
                duplicate_overrides: self.duplicate_overrides,
            }
        };
        ParsedDocument {
            root,
            codec_path,
            source_range,
            raw_field_count: self.raw_fields,
            dedup_field_count: self.dedup_fields,
            duplicate_overrides: self.duplicate_overrides,
        }
    }

    #[cold]
    #[inline(never)]
    fn upsert_large(
        &mut self,
        depth: usize,
        fields: &mut BumpVec<'pool, DedupField<'pool>>,
        key: &'pool str,
        value: ArenaValue<'pool>,
    ) -> bool {
        let slot = depth.saturating_sub(1);
        if self.tables.len() <= slot {
            self.tables.resize_with(slot + 1, HashTable::new);
        }
        let table = &mut self.tables[slot];
        let hash_builder = self.hash_builder;

        if table.is_empty() {
            table.reserve(fields.len().saturating_mul(2), |&idx| {
                hash_builder.hash_one(fields[idx].key)
            });
            for (idx, existing) in fields.iter().enumerate() {
                let hash = hash_builder.hash_one(existing.key);
                table.insert_unique(hash, idx, |&i| hash_builder.hash_one(fields[i].key));
            }
        }

        let key_hash = hash_builder.hash_one(key);
        if let Some(&existing_idx) = table.find(key_hash, |&idx| fields[idx].key == key) {
            fields[existing_idx].value = value;
            self.duplicate_overrides = self.duplicate_overrides.saturating_add(1);
            return true;
        }

        let new_idx = fields.len();
        fields.push(DedupField { key, value });
        self.dedup_fields += 1;
        table.insert_unique(key_hash, new_idx, |&i| hash_builder.hash_one(fields[i].key));
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_number_preserves_exact_boundaries() {
        let max_u64 = ArenaNumber::new("18446744073709551615");
        assert_eq!(max_u64.as_u64(), Some(u64::MAX));
        assert_eq!(max_u64.as_i64(), None);
        assert!(!max_u64.is_float());
        assert!(!max_u64.is_negative());
        assert_eq!(
            max_u64.to_raw_number().expect("RawNumber").as_str(),
            "18446744073709551615"
        );

        let min_i64 = ArenaNumber::new("-9223372036854775808");
        assert_eq!(min_i64.as_i64(), Some(i64::MIN));
        assert_eq!(min_i64.as_u64(), None);
        assert!(min_i64.is_negative());
        assert!(!min_i64.is_float());

        let precise = ArenaNumber::new("3.141592653589793238462643383279");
        assert_eq!(precise.as_raw_str(), "3.141592653589793238462643383279");
        assert!(precise.is_float());
        assert_eq!(precise.as_u64(), None);
        assert_eq!(precise.as_i64(), None);
        assert_eq!(
            precise.to_raw_number().expect("RawNumber").as_str(),
            "3.141592653589793238462643383279"
        );
    }

    #[test]
    fn upsert_field_upgrades_cleanly_at_threshold() {
        let mut pool = DocArenaPool::new();
        let mut scratch = pool.reset_and_begin();
        let mut fields = BumpVec::new_in(scratch.arena);

        // Insert exactly 16 fields (stays on linear path) and overwrite one.
        for i in 0..SMALL_OBJECT_LINEAR_LIMIT {
            let key = scratch.arena.alloc_str(&format!("k{i}"));
            scratch.upsert_field(1, &mut fields, key, ArenaValue::Bool(false));
        }
        assert!(scratch.tables.is_empty());
        scratch.upsert_field(1, &mut fields, "k0", ArenaValue::Bool(true));
        // Duplicate at len == 16 upgrades to HashTable seamlessly.
        assert_eq!(scratch.tables.len(), 1);
        assert_eq!(scratch.duplicate_overrides, 1);
        assert_eq!(fields.len(), SMALL_OBJECT_LINEAR_LIMIT);
        assert_eq!(fields[0].value, ArenaValue::Bool(true));

        // Insert 17th+ unique keys and overwrite an early key.
        scratch.upsert_field(1, &mut fields, "k16", ArenaValue::Null);
        scratch.upsert_field(1, &mut fields, "k15", ArenaValue::Str("updated"));
        assert_eq!(fields.len(), SMALL_OBJECT_LINEAR_LIMIT + 1);
        assert_eq!(scratch.duplicate_overrides, 2);
        assert_eq!(fields[15].value, ArenaValue::Str("updated"));

        scratch.finish_object(1);
        assert!(scratch.tables[0].is_empty());
    }
}
