//! Segment-level index sorting (`index.sort.field` / `index.sort.order` / `index.sort.missing`),
//! Block-Join-aware flush permutation, k-way sorted merge ordering, and early-termination helpers
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, BinaryHeap};
use std::fmt;

use quorix_common::{BitsetView, FixedBitset, ParentBitset, QuorixError, QuorixResult};

use crate::qseg::IndexSortField as ProtoIndexSortField;

mod keys;

pub use keys::{IndexSortMode, IndexSortPlan, sort_keys_from_qseg};

/// Binary encoding tag for [`IndexSortOrder::Asc`].
const ORDER_ASC_TAG: u8 = 0;
/// Binary encoding tag for [`IndexSortOrder::Desc`].
const ORDER_DESC_TAG: u8 = 1;

/// Binary encoding tag for [`IndexSortMissing::First`].
const MISSING_FIRST_TAG: u8 = 0;
/// Binary encoding tag for [`IndexSortMissing::Last`].
const MISSING_LAST_TAG: u8 = 1;

/// Sort direction for a single [`IndexSortField`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexSortOrder {
    /// Ascending order (`a < b`).
    Asc = ORDER_ASC_TAG,
    /// Descending order (`a > b`).
    Desc = ORDER_DESC_TAG,
}

impl IndexSortOrder {
    /// Returns `true` when sorting descending.
    #[must_use]
    #[inline]
    pub const fn is_descending(self) -> bool {
        matches!(self, Self::Desc)
    }

    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte.
    pub fn try_from_u8(raw: u8) -> QuorixResult<Self> {
        match raw {
            ORDER_ASC_TAG => Ok(Self::Asc),
            ORDER_DESC_TAG => Ok(Self::Desc),
            _ => Err(QuorixError::StorageCorruption {
                reason: format!("invalid IndexSortOrder discriminant {raw}"),
                caused_by: None,
            }),
        }
    }
}

impl fmt::Display for IndexSortOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asc => f.write_str("asc"),
            Self::Desc => f.write_str("desc"),
        }
    }
}

/// Placement policy for missing (null) sort values within an [`IndexSortField`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexSortMissing {
    /// Missing values sort before all non-missing values.
    First = MISSING_FIRST_TAG,
    /// Missing values sort after all non-missing values.
    Last = MISSING_LAST_TAG,
}

impl IndexSortMissing {
    /// Returns `true` when missing values sort last.
    #[must_use]
    #[inline]
    pub const fn is_last(self) -> bool {
        matches!(self, Self::Last)
    }

    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte.
    pub fn try_from_u8(raw: u8) -> QuorixResult<Self> {
        match raw {
            MISSING_FIRST_TAG => Ok(Self::First),
            MISSING_LAST_TAG => Ok(Self::Last),
            _ => Err(QuorixError::StorageCorruption {
                reason: format!("invalid IndexSortMissing discriminant {raw}"),
                caused_by: None,
            }),
        }
    }
}

impl fmt::Display for IndexSortMissing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::First => f.write_str("_first"),
            Self::Last => f.write_str("_last"),
        }
    }
}

/// Domain definition for a single segment index sort field (`index.sort.field`,
/// `index.sort.order`, `index.sort.missing`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IndexSortField {
    /// Field name governing segment document ordering.
    pub field_name: String,
    /// Sort direction (`Asc` / `Desc`).
    pub order: IndexSortOrder,
    /// Missing-value placement (`First` / `Last`).
    pub missing: IndexSortMissing,
}

impl IndexSortField {
    /// Constructs a new [`IndexSortField`].
    #[must_use]
    pub fn new(
        field_name: impl Into<String>,
        order: IndexSortOrder,
        missing: IndexSortMissing,
    ) -> Self {
        Self {
            field_name: field_name.into(),
            order,
            missing,
        }
    }

    /// Convenience constructor for ascending order with `_last` missing placement.
    #[must_use]
    pub fn asc(field_name: impl Into<String>) -> Self {
        Self::new(field_name, IndexSortOrder::Asc, IndexSortMissing::Last)
    }

    /// Convenience constructor for descending order with `_last` missing placement.
    #[must_use]
    pub fn desc(field_name: impl Into<String>) -> Self {
        Self::new(field_name, IndexSortOrder::Desc, IndexSortMissing::Last)
    }

    /// Overrides the missing-value placement policy.
    #[must_use]
    pub const fn with_missing(mut self, missing: IndexSortMissing) -> Self {
        self.missing = missing;
        self
    }

    /// Converts this domain field into the `.qseg` footer Protobuf representation.
    #[must_use]
    pub fn to_proto(&self) -> ProtoIndexSortField {
        ProtoIndexSortField {
            field_name: self.field_name.clone(),
            descending: self.order.is_descending(),
            missing_last: self.missing.is_last(),
        }
    }

    /// Converts from the `.qseg` footer Protobuf representation.
    #[must_use]
    pub fn from_proto(proto: &ProtoIndexSortField) -> Self {
        Self {
            field_name: proto.field_name.clone(),
            order: if proto.descending {
                IndexSortOrder::Desc
            } else {
                IndexSortOrder::Asc
            },
            missing: if proto.missing_last {
                IndexSortMissing::Last
            } else {
                IndexSortMissing::First
            },
        }
    }
}

impl From<&ProtoIndexSortField> for IndexSortField {
    fn from(proto: &ProtoIndexSortField) -> Self {
        Self::from_proto(proto)
    }
}

impl From<&IndexSortField> for ProtoIndexSortField {
    fn from(field: &IndexSortField) -> Self {
        field.to_proto()
    }
}

/// Ordered multi-field specification defining a segment's persisted physical sort order
///.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct IndexSortSpec {
    fields: Vec<IndexSortField>,
}

impl IndexSortSpec {
    /// Constructs a validated [`IndexSortSpec`].
    ///
    /// Rejects empty field names and duplicate field names.
    pub fn new(fields: Vec<IndexSortField>) -> QuorixResult<Self> {
        let spec = Self { fields };
        spec.validate()?;
        Ok(spec)
    }

    /// Returns an empty (unsorted) [`IndexSortSpec`].
    #[must_use]
    pub const fn empty() -> Self {
        Self { fields: Vec::new() }
    }

    /// Returns `true` if no sort fields are configured.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Returns the number of configured sort fields.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns the ordered slice of sort fields.
    #[must_use]
    #[inline]
    pub fn fields(&self) -> &[IndexSortField] {
        &self.fields
    }

    /// Validates that all field names are non-empty and unique.
    pub fn validate(&self) -> QuorixResult<()> {
        let mut seen = BTreeSet::new();
        for field in &self.fields {
            if field.field_name.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "IndexSortField field_name must not be empty".to_owned(),
                });
            }
            if !seen.insert(field.field_name.as_str()) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("duplicate field '{}' in IndexSortSpec", field.field_name),
                });
            }
        }
        Ok(())
    }

    /// Returns `true` when `query_sort` is a non-empty prefix matching this segment's exact
    /// physical sort order (field name, direction, and missing-value placement).
    ///
    /// Used to trigger early termination after `from + size` live documents.
    #[must_use]
    pub fn is_prefix_compatible(&self, query_sort: &[IndexSortField]) -> bool {
        if query_sort.is_empty() || query_sort.len() > self.fields.len() {
            return false;
        }
        self.fields
            .iter()
            .zip(query_sort.iter())
            .all(|(seg_f, qry_f)| seg_f == qry_f)
    }

    /// Converts this spec into the `.qseg` footer Protobuf vector.
    #[must_use]
    pub fn to_proto(&self) -> Vec<ProtoIndexSortField> {
        self.fields.iter().map(IndexSortField::to_proto).collect()
    }

    /// Reconstructs and validates an [`IndexSortSpec`] from footer Protobuf entries.
    pub fn from_proto(entries: &[ProtoIndexSortField]) -> QuorixResult<Self> {
        Self::new(entries.iter().map(IndexSortField::from_proto).collect())
    }

    /// Encodes this [`IndexSortSpec`] into a compact deterministic Little-Endian binary payload.
    pub fn encode_binary(&self) -> QuorixResult<Vec<u8>> {
        self.validate()?;
        let field_count =
            u16::try_from(self.fields.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "IndexSortSpec exceeds u16::MAX fields".to_owned(),
            })?;
        let mut out = Vec::with_capacity(2 + self.fields.len() * 16);
        out.extend_from_slice(&field_count.to_le_bytes());
        for field in &self.fields {
            let name_bytes = field.field_name.as_bytes();
            let name_len =
                u16::try_from(name_bytes.len()).map_err(|_| QuorixError::IllegalArgument {
                    reason: format!(
                        "IndexSortField name '{}' exceeds u16::MAX bytes",
                        field.field_name
                    ),
                })?;
            out.extend_from_slice(&name_len.to_le_bytes());
            out.push(field.order.as_u8());
            out.push(field.missing.as_u8());
            out.extend_from_slice(name_bytes);
        }
        Ok(out)
    }

    /// Decodes and validates an [`IndexSortSpec`] from its Little-Endian binary payload.
    pub fn decode_binary(bytes: &[u8]) -> QuorixResult<Self> {
        if bytes.len() < 2 {
            return Err(QuorixError::StorageCorruption {
                reason: "truncated IndexSortSpec binary header".to_owned(),
                caused_by: None,
            });
        }
        let field_count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        let mut pos = 2usize;
        let mut fields = Vec::with_capacity(field_count);
        for _ in 0..field_count {
            if pos + 4 > bytes.len() {
                return Err(QuorixError::StorageCorruption {
                    reason: "truncated IndexSortSpec field entry header".to_owned(),
                    caused_by: None,
                });
            }
            let name_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            let order = IndexSortOrder::try_from_u8(bytes[pos + 2])?;
            let missing = IndexSortMissing::try_from_u8(bytes[pos + 3])?;
            pos += 4;
            if pos + name_len > bytes.len() {
                return Err(QuorixError::StorageCorruption {
                    reason: "truncated IndexSortSpec field name bytes".to_owned(),
                    caused_by: None,
                });
            }
            let field_name = std::str::from_utf8(&bytes[pos..pos + name_len])
                .map_err(|err| QuorixError::StorageCorruption {
                    reason: format!("invalid UTF-8 in IndexSortSpec field name: {err}"),
                    caused_by: None,
                })?
                .to_owned();
            pos += name_len;
            fields.push(IndexSortField {
                field_name,
                order,
                missing,
            });
        }
        if pos != bytes.len() {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "trailing bytes in IndexSortSpec binary payload: consumed {pos}, len {}",
                    bytes.len()
                ),
                caused_by: None,
            });
        }
        Self::new(fields)
    }
}

/// Comparable sort key value used for flush-time sorting and k-way sorted segment merges.
#[derive(Debug, Clone, PartialEq)]
pub enum SortKeyValue {
    /// Missing / null value (placed according to [`IndexSortMissing`]).
    Missing,
    /// Signed 64-bit integer or epoch millisecond/nanosecond timestamp.
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// IEEE-754 `f64` compared using [`f64::total_cmp`].
    F64(f64),
    /// Lexicographically ordered keyword / raw byte sequence.
    Bytes(Vec<u8>),
}

impl SortKeyValue {
    /// Convenience constructor from a UTF-8 keyword string.
    #[must_use]
    pub fn keyword(value: impl Into<String>) -> Self {
        Self::Bytes(value.into().into_bytes())
    }

    /// Returns `true` if this value is [`Self::Missing`].
    #[must_use]
    #[inline]
    pub const fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }
}

/// Compares two non-missing [`SortKeyValue`] entries according to their variant ordering.
fn compare_present_values(a: &SortKeyValue, b: &SortKeyValue) -> Ordering {
    match (a, b) {
        (SortKeyValue::I64(x), SortKeyValue::I64(y)) => x.cmp(y),
        (SortKeyValue::U64(x), SortKeyValue::U64(y)) => x.cmp(y),
        (SortKeyValue::F64(x), SortKeyValue::F64(y)) => x.total_cmp(y),
        (SortKeyValue::Bytes(x), SortKeyValue::Bytes(y)) => x.cmp(y),
        // Deterministic fallback ordering across mixed types so sort remains a strict weak order.
        (SortKeyValue::Missing, SortKeyValue::Missing) => Ordering::Equal,
        (lhs, rhs) => sort_key_rank(lhs).cmp(&sort_key_rank(rhs)),
    }
}

#[inline]
const fn sort_key_rank(val: &SortKeyValue) -> u8 {
    match val {
        SortKeyValue::Missing => 0,
        SortKeyValue::I64(_) => 1,
        SortKeyValue::U64(_) => 2,
        SortKeyValue::F64(_) => 3,
        SortKeyValue::Bytes(_) => 4,
    }
}

/// Compares two [`SortKeyValue`] entries honoring `order` (`Asc`/`Desc`) and `missing`
/// (`First`/`Last`). Missing values always stay at the configured end regardless of direction.
#[must_use]
pub fn compare_sort_values(
    a: &SortKeyValue,
    b: &SortKeyValue,
    order: IndexSortOrder,
    missing: IndexSortMissing,
) -> Ordering {
    match (a.is_missing(), b.is_missing()) {
        (true, true) => Ordering::Equal,
        (true, false) => match missing {
            IndexSortMissing::First => Ordering::Less,
            IndexSortMissing::Last => Ordering::Greater,
        },
        (false, true) => match missing {
            IndexSortMissing::First => Ordering::Greater,
            IndexSortMissing::Last => Ordering::Less,
        },
        (false, false) => {
            let ord = compare_present_values(a, b);
            if order.is_descending() {
                ord.reverse()
            } else {
                ord
            }
        }
    }
}

/// Compares two multi-field sort key tuples against `spec`.
#[must_use]
pub fn compare_sort_key_slices(
    a: &[SortKeyValue],
    b: &[SortKeyValue],
    spec: &IndexSortSpec,
) -> Ordering {
    for (idx, field) in spec.fields().iter().enumerate() {
        let av = a.get(idx).unwrap_or(&SortKeyValue::Missing);
        let bv = b.get(idx).unwrap_or(&SortKeyValue::Missing);
        let ord = compare_sort_values(av, bv, field.order, field.missing);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Computes the stable flush-time permutation `new_to_old` (`new_to_old[new_doc] = old_doc`)
/// sorting flat documents according to `spec`.
pub fn compute_doc_sort_permutation(
    doc_keys: &[Vec<SortKeyValue>],
    spec: &IndexSortSpec,
) -> QuorixResult<Vec<u32>> {
    spec.validate()?;
    let doc_count = u32::try_from(doc_keys.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: "doc_keys length exceeds u32::MAX".to_owned(),
    })?;
    let mut order: Vec<u32> = (0..doc_count).collect();
    if spec.is_empty() || order.len() <= 1 {
        return Ok(order);
    }
    order.sort_by(|&a, &b| {
        compare_sort_key_slices(&doc_keys[a as usize], &doc_keys[b as usize], spec)
            .then_with(|| a.cmp(&b))
    });
    Ok(order)
}

/// Computes the stable flush-time permutation `new_to_old` (`new_to_old[new_doc] = old_doc`)
/// sorting contiguous Block-Join groups `[child_0..child_{m-1}, parent]` by each root parent's
/// sort key while keeping every block completely intact and contiguous.
pub fn compute_block_join_sort_permutation(
    doc_keys: &[Vec<SortKeyValue>],
    parent_bitset: &ParentBitset<'_>,
    spec: &IndexSortSpec,
) -> QuorixResult<Vec<u32>> {
    spec.validate()?;
    let doc_count = parent_bitset.len_bits();
    if doc_keys.len() != doc_count as usize {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "doc_keys len ({}) does not match parent_bitset len ({doc_count})",
                doc_keys.len()
            ),
        });
    }
    if doc_count == 0 {
        return Ok(Vec::new());
    }

    let mut blocks: Vec<(u32, u32)> = Vec::new();
    let mut cursor = 0u32;
    while cursor < doc_count {
        let Some(parent) = parent_bitset.next_set_bit(cursor) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "parent_bitset missing terminating parent bit for trailing doc range {cursor}..{doc_count}"
                ),
            });
        };
        blocks.push((cursor, parent));
        cursor = parent + 1;
    }

    if !spec.is_empty() {
        blocks.sort_by(|&(start_a, parent_a), &(start_b, parent_b)| {
            compare_sort_key_slices(
                &doc_keys[parent_a as usize],
                &doc_keys[parent_b as usize],
                spec,
            )
            .then_with(|| start_a.cmp(&start_b))
        });
    }

    let mut new_to_old = Vec::with_capacity(doc_count as usize);
    for (first_doc, parent_doc) in blocks {
        for old_doc in first_doc..=parent_doc {
            new_to_old.push(old_doc);
        }
    }
    Ok(new_to_old)
}

/// Remaps a [`ParentBitset`] through a flush permutation `new_to_old[new_doc] = old_doc`.
#[must_use]
pub fn remap_parent_bitset(parent_bitset: &ParentBitset<'_>, new_to_old: &[u32]) -> FixedBitset {
    let mut out = FixedBitset::new_empty(new_to_old.len() as u32);
    for (new_doc, &old_doc) in new_to_old.iter().enumerate() {
        if parent_bitset.is_parent(old_doc) {
            out.set(new_doc as u32);
        }
    }
    out
}

/// Entry representing a single live unit (flat doc or contiguous Block-Join block) pulled from a
/// pre-sorted input segment during k-way sorted merge.
#[derive(Debug, Clone)]
pub struct SortedMergeUnit {
    /// Index of the input segment in the merge slice.
    pub segment_idx: usize,
    /// First old `doc_id` belonging to this unit (inclusive).
    pub first_old_doc: u32,
    /// Last old `doc_id` belonging to this unit (inclusive; equals the parent for Block-Join).
    pub last_old_doc: u32,
    /// Sort key tuple of the unit (for Block-Join, the root parent's key).
    pub key: Vec<SortKeyValue>,
}

struct HeapItem<'a> {
    spec: &'a IndexSortSpec,
    unit: SortedMergeUnit,
}

impl PartialEq for HeapItem<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapItem<'_> {}

impl PartialOrd for HeapItem<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_sort_key_slices(&self.unit.key, &other.unit.key, self.spec)
            .then_with(|| self.unit.segment_idx.cmp(&other.unit.segment_idx))
            .then_with(|| self.unit.first_old_doc.cmp(&other.unit.first_old_doc))
    }
}

/// Performs an `O(N log K)` k-way sorted merge over `K` pre-sorted streams of [`SortedMergeUnit`]s
/// using a [`BinaryHeap`], producing a globally sorted sequence without full re-sorting.
///
/// Works identically for flat documents (`first_old_doc == last_old_doc`) and contiguous Block-Join
/// blocks (`[child_0..child_{m-1}, parent]`).
pub fn kway_merge_sorted_units(
    streams: Vec<Vec<SortedMergeUnit>>,
    spec: &IndexSortSpec,
) -> QuorixResult<Vec<SortedMergeUnit>> {
    spec.validate()?;
    let total_units: usize = streams.iter().map(Vec::len).sum();
    let mut iters: Vec<std::vec::IntoIter<SortedMergeUnit>> =
        streams.into_iter().map(Vec::into_iter).collect();

    let mut heap: BinaryHeap<Reverse<HeapItem<'_>>> = BinaryHeap::with_capacity(iters.len());
    for (stream_idx, iter) in iters.iter_mut().enumerate() {
        if let Some(unit) = iter.next() {
            debug_assert_eq!(unit.segment_idx, stream_idx);
            heap.push(Reverse(HeapItem { spec, unit }));
        }
    }

    let mut merged = Vec::with_capacity(total_units);
    while let Some(Reverse(item)) = heap.pop() {
        let seg_idx = item.unit.segment_idx;
        merged.push(item.unit);
        if let Some(next_unit) = iters[seg_idx].next() {
            heap.push(Reverse(HeapItem {
                spec,
                unit: next_unit,
            }));
        }
    }
    Ok(merged)
}

/// Result returned by prefix-compatible early-termination scans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EarlyTermScanResult {
    /// Segment-local live document IDs for the requested `[from .. from + size)` window.
    pub doc_ids: Vec<u32>,
    /// Number of candidate documents visited before stopping.
    pub docs_scanned: u32,
    /// `true` when the scan stopped early before reaching the end of the segment.
    pub terminated_early: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_compatibility_and_binary_round_trip() {
        let spec = IndexSortSpec::new(vec![
            IndexSortField::desc("@timestamp").with_missing(IndexSortMissing::Last),
            IndexSortField::asc("severity").with_missing(IndexSortMissing::First),
        ])
        .expect("valid spec");

        assert!(spec.is_prefix_compatible(&[IndexSortField::desc("@timestamp")]));
        assert!(spec.is_prefix_compatible(&[
            IndexSortField::desc("@timestamp"),
            IndexSortField::asc("severity").with_missing(IndexSortMissing::First),
        ]));
        assert!(!spec.is_prefix_compatible(&[]));
        assert!(!spec.is_prefix_compatible(&[IndexSortField::asc("@timestamp")]));
        assert!(!spec.is_prefix_compatible(&[
            IndexSortField::desc("@timestamp").with_missing(IndexSortMissing::First)
        ]));
        assert!(!spec.is_prefix_compatible(&[IndexSortField::asc("severity")]));
        assert!(!spec.is_prefix_compatible(&[
            IndexSortField::desc("@timestamp"),
            IndexSortField::asc("severity").with_missing(IndexSortMissing::First),
            IndexSortField::asc("extra"),
        ]));

        let encoded = spec.encode_binary().expect("encode");
        let decoded = IndexSortSpec::decode_binary(&encoded).expect("decode");
        assert_eq!(decoded, spec);

        let proto = spec.to_proto();
        assert_eq!(IndexSortSpec::from_proto(&proto).expect("from_proto"), spec);
    }

    #[test]
    fn missing_placement_is_independent_of_sort_direction() {
        assert_eq!(
            compare_sort_values(
                &SortKeyValue::Missing,
                &SortKeyValue::I64(10),
                IndexSortOrder::Desc,
                IndexSortMissing::Last
            ),
            Ordering::Greater
        );
        assert_eq!(
            compare_sort_values(
                &SortKeyValue::Missing,
                &SortKeyValue::I64(10),
                IndexSortOrder::Desc,
                IndexSortMissing::First
            ),
            Ordering::Less
        );
        assert_eq!(
            compare_sort_values(
                &SortKeyValue::I64(20),
                &SortKeyValue::I64(10),
                IndexSortOrder::Desc,
                IndexSortMissing::Last
            ),
            Ordering::Less
        );
    }
}
