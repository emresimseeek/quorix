//! Splits the documents of a scroll or point in time search into `max` disjoint slices that can be
//! read in parallel (`slice: { id, max, field }`). A document belongs to the same slice as in
//! OpenSearch, so clients can move between both without reading a document twice.

use quorix_common::{
    QuorixResult, SecurityContext, bit_mixer_mix64, double_to_sortable_long, murmurhash3_x86_32,
};
use quorix_index::{ColumnKind, SegmentReader};

use crate::batch::SelectionMask;
use crate::dsl::SliceQuery;

/// Seed OpenSearch hashes `_id` terms with.
const ID_HASH_SEED: u32 = 7919;

impl SliceQuery {
    fn contains(&self, value: i64) -> bool {
        value.rem_euclid(i64::from(self.max)) == i64::from(self.id)
    }

    fn contains_id(&self, id: &str, term: &mut Vec<u8>) -> bool {
        encode_id_term(id, term);
        self.contains(i64::from(murmurhash3_x86_32(term, ID_HASH_SEED)))
    }

    /// `value` is the number as OpenSearch stores it in doc values.
    fn contains_number(&self, value: i64) -> bool {
        self.contains(i64::from(bit_mixer_mix64(value) as i32))
    }
}

/// Selects the documents of `active_mask` that belong to the slice.
pub(crate) fn eval_slice_window(
    q: &SliceQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    if let Some(shards) = &q.shards {
        return eval_shard_window(shards, base_doc, active_mask, out_mask, segment);
    }
    if q.field == "_id"
        && let Some(layout) = &q.layout
        && layout.shards.len() > 1
    {
        return eval_sharded_id_window(q, layout, base_doc, active_mask, out_mask, segment);
    }
    if q.field == "_id" {
        let mut term = Vec::with_capacity(32);
        for (word_idx, &word) in active_mask.as_words().iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let rel = word_idx * 64 + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                if let Some(id) = segment.primary_id_for_doc(base_doc + rel as u32, sec)
                    && q.contains_id(id, &mut term)
                {
                    out_mask.set(rel);
                }
            }
        }
        return Ok(());
    }

    let mut missing = *active_mask;
    if let Some(fid) = segment.field_id_by_name(&q.field, sec)
        && let Some(dv) = segment.doc_values(fid, sec)
    {
        let words = active_mask.as_words();
        let mut present = SelectionMask::new_empty();
        let mut visit = |doc_id: u32, matches: Option<bool>| {
            if let Some(matches) = matches {
                let rel = (doc_id - base_doc) as usize;
                present.set(rel);
                if matches {
                    out_mask.set(rel);
                }
            }
        };
        match dv.raw_column_kind() {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                dv.for_each_batch_1024_i64(base_doc, words, |doc_id, values| {
                    visit(doc_id, any_value(values, |&v| q.contains_number(v)));
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, words, |doc_id, values| {
                    visit(doc_id, any_value(values, |&v| q.contains_number(v as i64)));
                })?;
            }
            ColumnKind::Boolean => {
                dv.for_each_batch_1024_bool(base_doc, words, |doc_id, values| {
                    visit(
                        doc_id,
                        any_value(values, |&v| q.contains_number(i64::from(v))),
                    );
                })?;
            }
            ColumnKind::NumericF64 => {
                let sortable = match segment
                    .field_info(fid, sec)
                    .map(|info| info.field_type.as_str())
                {
                    Some("float") => float_to_sortable,
                    Some("half_float") => half_float_to_sortable,
                    _ => double_to_sortable_long,
                };
                dv.for_each_batch_1024_f64(base_doc, words, |doc_id, values| {
                    visit(
                        doc_id,
                        any_value(values, |&v| q.contains_number(sortable(v))),
                    );
                })?;
            }
            ColumnKind::SortedKeyword => {}
        }
        missing.and_not_assign(&present);
    }
    // Documents without a value all go to the first slice.
    if q.contains(0) {
        out_mask.or_assign(&missing);
    }
    Ok(())
}

/// Hidden keyword field that holds the routing a document was written with.
pub const ROUTING_FIELD: &str = "_quorix_routing";

/// The routing the document `doc` of `segment` was written with.
pub(crate) fn stored_routing(segment: &dyn SegmentReader, doc: u32) -> Option<String> {
    let sec = SecurityContext::unrestricted();
    let fid = segment.field_id_by_name(ROUTING_FIELD, &sec)?;
    let terms = segment.doc_values(fid, &sec)?.doc_terms(doc).ok()?;
    String::from_utf8(terms.into_iter().next()?).ok()
}

/// Selects the documents of `active_mask` that sit in one of the selected shards.
fn eval_shard_window(
    shards: &crate::dsl::ShardSelection,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    segment: &dyn SegmentReader,
) -> QuorixResult<()> {
    // The routing of a document is internal: it is read whatever the security rules hide.
    let sec = SecurityContext::unrestricted();
    let routing_values = segment
        .field_id_by_name(ROUTING_FIELD, &sec)
        .and_then(|fid| segment.doc_values(fid, &sec));
    for (word_idx, &word) in active_mask.as_words().iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let rel = word_idx * 64 + rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let doc = base_doc + rel as u32;
            let Some(id) = segment.primary_id_for_doc(doc, &sec) else {
                continue;
            };
            let routing = routing_values
                .as_ref()
                .and_then(|dv| dv.doc_terms(doc).ok())
                .and_then(|terms| terms.into_iter().next())
                .and_then(|bytes| String::from_utf8(bytes).ok());
            let shard = shards.math.doc_shard(id, routing.as_deref());
            if shards.selected.contains(&shard) {
                out_mask.set(rel);
            }
        }
    }
    Ok(())
}

impl SliceQuery {
    /// The slice that applies inside the shard at `ordinal` of `shards` searched shards: `None`
    /// when the shard takes no part, `Some(None)` when all of it does, else the id and the number
    /// of slices inside the shard. This is how OpenSearch shares slices over shards.
    fn within_shard(&self, ordinal: u32, shards: u32) -> Option<Option<(u32, u32)>> {
        if self.max >= shards {
            if self.id % shards != ordinal {
                return None;
            }
            let count = self.max / shards + u32::from(self.max % shards > ordinal);
            return Some((count > 1).then_some((self.id / shards, count)));
        }
        (ordinal % self.max == self.id).then_some(None)
    }
}

/// `_id` slice of an index with several shards: shards share the slices first, then a shard that
/// holds several slices splits its documents by the hash of the `_id`.
fn eval_sharded_id_window(
    q: &SliceQuery,
    layout: &crate::dsl::SliceLayout,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    segment: &dyn SegmentReader,
) -> QuorixResult<()> {
    let sec = SecurityContext::unrestricted();
    let routing_values = segment
        .field_id_by_name(ROUTING_FIELD, &sec)
        .and_then(|fid| segment.doc_values(fid, &sec));
    let shards = layout.shards.len() as u32;
    let mut term = Vec::with_capacity(32);
    for (word_idx, &word) in active_mask.as_words().iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let rel = word_idx * 64 + rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let doc = base_doc + rel as u32;
            let Some(id) = segment.primary_id_for_doc(doc, &sec) else {
                continue;
            };
            let routing = routing_values
                .as_ref()
                .and_then(|dv| dv.doc_terms(doc).ok())
                .and_then(|terms| terms.into_iter().next())
                .and_then(|bytes| String::from_utf8(bytes).ok());
            let shard = layout.math.doc_shard(id, routing.as_deref());
            let Ok(ordinal) = layout.shards.binary_search(&shard) else {
                continue;
            };
            let take = match q.within_shard(ordinal as u32, shards) {
                None => false,
                Some(None) => true,
                Some(Some((slice_id, count))) => {
                    encode_id_term(id, &mut term);
                    i64::from(murmurhash3_x86_32(&term, ID_HASH_SEED)).rem_euclid(i64::from(count))
                        == i64::from(slice_id)
                }
            };
            if take {
                out_mask.set(rel);
            }
        }
    }
    Ok(())
}

fn any_value<T>(values: &[T], matches: impl Fn(&T) -> bool) -> Option<bool> {
    (!values.is_empty()).then(|| values.iter().any(matches))
}

/// Lucene `NumericUtils.floatToSortableInt`.
fn float_to_sortable(value: f64) -> i64 {
    let bits = (value as f32).to_bits() as i32;
    i64::from(bits ^ ((bits >> 31) & i32::MAX))
}

/// Lucene `HalfFloatPoint.halfFloatToSortableShort` of a value that has half precision already.
fn half_float_to_sortable(value: f64) -> i64 {
    let magnitude = value.abs();
    let bits: u16 = if value.is_nan() {
        0x7e00
    } else if magnitude.is_infinite() {
        0x7c00
    } else if magnitude < f64::from(2.0_f32.powi(-14)) {
        // Zero and subnormal numbers count in steps of 2^-24.
        (magnitude * f64::from(1_u32 << 24)) as u16
    } else {
        let bits = (magnitude as f32).to_bits();
        let exponent = (bits >> 23) as i32 - 127 + 15;
        ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
    };
    let bits = if value.is_sign_negative() {
        bits | 0x8000
    } else {
        bits
    } as i16;
    i64::from(bits ^ ((bits >> 15) & i16::MAX))
}

/// Writes the term under which OpenSearch indexes the document id: numbers with two digits per
/// byte, URL-safe Base64 decoded, everything else as UTF-8.
fn encode_id_term(id: &str, out: &mut Vec<u8>) {
    const UTF8: u8 = 0xff;
    const NUMERIC: u8 = 0xfe;
    const BASE64_ESCAPE: u8 = 0xfd;
    out.clear();
    let bytes = id.as_bytes();
    if bytes.iter().all(u8::is_ascii_digit) {
        out.push(NUMERIC);
        for pair in bytes.chunks(2) {
            let low = pair.get(1).map_or(0x0f, |b| b - b'0');
            out.push(((pair[0] - b'0') << 4) | low);
        }
        return;
    }
    if decode_url_base64(bytes, out) {
        if out.first().is_some_and(|&b| b >= BASE64_ESCAPE) {
            out.insert(0, BASE64_ESCAPE);
        }
        return;
    }
    out.clear();
    out.push(UTF8);
    out.extend_from_slice(bytes);
}

/// Decodes canonical URL-safe Base64 without padding; `false` when `input` is something else.
fn decode_url_base64(input: &[u8], out: &mut Vec<u8>) -> bool {
    if input.len() % 4 == 1 {
        return false;
    }
    let (mut buffer, mut bits) = (0_u32, 0_u32);
    for &b in input {
        let symbol = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return false,
        };
        buffer = (buffer << 6) | u32::from(symbol);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    // Unused bits of the last symbol are zero in canonical input.
    buffer == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(id: &str) -> Vec<u8> {
        let mut out = Vec::new();
        encode_id_term(id, &mut out);
        out
    }

    #[test]
    fn id_terms_use_the_three_encodings() {
        assert_eq!(term("123"), [0xfe, 0x12, 0x3f]);
        assert_eq!(term("1234"), [0xfe, 0x12, 0x34]);
        assert_eq!(term("AQID"), [1, 2, 3]);
        assert_eq!(term("_w"), [0xfd, 0xff]);
        // Non-canonical trailing bits, a wrong length and other characters stay text.
        assert_eq!(term("_x"), [0xff, b'_', b'x']);
        assert_eq!(term("abcde"), [0xff, b'a', b'b', b'c', b'd', b'e']);
        assert_eq!(term("a.b"), [0xff, b'a', b'.', b'b']);
    }

    #[test]
    fn slices_match_opensearch_for_ids_and_numbers() {
        let slice = |field: &str, id| SliceQuery {
            field: field.to_owned(),
            id,
            max: 2,
            shards: None,
            layout: None,
        };
        let first = slice("_id", 0);
        let mut buf = Vec::new();
        let ids: Vec<u32> = (0..10)
            .filter(|n| first.contains_id(&n.to_string(), &mut buf))
            .collect();
        assert_eq!(ids, [3, 4, 5, 6, 7, 8, 9]);
        let first = slice("n", 0);
        let numbers: Vec<i64> = (0..10).filter(|&n| first.contains_number(n)).collect();
        assert_eq!(numbers, [0, 3, 4, 5, 6, 7, 9]);
    }

    #[test]
    fn slices_share_out_the_shards_so_that_every_document_has_one_slice() {
        for shards in 2..=6_u32 {
            for max in 2..=9_u32 {
                for ordinal in 0..shards {
                    for hash in 0..max * shards {
                        let owners = (0..max)
                            .filter(|&id| {
                                let slice = SliceQuery {
                                    field: "_id".to_owned(),
                                    id,
                                    max,
                                    shards: None,
                                    layout: None,
                                };
                                match slice.within_shard(ordinal, shards) {
                                    None => false,
                                    Some(None) => true,
                                    Some(Some((slice_id, count))) => hash % count == slice_id,
                                }
                            })
                            .count();
                        assert_eq!(owners, 1, "shards {shards} max {max} ordinal {ordinal}");
                    }
                }
            }
        }
    }

    #[test]
    fn float_values_sort_like_their_stored_numbers() {
        assert_eq!(float_to_sortable(1.0), 0x3f80_0000);
        assert_eq!(half_float_to_sortable(1.0), 0x3c00);
        assert_eq!(half_float_to_sortable(1.5), 0x3e00);
        assert_eq!(half_float_to_sortable(0.0), 0);
        assert_eq!(half_float_to_sortable(2.0_f64.powi(-24)), 1);
        assert_eq!(half_float_to_sortable(-1.0), !0x3c00_i64);
    }
}
