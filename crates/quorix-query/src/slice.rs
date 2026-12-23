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
    /// `hash` is the hash of the document's value; `shard` the shard its `_id` routes to.
    fn contains(&self, hash: i64, shard: Option<u32>) -> bool {
        let (Some((num_shards, _)), Some(shard)) = (self.shards, shard) else {
            return hash.rem_euclid(i64::from(self.max)) == i64::from(self.id);
        };
        if self.max >= num_shards {
            // The slices are spread over the shards.
            let target = self.id % num_shards;
            if shard != target {
                return false;
            }
            let rest = self.max % num_shards;
            let in_shard = self.max / num_shards + u32::from(rest > target);
            return in_shard == 1
                || hash.rem_euclid(i64::from(in_shard)) == i64::from(self.id / num_shards);
        }
        // The shards are spread over the slices; a shard of the slice belongs to it whole.
        shard % self.max == self.id
    }

    /// Shard that OpenSearch routes `id` to.
    fn shard_of(&self, id: &str) -> Option<u32> {
        let (num_shards, routing_shards) = self.shards?;
        let mut bytes = Vec::with_capacity(id.len() * 2);
        for unit in id.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let hash = i64::from(murmurhash3_x86_32(&bytes, 0) as i32);
        let routing_shards = i64::from(routing_shards.max(num_shards));
        let factor = routing_shards / i64::from(num_shards);
        u32::try_from(hash.rem_euclid(routing_shards) / factor).ok()
    }

    fn contains_id(&self, id: &str, term: &mut Vec<u8>) -> bool {
        encode_id_term(id, term);
        let hash = i64::from(murmurhash3_x86_32(term, ID_HASH_SEED));
        self.contains(hash, self.shard_of(id))
    }

    /// `value` is the number as OpenSearch stores it in doc values.
    fn contains_number(&self, value: i64, shard: Option<u32>) -> bool {
        self.contains(i64::from(bit_mixer_mix64(value) as i32), shard)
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
        let shard_of_doc = |doc_id: u32| -> Option<u32> {
            q.shards?;
            q.shard_of(segment.primary_id_for_doc(doc_id, sec)?)
        };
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
                    visit(
                        doc_id,
                        any_value(values, |&v| q.contains_number(v, shard_of_doc(doc_id))),
                    );
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, words, |doc_id, values| {
                    visit(
                        doc_id,
                        any_value(values, |&v| {
                            q.contains_number(v as i64, shard_of_doc(doc_id))
                        }),
                    );
                })?;
            }
            ColumnKind::Boolean => {
                dv.for_each_batch_1024_bool(base_doc, words, |doc_id, values| {
                    visit(
                        doc_id,
                        any_value(values, |&v| {
                            q.contains_number(i64::from(v), shard_of_doc(doc_id))
                        }),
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
                        any_value(values, |&v| {
                            q.contains_number(sortable(v), shard_of_doc(doc_id))
                        }),
                    );
                })?;
            }
            ColumnKind::SortedKeyword => {}
        }
        missing.and_not_assign(&present);
    }
    // Documents without a value all go to the first slice.
    if q.shards.is_none() {
        if q.contains(0, None) {
            out_mask.or_assign(&missing);
        }
    } else {
        for (word_idx, &word) in missing.as_words().iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let rel = word_idx * 64 + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                let doc_id = base_doc + rel as u32;
                let shard = segment
                    .primary_id_for_doc(doc_id, sec)
                    .and_then(|id| q.shard_of(id));
                if q.contains(0, shard) {
                    out_mask.set(rel);
                }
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
        };
        let first = slice("_id", 0);
        let mut buf = Vec::new();
        let ids: Vec<u32> = (0..10)
            .filter(|n| first.contains_id(&n.to_string(), &mut buf))
            .collect();
        assert_eq!(ids, [3, 4, 5, 6, 7, 8, 9]);
        let first = slice("n", 0);
        let numbers: Vec<i64> = (0..10)
            .filter(|&n| first.contains_number(n, None))
            .collect();
        assert_eq!(numbers, [0, 3, 4, 5, 6, 7, 9]);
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
