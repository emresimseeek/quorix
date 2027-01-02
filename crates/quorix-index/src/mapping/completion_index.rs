//! Encoding, decoding, and summary-tree builder for the hidden `<field>._index_completion`
//! companion field stored inside Section 1 (`TERM_DICT_FST`) and Section 2 (`POSTINGS`).
//!
//! Layout inside one companion field:
//! - Leaf terms start with [`COMPLETION_LEAF_TAG`] (`0x00`) followed by a layout byte:
//!   - Without contexts ([`COMPLETION_LEAF_PLAIN_BYTE`], `'p'`):
//!     `[0x00][b'p'][esc(analyzed_key)][00 00][inv_weight: 8 ASCII hex][flags: u8][raw_input...]`
//!   - With contexts ([`COMPLETION_LEAF_CTX_BYTE`], `'c'`):
//!     `[0x00][b'c'][ctx_idx: u8][esc(ctx_val)][00 00][esc(analyzed_key)][00 00][inv_weight: 8 ASCII hex][flags: u8][raw_input...]`
//!
//!   `inv_weight` is `format!("{:08x}", u32::MAX - weight)`, so terms are valid UTF-8 (required by
//!   `DwptFieldValue::Keyword`) and entries of one `(context, analyzed_key)` sit contiguously
//!   ordered by `weight DESC`. When `flags == b'1'` (stacked synonyms emitted multiple analyzed
//!   forms), `raw_input` is escaped and terminated by `00 00`, followed by `[earlier_count: u8]`
//!   (in `1..=0x7F`, valid UTF-8) and each escaped, terminated earlier analyzed form.
//! - Summary terms start with `level` in `1..=COMPLETION_SUMMARY_MAX_LEVEL`:
//!   `[level][esc(end_leaf_suffix)][00 00][max_weight: 8 ASCII hex][start_leaf_suffix]`.
//!   Each summary node covers the inclusive leaf-suffix range `[start_leaf_suffix, end_leaf_suffix]`.
//!   Sorting by `esc(end_leaf_suffix)` guarantees that `seek_ceil([level][esc(target)])` lands on
//!   the first node whose range can contain any key `>= target`.
//!
//! Escaping maps `0x00 -> 0x00 0x01` and terminates a field with `0x00 0x00`. This is strictly
//! order-preserving and prefix-preserving for arbitrary byte sequences including `\0`.

#![deny(unsafe_code)]

/// Tag byte prefixing all leaf terms of a completion companion field.
pub const COMPLETION_LEAF_TAG: u8 = 0x00;

/// Layout byte immediately after [`COMPLETION_LEAF_TAG`] for leaves without contexts (`'p'`).
pub const COMPLETION_LEAF_PLAIN_BYTE: u8 = b'p';

/// Layout byte immediately after [`COMPLETION_LEAF_TAG`] for leaves with contexts (`'c'`).
pub const COMPLETION_LEAF_CTX_BYTE: u8 = b'c';

/// Maximum summary tree level (`1..=7`, supporting `64^7` leaves).
pub const COMPLETION_SUMMARY_MAX_LEVEL: u8 = 7;

/// Number of children grouped into one summary node at every level.
pub const COMPLETION_SUMMARY_FANOUT: usize = 64;

/// Separator between tokens in an analyzed completion key (matches `completion_lookup`).
pub const COMPLETION_TOKEN_SEP: u8 = 0x1F;

/// Separator between a context and the analyzed key in `completion_lookup`'s logical order.
pub const COMPLETION_CONTEXT_SEP: u8 = 0x1D;

/// Leaf flag indicating no earlier synonym forms are attached (`'0'`, valid UTF-8).
pub const COMPLETION_FLAG_PLAIN: u8 = b'0';

/// Leaf flag indicating escaped earlier synonym forms follow the escaped raw input (`'1'`, valid UTF-8).
pub const COMPLETION_FLAG_HAS_EARLIER: u8 = b'1';

/// Number of lowercase ASCII hex bytes encoding a `u32` weight/inverted weight.
pub const COMPLETION_WEIGHT_HEX_LEN: usize = 8;

/// Writes `value` as 8 lowercase ASCII hex digits (valid UTF-8, strictly byte-order-preserving).
#[inline]
pub fn push_weight_hex(value: u32, out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for shift in (0..8).rev() {
        out.push(HEX[((value >> (shift * 4)) & 0x0F) as usize]);
    }
}

/// Parses 8 lowercase ASCII hex digits written by [`push_weight_hex`].
#[inline]
#[must_use]
pub fn parse_weight_hex(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < COMPLETION_WEIGHT_HEX_LEN {
        return None;
    }
    let mut val = 0u32;
    for &b in &bytes[..COMPLETION_WEIGHT_HEX_LEN] {
        let digit = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'f' => u32::from(b - b'a' + 10),
            _ => return None,
        };
        val = (val << 4) | digit;
    }
    Some(val)
}

/// Appends `src` with `0x00` escaped as `0x00 0x01`.
#[inline]
pub fn escape_completion_bytes(src: &[u8], out: &mut Vec<u8>) {
    out.reserve(src.len());
    for &b in src {
        if b == 0x00 {
            out.push(0x00);
            out.push(0x01);
        } else {
            out.push(b);
        }
    }
}

/// Appends `src` with order-preserving escaping followed by the `0x00 0x00` terminator.
#[inline]
pub fn push_escaped_terminated(src: &[u8], out: &mut Vec<u8>) {
    escape_completion_bytes(src, out);
    out.push(0x00);
    out.push(0x00);
}

/// Splits an escaped, `0x00 0x00`-terminated slice into `(escaped_body, rest)`.
#[inline]
#[must_use]
pub fn split_escaped_terminated(src: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut i = 0;
    while i < src.len() {
        if src[i] == 0x00 {
            let next = *src.get(i + 1)?;
            if next == 0x00 {
                return Some((&src[..i], &src[i + 2..]));
            }
            if next == 0x01 {
                i += 2;
                continue;
            }
            return None;
        }
        i += 1;
    }
    None
}

/// Unescapes bytes written by [`escape_completion_bytes`].
#[must_use]
pub fn unescape_completion_bytes(escaped: &[u8]) -> Option<Vec<u8>> {
    if !escaped.contains(&0x00) {
        return Some(escaped.to_vec());
    }
    let mut out = Vec::with_capacity(escaped.len());
    let mut i = 0;
    while i < escaped.len() {
        if escaped[i] == 0x00 {
            if escaped.get(i + 1) != Some(&0x01) {
                return None;
            }
            out.push(0x00);
            i += 2;
        } else {
            out.push(escaped[i]);
            i += 1;
        }
    }
    Some(out)
}

/// Unescapes an escaped, `0x00 0x00`-terminated prefix and returns `(decoded, rest)`.
#[must_use]
pub fn read_escaped_terminated(src: &[u8]) -> Option<(Vec<u8>, &[u8])> {
    let (escaped, rest) = split_escaped_terminated(src)?;
    let decoded = unescape_completion_bytes(escaped)?;
    Some((decoded, rest))
}

/// Encodes one completion leaf term (`0x00` tag + order + `inv_weight` hex + flags + input).
///
/// The output is guaranteed valid UTF-8 whenever `analyzed_key`, `ctx_val`, `raw_input`, and
/// `earlier_forms` are valid UTF-8 and `ctx_idx <= 0x7F` (and `earlier_forms.len() <= 0x7F`).
#[must_use]
pub fn encode_completion_leaf(
    ctx: Option<(u8, &[u8])>,
    analyzed_key: &[u8],
    weight: u32,
    raw_input: &str,
    earlier_forms: &[&[u8]],
) -> Vec<u8> {
    let extra = ctx.map_or(0, |(_, v)| v.len() + 3)
        + earlier_forms.iter().map(|f| f.len() + 2).sum::<usize>();
    let mut out = Vec::with_capacity(
        2 + analyzed_key.len() + 2 + COMPLETION_WEIGHT_HEX_LEN + 1 + raw_input.len() + extra,
    );
    out.push(COMPLETION_LEAF_TAG);
    if let Some((ctx_idx, ctx_val)) = ctx {
        out.push(COMPLETION_LEAF_CTX_BYTE);
        out.push(ctx_idx);
        push_escaped_terminated(ctx_val, &mut out);
    } else {
        out.push(COMPLETION_LEAF_PLAIN_BYTE);
    }
    push_escaped_terminated(analyzed_key, &mut out);
    push_weight_hex(u32::MAX - weight, &mut out);
    if earlier_forms.is_empty() {
        out.push(COMPLETION_FLAG_PLAIN);
        out.extend_from_slice(raw_input.as_bytes());
    } else {
        let count = earlier_forms.len().min(0x7F);
        out.push(COMPLETION_FLAG_HAS_EARLIER);
        push_escaped_terminated(raw_input.as_bytes(), &mut out);
        out.push(count as u8);
        for form in &earlier_forms[..count] {
            push_escaped_terminated(form, &mut out);
        }
    }
    out
}

/// Decoded metadata and field offsets of one leaf suffix (`&term[1..]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCompletionLeaf {
    /// Context `(mapping_index, value)` when the field has contexts.
    pub ctx: Option<(u8, Vec<u8>)>,
    /// Analyzed form of the input.
    pub key: Vec<u8>,
    /// Byte length in `leaf_suffix` covering `([ctx_idx][esc(ctx)][00 00])?[esc(key)][00 00]`.
    pub order_end: usize,
    /// Ranking weight.
    pub weight: u32,
    /// Raw surface input text.
    pub raw_input: String,
    /// Earlier analyzed forms emitted for the same `(doc, raw_input)` when synonyms stacked.
    pub earlier_forms: Vec<Vec<u8>>,
}

/// Decodes a leaf term (starting with [`COMPLETION_LEAF_TAG`]).
#[must_use]
pub fn decode_completion_leaf(term: &[u8], has_contexts: bool) -> Option<DecodedCompletionLeaf> {
    if term.first() != Some(&COMPLETION_LEAF_TAG) {
        return None;
    }
    decode_completion_leaf_suffix(&term[1..], has_contexts)
}

/// Decodes a leaf suffix (`&term[1..]`).
#[must_use]
pub fn decode_completion_leaf_suffix(
    suffix: &[u8],
    has_contexts: bool,
) -> Option<DecodedCompletionLeaf> {
    let expected = if has_contexts {
        COMPLETION_LEAF_CTX_BYTE
    } else {
        COMPLETION_LEAF_PLAIN_BYTE
    };
    if suffix.first() != Some(&expected) {
        return None;
    }
    let body = &suffix[1..];
    let (ctx, after_ctx) = if has_contexts {
        let ctx_idx = *body.first()?;
        let (ctx_val, rest) = read_escaped_terminated(&body[1..])?;
        (Some((ctx_idx, ctx_val)), rest)
    } else {
        (None, body)
    };
    let (key, after_key) = read_escaped_terminated(after_ctx)?;
    let order_end = suffix.len() - after_key.len();
    let inv_weight = parse_weight_hex(after_key)?;
    let weight = u32::MAX - inv_weight;
    let flags = *after_key.get(COMPLETION_WEIGHT_HEX_LEN)?;
    let payload = &after_key[COMPLETION_WEIGHT_HEX_LEN + 1..];
    let (raw_bytes, earlier_forms) = match flags {
        COMPLETION_FLAG_PLAIN => (payload.to_vec(), Vec::new()),
        COMPLETION_FLAG_HAS_EARLIER => {
            let (raw, mut rest) = read_escaped_terminated(payload)?;
            let count = usize::from(*rest.first()?);
            rest = &rest[1..];
            let mut earlier = Vec::with_capacity(count);
            for _ in 0..count {
                let (form, next) = read_escaped_terminated(rest)?;
                earlier.push(form);
                rest = next;
            }
            (raw, earlier)
        }
        _ => return None,
    };
    let raw_input = String::from_utf8(raw_bytes).ok()?;
    Some(DecodedCompletionLeaf {
        ctx,
        key,
        order_end,
        weight,
        raw_input,
        earlier_forms,
    })
}

/// Returns `(order_prefix, weight)` from a leaf suffix without decoding the strings.
#[must_use]
pub fn completion_leaf_order_and_weight(suffix: &[u8], has_contexts: bool) -> Option<(&[u8], u32)> {
    let expected = if has_contexts {
        COMPLETION_LEAF_CTX_BYTE
    } else {
        COMPLETION_LEAF_PLAIN_BYTE
    };
    if suffix.first() != Some(&expected) {
        return None;
    }
    let body = &suffix[1..];
    let after_ctx = if has_contexts {
        let rest = body.get(1..)?;
        split_escaped_terminated(rest)?.1
    } else {
        body
    };
    let after_key = split_escaped_terminated(after_ctx)?.1;
    let order_end = suffix.len() - after_key.len();
    let inv_weight = parse_weight_hex(after_key)?;
    let weight = u32::MAX - inv_weight;
    Some((&suffix[..order_end], weight))
}

/// Extracts `weight` from a tagged leaf term using its explicit layout byte (`'p'` or `'c'`).
#[must_use]
pub fn completion_leaf_weight(term: &[u8]) -> Option<u32> {
    if term.first() != Some(&COMPLETION_LEAF_TAG) {
        return None;
    }
    let suffix = &term[1..];
    let has_contexts = match *suffix.first()? {
        COMPLETION_LEAF_PLAIN_BYTE => false,
        COMPLETION_LEAF_CTX_BYTE => true,
        _ => return None,
    };
    completion_leaf_order_and_weight(suffix, has_contexts).map(|(_, w)| w)
}

/// Encodes one summary node term for `level` (`1..=COMPLETION_SUMMARY_MAX_LEVEL`).
#[must_use]
pub fn encode_completion_summary(
    level: u8,
    start_suffix: &[u8],
    end_suffix: &[u8],
    max_weight: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        1 + end_suffix.len() + 2 + COMPLETION_WEIGHT_HEX_LEN + start_suffix.len(),
    );
    out.push(level);
    push_escaped_terminated(end_suffix, &mut out);
    push_weight_hex(max_weight, &mut out);
    out.extend_from_slice(start_suffix);
    out
}

/// Decoded view of one summary node term (`level >= 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCompletionSummary<'a> {
    /// Tree level (`1..=COMPLETION_SUMMARY_MAX_LEVEL`).
    pub level: u8,
    /// Inclusive upper-bound leaf suffix covered by this node.
    pub end_suffix: Vec<u8>,
    /// Maximum weight of any leaf inside this node.
    pub max_weight: u32,
    /// Inclusive lower-bound leaf suffix covered by this node.
    pub start_suffix: &'a [u8],
}

/// Decodes a summary term (`term[0]` in `1..=COMPLETION_SUMMARY_MAX_LEVEL`).
#[must_use]
pub fn decode_completion_summary(term: &[u8]) -> Option<DecodedCompletionSummary<'_>> {
    let level = *term.first()?;
    if level == COMPLETION_LEAF_TAG || level > COMPLETION_SUMMARY_MAX_LEVEL {
        return None;
    }
    let (end_suffix, rest) = read_escaped_terminated(&term[1..])?;
    let max_weight = parse_weight_hex(rest)?;
    let start_suffix = &rest[COMPLETION_WEIGHT_HEX_LEN..];
    Some(DecodedCompletionSummary {
        level,
        end_suffix,
        max_weight,
        start_suffix,
    })
}

/// Encodes the seek key for the first summary node at `level` that may contain `target_prefix`.
#[must_use]
pub fn encode_summary_seek_key(level: u8, target_prefix: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + target_prefix.len());
    out.push(level);
    escape_completion_bytes(target_prefix, &mut out);
    out
}

#[derive(Clone)]
struct SummaryNode {
    start: Vec<u8>,
    end: Vec<u8>,
    max_weight: u32,
    anchor_doc: u32,
}

/// Builds the hierarchical max-weight summary tree from sorted `0x00` leaf terms.
///
/// Feed leaf terms in strictly ascending byte order via [`Self::push`]. Calling [`Self::finish`]
/// emits all summary entries sorted strictly in ascending `(level, end_suffix)` byte order, each
/// paired with a real `anchor_doc` taken from its subtree so `doc_freq >= 1` always holds.
#[derive(Default)]
pub struct CompletionSummaryBuilder {
    level1: Vec<SummaryNode>,
    current: Option<(SummaryNode, usize)>,
}

impl CompletionSummaryBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level1: Vec::new(),
            current: None,
        }
    }

    /// Records one emitted leaf term (`leaf_suffix = &term[1..]`), its weight, and one real doc ID.
    pub fn push(&mut self, leaf_suffix: &[u8], weight: u32, anchor_doc: u32) {
        match &mut self.current {
            Some((node, count)) => {
                node.end.clear();
                node.end.extend_from_slice(leaf_suffix);
                if weight > node.max_weight {
                    node.max_weight = weight;
                }
                *count += 1;
                if *count >= COMPLETION_SUMMARY_FANOUT {
                    let completed = self.current.take().expect("just matched Some").0;
                    self.level1.push(completed);
                }
            }
            None => {
                self.current = Some((
                    SummaryNode {
                        start: leaf_suffix.to_vec(),
                        end: leaf_suffix.to_vec(),
                        max_weight: weight,
                        anchor_doc,
                    },
                    1,
                ));
            }
        }
    }

    /// Finalizes and returns all summary `(term_bytes, anchor_doc)` pairs in strictly ascending
    /// term byte order. Returns an empty vector when the segment holds at most
    /// [`COMPLETION_SUMMARY_FANOUT`] leaves (no summary tree needed).
    #[must_use]
    pub fn finish(mut self) -> Vec<(Vec<u8>, u32)> {
        if let Some((node, _)) = self.current.take() {
            self.level1.push(node);
        }
        // A single block fits in one sequential leaf scan without summary overhead.
        if self.level1.len() <= 1 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut level = 1u8;
        let mut nodes = self.level1;
        while !nodes.is_empty() && level <= COMPLETION_SUMMARY_MAX_LEVEL {
            for node in &nodes {
                let term =
                    encode_completion_summary(level, &node.start, &node.end, node.max_weight);
                out.push((term, node.anchor_doc));
            }
            if nodes.len() <= COMPLETION_SUMMARY_FANOUT || level == COMPLETION_SUMMARY_MAX_LEVEL {
                break;
            }
            let mut next = Vec::with_capacity(nodes.len().div_ceil(COMPLETION_SUMMARY_FANOUT));
            for chunk in nodes.chunks(COMPLETION_SUMMARY_FANOUT) {
                let first = &chunk[0];
                let last = &chunk[chunk.len() - 1];
                let max_weight = chunk.iter().map(|n| n.max_weight).max().unwrap_or(0);
                next.push(SummaryNode {
                    start: first.start.clone(),
                    end: last.end.clone(),
                    max_weight,
                    anchor_doc: first.anchor_doc,
                });
            }
            nodes = next;
            level += 1;
        }
        out
    }
}

/// Computes the length of the longest common byte prefix of `a` and `b`.
#[inline]
#[must_use]
pub fn common_prefix_bytes(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Encodes a completion key's analyzed tokens with separator bytes.
#[must_use]
pub fn join_completion_tokens(
    tokens: &[(&str, u32)],
    preserve_separators: bool,
    preserve_position_increments: bool,
) -> Vec<Vec<u8>> {
    const MAX_FORMS: usize = 64;
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut slots: Vec<(u32, Vec<&str>)> = Vec::new();
    for &(term, pos_inc) in tokens {
        if pos_inc == 0 && !slots.is_empty() {
            if let Some(slot) = slots.last_mut() {
                slot.1.push(term);
            }
        } else {
            slots.push((pos_inc, vec![term]));
        }
    }
    let mut forms: Vec<Vec<u8>> = vec![Vec::new()];
    let mut first_slot = true;
    for (pos_inc, terms) in &slots {
        let mut next = Vec::with_capacity(forms.len() * terms.len());
        for form in &forms {
            for term in terms {
                let mut key = form.clone();
                if !first_slot && preserve_separators {
                    key.push(COMPLETION_TOKEN_SEP);
                    if preserve_position_increments && *pos_inc > 1 {
                        key.extend(std::iter::repeat_n(
                            COMPLETION_TOKEN_SEP,
                            (*pos_inc - 1) as usize,
                        ));
                    }
                }
                key.extend_from_slice(term.as_bytes());
                next.push(key);
            }
        }
        next.truncate(MAX_FORMS);
        forms = next;
        first_slot = false;
    }
    forms
}

/// Returns the first `len` bytes of a string prefix's exclusive upper bound, or `None` if all
/// bytes are `0xFF`.
#[must_use]
pub fn next_byte_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < u8::MAX {
            end.push(last + 1);
            return Some(end);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_round_trip_plain_context_nul_and_synonyms() {
        let plain = encode_completion_leaf(None, b"apple\x00pie", 42, "Apple\0Pie", &[]);
        assert!(std::str::from_utf8(&plain).is_ok());
        let d = decode_completion_leaf(&plain, false).expect("decode plain");
        assert_eq!(d.ctx, None);
        assert_eq!(d.key, b"apple\x00pie");
        assert_eq!(d.weight, 42);
        assert_eq!(d.raw_input, "Apple\0Pie");
        assert!(d.earlier_forms.is_empty());
        assert_eq!(completion_leaf_weight(&plain), Some(42));

        let ctx = encode_completion_leaf(
            Some((2, b"cat\x00a")),
            b"auto",
            u32::MAX,
            "Auto\u{1F600}",
            &[b"car", b"ve\x00hicle"],
        );
        assert!(std::str::from_utf8(&ctx).is_ok());
        let d = decode_completion_leaf(&ctx, true).expect("decode ctx");
        assert_eq!(d.ctx, Some((2, b"cat\x00a".to_vec())));
        assert_eq!(d.key, b"auto");
        assert_eq!(d.weight, u32::MAX);
        assert_eq!(d.raw_input, "Auto\u{1F600}");
        assert_eq!(
            d.earlier_forms,
            vec![b"car".to_vec(), b"ve\x00hicle".to_vec()]
        );
        assert_eq!(completion_leaf_weight(&ctx), Some(u32::MAX));

        // Ambiguous hex-prefixed context key must never be misparsed as a plain leaf.
        let amb = encode_completion_leaf(Some((1, b"us")), b"ffffffff0", 50_000, "ffffffff0", &[]);
        assert_eq!(completion_leaf_weight(&amb), Some(50_000));
        assert!(decode_completion_leaf(&amb, false).is_none());

        let zero = encode_completion_leaf(None, b"z", 0, "z", &[]);
        assert_eq!(
            decode_completion_leaf(&zero, false).expect("zero").weight,
            0
        );
        assert_eq!(completion_leaf_weight(&zero), Some(0));
    }

    #[test]
    fn leaf_sort_order_groups_by_key_then_weight_desc_and_handles_nul() {
        let mut terms = [
            encode_completion_leaf(None, b"ab", 1, "ab", &[]),
            encode_completion_leaf(None, b"ab", 10, "AB", &[]),
            encode_completion_leaf(None, b"ab\x00", 5, "ab0", &[]),
            encode_completion_leaf(None, b"ab\x01", 5, "ab1", &[]),
            encode_completion_leaf(None, b"a", 1, "a", &[]),
            encode_completion_leaf(None, b"abc", 100, "abc", &[]),
        ];
        terms.sort();
        let keys_weights: Vec<_> = terms
            .iter()
            .map(|t| {
                let d = decode_completion_leaf(t, false).expect("decode");
                (d.key, d.weight)
            })
            .collect();
        assert_eq!(
            keys_weights,
            vec![
                (b"a".to_vec(), 1),
                (b"ab".to_vec(), 10),
                (b"ab".to_vec(), 1),
                (b"ab\x00".to_vec(), 5),
                (b"ab\x01".to_vec(), 5),
                (b"abc".to_vec(), 100),
            ]
        );
    }

    #[test]
    fn summary_builder_emits_strictly_sorted_multi_level_tree() {
        let total = COMPLETION_SUMMARY_FANOUT * COMPLETION_SUMMARY_FANOUT + 5;
        let mut leaves = Vec::with_capacity(total);
        for i in 0..total {
            let key = format!("k{i:06}");
            let weight = ((i * 37) % 1000) as u32;
            leaves.push((
                encode_completion_leaf(None, key.as_bytes(), weight, &key, &[]),
                weight,
                i as u32,
            ));
        }
        leaves.sort_by(|a, b| a.0.cmp(&b.0));
        let mut builder = CompletionSummaryBuilder::new();
        for (term, weight, doc) in &leaves {
            builder.push(&term[1..], *weight, *doc);
        }
        let summaries = builder.finish();
        assert!(!summaries.is_empty());
        for pair in summaries.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "summary terms must be strictly ascending"
            );
        }
        for (term, _) in &summaries {
            assert!(std::str::from_utf8(term).is_ok());
        }
        let max_level = summaries.iter().map(|(t, _)| t[0]).max().unwrap();
        assert_eq!(max_level, 2);
        // Seeking for a target lands on the first summary whose end_suffix >= target.
        let target = b"k000500";
        let seek_key = encode_summary_seek_key(1, target);
        let idx = summaries.partition_point(|(t, _)| t.as_slice() < seek_key.as_slice());
        let decoded = decode_completion_summary(&summaries[idx].0).expect("summary");
        assert_eq!(decoded.level, 1);
        assert!(decoded.end_suffix.as_slice() >= target.as_slice());
    }
}
