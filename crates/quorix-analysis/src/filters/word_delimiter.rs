//! `word_delimiter`, `word_delimiter_graph`, and `flatten_graph` token filters.

use std::collections::{BTreeMap, HashSet};

use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter};
use crate::token::{TokenKind, TokenRef};

/// Character category flags matching Lucene's `WordDelimiterIterator`.
pub const LOWER: u8 = 0x01;
/// Uppercase letter category.
pub const UPPER: u8 = 0x02;
/// Numeric digit category.
pub const DIGIT: u8 = 0x04;
/// Subword delimiter category (punctuation, symbols, whitespace).
pub const SUBWORD_DELIM: u8 = 0x08;
/// Alpha mask (`LOWER | UPPER`).
pub const ALPHA: u8 = LOWER | UPPER;
/// Alphanumeric mask (`ALPHA | DIGIT`).
pub const ALPHANUM: u8 = ALPHA | DIGIT;

/// Configuration flags for [`WordDelimiterFilter`] and [`WordDelimiterGraphFilter`].
#[derive(Debug, Clone)]
pub struct WordDelimiterConfig {
    /// Emit individual word parts (`PowerShot` -> `Power`, `Shot`).
    pub generate_word_parts: bool,
    /// Emit individual number parts (`500-42` -> `500`, `42`).
    pub generate_number_parts: bool,
    /// Concatenate adjacent word parts (`wi-fi` -> `wifi`).
    pub catenate_words: bool,
    /// Concatenate adjacent number parts (`500-42` -> `50042`).
    pub catenate_numbers: bool,
    /// Concatenate all adjacent alphanumeric parts (`wi-fi-4000` -> `wifi4000`).
    pub catenate_all: bool,
    /// Split on lowercase-to-uppercase transitions (`PowerShot` -> `Power`, `Shot`).
    pub split_on_case_change: bool,
    /// Split on letter-to-number transitions (`j2se` -> `j`, `2`, `se`).
    pub split_on_numerics: bool,
    /// Emit the original unsplit token alongside generated parts.
    pub preserve_original: bool,
    /// Strip trailing English possessive `'s` / `'S`.
    pub stem_english_possessive: bool,
    /// Exact words exempted from splitting/stemming.
    pub protected_words: HashSet<String>,
    /// Optional per-character category override table.
    pub type_table: BTreeMap<char, u8>,
    /// Give parts their own offsets (graph filter only); otherwise they span the whole token.
    pub adjust_offsets: bool,
}

impl Default for WordDelimiterConfig {
    fn default() -> Self {
        Self {
            generate_word_parts: true,
            generate_number_parts: true,
            catenate_words: false,
            catenate_numbers: false,
            catenate_all: false,
            split_on_case_change: true,
            split_on_numerics: true,
            preserve_original: false,
            stem_english_possessive: true,
            protected_words: HashSet::new(),
            type_table: BTreeMap::new(),
            adjust_offsets: true,
        }
    }
}

fn char_type(ch: char, table: &BTreeMap<char, u8>) -> u8 {
    if let Some(&override_ty) = table.get(&ch) {
        return override_ty;
    }
    if ch.is_ascii_lowercase() {
        LOWER
    } else if ch.is_ascii_uppercase() {
        UPPER
    } else if ch.is_ascii_digit() {
        DIGIT
    } else if ch.is_lowercase() {
        LOWER
    } else if ch.is_uppercase() {
        UPPER
    } else if ch.is_numeric() {
        DIGIT
    } else {
        SUBWORD_DELIM
    }
}

/// A single extracted subword part with byte range and UTF-16 offset range relative to the token.
#[derive(Debug, Clone)]
struct Subword {
    text: String,
    start_utf16_rel: u32,
    end_utf16_rel: u32,
    is_number: bool,
}

fn split_subwords(input: &str, cfg: &WordDelimiterConfig) -> Vec<Subword> {
    let chars: Vec<(usize, char, u8, u32)> = {
        let mut out = Vec::with_capacity(input.len());
        let mut u16_off = 0u32;
        for (byte_idx, ch) in input.char_indices() {
            let ty = char_type(ch, &cfg.type_table);
            out.push((byte_idx, ch, ty, u16_off));
            u16_off += ch.len_utf16() as u32;
        }
        out
    };
    let total_u16 = chars
        .last()
        .map_or(0, |(_, ch, _, off)| *off + ch.len_utf16() as u32);

    let mut parts = Vec::new();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        // Skip delimiters.
        while i < n && (chars[i].2 & SUBWORD_DELIM) != 0 {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start_i = i;
        let start_ty = chars[i].2;
        let mut prev_ty = start_ty;
        i += 1;

        while i < n {
            let cur_ty = chars[i].2;
            if (cur_ty & SUBWORD_DELIM) != 0 {
                break;
            }
            // Check possessive `'s` or `'S` handled at delimiter level (apostrophe is SUBWORD_DELIM).
            // Split on case change: LOWER -> UPPER, or UPPER run followed by LOWER (e.g. `OAuth` -> `O`, `Auth`).
            if cfg.split_on_case_change {
                if (prev_ty & LOWER) != 0 && (cur_ty & UPPER) != 0 {
                    break;
                }
                if (prev_ty & UPPER) != 0 && (cur_ty & LOWER) != 0 && i - start_i >= 2 {
                    i -= 1;
                    break;
                }
            }
            // Split on numerics: ALPHA <-> DIGIT.
            if cfg.split_on_numerics {
                let prev_alpha = (prev_ty & ALPHA) != 0;
                let cur_alpha = (cur_ty & ALPHA) != 0;
                let prev_digit = (prev_ty & DIGIT) != 0;
                let cur_digit = (cur_ty & DIGIT) != 0;
                if (prev_alpha && cur_digit) || (prev_digit && cur_alpha) {
                    break;
                }
            }
            prev_ty = cur_ty;
            i += 1;
        }

        let end_i = i;
        let start_byte = chars[start_i].0;
        let end_byte = if end_i < n {
            chars[end_i].0
        } else {
            input.len()
        };
        let start_u16 = chars[start_i].3;
        let end_u16 = if end_i < n { chars[end_i].3 } else { total_u16 };
        let slice = &input[start_byte..end_byte];
        let is_number = (start_ty & DIGIT) != 0 && (prev_ty & ALPHA) == 0;

        // Possessive stripping: if immediately preceded by `'` or `’` and the slice is `s`/`S`
        // at a word boundary, skip it when `stem_english_possessive` is enabled.
        let is_possessive = cfg.stem_english_possessive
            && slice.eq_ignore_ascii_case("s")
            && start_i >= 2
            && matches!(chars[start_i - 1].1, '\'' | '’')
            && (chars[start_i - 2].2 & ALPHA) != 0
            && (end_i == n || (chars[end_i].2 & SUBWORD_DELIM) != 0);

        if !is_possessive && !slice.is_empty() {
            parts.push(Subword {
                text: slice.to_owned(),
                start_utf16_rel: start_u16,
                end_utf16_rel: end_u16,
                is_number,
            });
        }
    }

    parts
}

/// Non-graph `word_delimiter` token filter.
#[derive(Debug, Clone, Default)]
pub struct WordDelimiterFilter {
    config: WordDelimiterConfig,
}

impl WordDelimiterFilter {
    /// Creates a new [`WordDelimiterFilter`] with `config`.
    #[must_use]
    pub const fn new(config: WordDelimiterConfig) -> Self {
        Self { config }
    }
}

impl TokenFilter for WordDelimiterFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if self.config.protected_words.contains(token.text) {
            out.emit(token);
            return;
        }
        let parts = split_subwords(token.text, &self.config);
        if parts.is_empty() {
            if self.config.preserve_original {
                out.emit(token);
            }
            return;
        }
        // Single unchanged part (and no possessive stripped): emit as-is.
        if parts.len() == 1 && parts[0].text == token.text {
            out.emit(token);
            return;
        }

        let mut emitted = false;
        let mut first_pos_used = false;
        let mut next_pos_inc = token.pos_inc;

        if self.config.preserve_original {
            out.emit(token);
            emitted = true;
            first_pos_used = true;
            next_pos_inc = 0;
        }

        let mut last_part_start = token.start_utf16;
        let mut cat_words = String::new();
        let mut cat_words_count = 0usize;
        let mut cat_nums = String::new();
        let mut cat_nums_count = 0usize;
        let mut cat_all = String::new();

        for part in &parts {
            cat_all.push_str(&part.text);
            if part.is_number {
                cat_nums.push_str(&part.text);
                cat_nums_count += 1;
            } else {
                cat_words.push_str(&part.text);
                cat_words_count += 1;
            }

            let should_emit = if part.is_number {
                self.config.generate_number_parts
            } else {
                self.config.generate_word_parts
            };
            if should_emit {
                let start_u16 = token.start_utf16 + part.start_utf16_rel;
                let end_u16 = token.start_utf16 + part.end_utf16_rel;
                let pos_inc = if first_pos_used {
                    if emitted && self.config.preserve_original && next_pos_inc == 0 {
                        0
                    } else {
                        1
                    }
                } else {
                    first_pos_used = true;
                    token.pos_inc
                };
                next_pos_inc = 1;
                last_part_start = start_u16;
                out.emit_custom(
                    &part.text, start_u16, end_u16, pos_inc, 1, token.kind, false,
                );
                emitted = true;
            }
        }

        let _ = last_part_start;
        if self.config.catenate_words && cat_words_count >= 2 {
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                &cat_words,
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
            emitted = true;
        }
        if self.config.catenate_numbers && cat_nums_count >= 2 {
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                &cat_nums,
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
            emitted = true;
        }
        if self.config.catenate_all && parts.len() >= 2 {
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                &cat_all,
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
        }
    }
}

/// Graph-aware `word_delimiter_graph` token filter emitting accurate `pos_inc` and `pos_len`
/// edges so multi-part tokens, `preserve_original`, and catenations form a valid token graph.
#[derive(Debug, Clone, Default)]
pub struct WordDelimiterGraphFilter {
    config: WordDelimiterConfig,
}

impl WordDelimiterGraphFilter {
    /// Creates a new [`WordDelimiterGraphFilter`] with `config`.
    #[must_use]
    pub const fn new(config: WordDelimiterConfig) -> Self {
        Self { config }
    }
}

impl TokenFilter for WordDelimiterGraphFilter {
    fn may_emit_graph(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if self.config.protected_words.contains(token.text) {
            out.emit(token);
            return;
        }
        let parts = split_subwords(token.text, &self.config);
        if parts.is_empty() {
            if self.config.preserve_original {
                out.emit(token);
            }
            return;
        }
        if parts.len() == 1 && parts[0].text == token.text {
            out.emit(token);
            return;
        }

        // Count generated linear parts to determine total graph span.
        let gen_parts: Vec<&Subword> = parts
            .iter()
            .filter(|p| {
                if p.is_number {
                    self.config.generate_number_parts
                } else {
                    self.config.generate_word_parts
                }
            })
            .collect();
        let span_len = (gen_parts.len().max(1)) as u32;

        let mut emitted = false;
        let mut first_pos_inc = token.pos_inc;

        // Emit spanning edges at the start node (pos_len = span_len) before linear subwords.
        if self.config.preserve_original {
            out.emit_custom(
                token.text,
                token.start_utf16,
                token.end_utf16,
                first_pos_inc,
                span_len,
                token.kind,
                false,
            );
            emitted = true;
            first_pos_inc = 0;
        }

        let cat_words: String = parts
            .iter()
            .filter(|p| !p.is_number)
            .map(|p| p.text.as_str())
            .collect();
        let cat_words_count = parts.iter().filter(|p| !p.is_number).count();

        let cat_nums: String = parts
            .iter()
            .filter(|p| p.is_number)
            .map(|p| p.text.as_str())
            .collect();
        let cat_nums_count = parts.iter().filter(|p| p.is_number).count();

        let cat_all: String = parts.iter().map(|p| p.text.as_str()).collect();

        if self.config.catenate_all && parts.len() >= 2 {
            out.emit_custom(
                &cat_all,
                token.start_utf16,
                token.end_utf16,
                if emitted { 0 } else { first_pos_inc },
                span_len,
                token.kind,
                false,
            );
            emitted = true;
            first_pos_inc = 0;
        }
        if self.config.catenate_words && cat_words_count >= 2 {
            out.emit_custom(
                &cat_words,
                token.start_utf16,
                token.end_utf16,
                if emitted { 0 } else { first_pos_inc },
                span_len,
                token.kind,
                false,
            );
            emitted = true;
            first_pos_inc = 0;
        }
        if self.config.catenate_numbers && cat_nums_count >= 2 {
            out.emit_custom(
                &cat_nums,
                token.start_utf16,
                token.end_utf16,
                if emitted { 0 } else { first_pos_inc },
                span_len,
                token.kind,
                false,
            );
            emitted = true;
            first_pos_inc = 0;
        }

        for (idx, part) in gen_parts.iter().enumerate() {
            let (start_u16, end_u16) = if self.config.adjust_offsets {
                (
                    token.start_utf16 + part.start_utf16_rel,
                    token.start_utf16 + part.end_utf16_rel,
                )
            } else {
                (token.start_utf16, token.end_utf16)
            };
            let pos_inc = if idx == 0 {
                if emitted { 0 } else { first_pos_inc }
            } else {
                1
            };
            out.emit_custom(
                &part.text, start_u16, end_u16, pos_inc, 1, token.kind, false,
            );
        }
    }
}

/// `flatten_graph` token filter collapsing a token graph (`pos_len > 1`) into a linear,
/// index-compatible token stream matching Lucene's `FlattenGraphFilter` semantics.
///
/// Every emitted token gets `pos_len = 1`, positions are monotonically non-decreasing, and
/// original UTF-16 offsets and `TokenKind` are preserved.
#[derive(Debug, Default, Clone, Copy)]
pub struct FlattenGraphFilter;

impl FlattenGraphFilter {
    /// Creates a new [`FlattenGraphFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for FlattenGraphFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit_custom(
            token.text,
            token.start_utf16,
            token.end_utf16,
            token.pos_inc,
            1,
            token.kind,
            false,
        );
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();

        // Collect all tokens with their logical input graph start/end positions.
        struct GraphTok {
            text: String,
            start_utf16: u32,
            end_utf16: u32,
            input_start: u32,
            input_end: u32,
            kind: TokenKind,
            is_keyword: bool,
        }

        let mut tokens = Vec::new();
        let mut cur_pos: i64 = -1;
        let mut max_end: u32 = 0;

        for (tok, kw) in src.iter_tokens_with_keyword() {
            cur_pos += i64::from(tok.pos_inc);
            let start = cur_pos.max(0) as u32;
            let end = start.saturating_add(tok.pos_len.max(1));
            if end > max_end {
                max_end = end;
            }
            tokens.push(GraphTok {
                text: tok.text.to_owned(),
                start_utf16: tok.start_utf16,
                end_utf16: tok.end_utf16,
                input_start: start,
                input_end: end,
                kind: tok.kind,
                is_keyword: kw,
            });
        }

        if tokens.is_empty() {
            return;
        }

        // Map each input node to a flattened output position using non-decreasing order
        // based on earliest arrival, keeping all edges that share an input start node
        // stacked at the same flattened output position (`pos_inc = 0`).
        let mut out_pos_map = BTreeMap::<u32, u32>::new();
        let mut next_out_pos = 0u32;
        for tok in &tokens {
            out_pos_map.entry(tok.input_start).or_insert_with(|| {
                let p = next_out_pos;
                next_out_pos = next_out_pos.saturating_add(1);
                p
            });
        }

        // Emit tokens in order with `pos_len = 1` and strictly non-decreasing output positions.
        let mut last_out_pos: Option<u32> = None;
        for tok in &tokens {
            let flat_pos = *out_pos_map.get(&tok.input_start).unwrap_or(&0);
            let pos_inc = match last_out_pos {
                None => flat_pos.saturating_add(1),
                Some(prev) => flat_pos.saturating_sub(prev),
            };
            last_out_pos = Some(flat_pos.max(last_out_pos.unwrap_or(0)));
            let _ = tok.input_end;
            dst.push_token_with_keyword(
                &tok.text,
                tok.start_utf16,
                tok.end_utf16,
                pos_inc,
                1,
                tok.kind,
                tok.is_keyword,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::run_filter_stage;

    #[test]
    fn word_delimiter_graph_powershot_and_flatten() {
        let wdg = WordDelimiterGraphFilter::new(WordDelimiterConfig {
            preserve_original: true,
            ..WordDelimiterConfig::default()
        });
        let mut src = TokenBuffer::new();
        src.push_token("PowerShot", 0, 9, 1, 1, TokenKind::Word);
        let mut graph = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(&wdg, &mut pending, &src, &mut graph);

        let g_toks: Vec<_> = graph
            .iter_tokens()
            .map(|t| (t.text.to_owned(), t.pos_inc, t.pos_len))
            .collect();
        assert_eq!(g_toks[0], ("PowerShot".to_owned(), 1, 2));
        assert_eq!(g_toks[1], ("Power".to_owned(), 0, 1));
        assert_eq!(g_toks[2], ("Shot".to_owned(), 1, 1));

        let mut flat = TokenBuffer::new();
        let mut pending2 = 0u32;
        run_filter_stage(&FlattenGraphFilter::new(), &mut pending2, &graph, &mut flat);
        for t in flat.iter_tokens() {
            assert_eq!(t.pos_len, 1);
        }
    }
}
