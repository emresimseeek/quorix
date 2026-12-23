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
        let tokens: Vec<FlatTok> = src
            .iter_tokens_with_keyword()
            .map(|(tok, kw)| FlatTok {
                text: tok.text.to_owned(),
                start: tok.start_utf16,
                end: tok.end_utf16,
                pos_inc: tok.pos_inc,
                pos_len: tok.pos_len.max(1),
                kind: tok.kind,
                is_keyword: kw,
            })
            .collect();
        for out in flatten_tokens(&tokens) {
            dst.push_token_with_keyword(
                &out.text,
                out.start,
                out.end,
                out.pos_inc,
                out.pos_len,
                out.kind,
                out.is_keyword,
            );
        }
    }
}

struct FlatTok {
    text: String,
    start: u32,
    end: u32,
    pos_inc: u32,
    pos_len: u32,
    kind: TokenKind,
    is_keyword: bool,
}

#[derive(Clone)]
struct FlatIn {
    tokens: Vec<usize>,
    node: i64,
    max_to: i64,
    min_to: i64,
    output_node: i64,
    next_out: usize,
}

impl FlatIn {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            node: -1,
            max_to: -1,
            min_to: i64::MAX,
            output_node: -1,
            next_out: 0,
        }
    }
}

#[derive(Clone)]
struct FlatOut {
    inputs: Vec<i64>,
    node: i64,
    next_out: usize,
    start: i64,
    end: i64,
}

impl FlatOut {
    fn new() -> Self {
        Self {
            inputs: Vec::new(),
            node: -1,
            next_out: 0,
            start: -1,
            end: -1,
        }
    }
}

/// The graph flattening of Lucene's `FlattenGraphFilter`: every input node is mapped to an output
/// node so that the stream has no more overlapping paths than its widest alternative, and the
/// position increments, lengths and offsets are rewritten to match.
struct Flattener<'a> {
    toks: &'a [FlatTok],
    input: Vec<FlatIn>,
    output: Vec<FlatOut>,
    input_from: i64,
    output_from: i64,
    last_output_from: i64,
    last_start_offset: i64,
    done: bool,
    out: Vec<FlatTok>,
}

impl Flattener<'_> {
    fn inp(&mut self, i: i64) -> &mut FlatIn {
        let i = i.max(0) as usize;
        if self.input.len() <= i {
            self.input.resize(i + 1, FlatIn::new());
        }
        &mut self.input[i]
    }

    fn outp(&mut self, i: i64) -> &mut FlatOut {
        let i = i.max(0) as usize;
        if self.output.len() <= i {
            self.output.resize(i + 1, FlatOut::new());
        }
        &mut self.output[i]
    }

    /// Highest output node looked up so far, `-1` when there is none.
    fn max_pos(&self) -> i64 {
        self.output.len() as i64 - 1
    }

    /// Moves past the output node `output_from` once all of its tokens are out.
    fn free_before(&mut self) {
        self.output_from += 1;
    }

    fn release_buffered(&mut self) -> bool {
        while self.output_from < self.max_pos() {
            let from = self.output_from;
            if self.output[from as usize].inputs.is_empty() {
                self.output_from += 1;
                continue;
            }
            let mut max_to = -1_i64;
            let inputs = self.output[from as usize].inputs.clone();
            for id in &inputs {
                max_to = max_to.max(self.inp(*id).max_to);
            }
            if !(max_to <= self.input_from || self.done) {
                return false;
            }
            let next = self.output[from as usize].next_out;
            let Some(&input_id) = inputs.get(next) else {
                return false;
            };
            let no_tokens = self.inp(input_id).tokens.is_empty();
            if self.done && no_tokens && from >= self.max_pos() {
                return false;
            }
            if no_tokens {
                if inputs.len() > 1 {
                    self.output[from as usize].next_out += 1;
                    if self.output[from as usize].next_out < inputs.len() {
                        continue;
                    }
                }
                self.free_before();
                continue;
            }
            let (tok_idx, node) = {
                let node = self.inp(input_id);
                (node.tokens[node.next_out], node.node)
            };
            let tok = &self.toks[tok_idx];
            let to_id = node + i64::from(tok.pos_len);
            let to_output = self.inp(to_id).output_node;
            let start_offset = self.last_start_offset.max(self.output[from as usize].start);
            let end_node_end = self.outp(to_output).end;
            let end_offset = start_offset.max(end_node_end);
            let tok = &self.toks[tok_idx];
            self.out.push(FlatTok {
                text: tok.text.clone(),
                start: start_offset.max(0) as u32,
                end: end_offset.max(0) as u32,
                pos_inc: (from - self.last_output_from).max(0) as u32,
                pos_len: (to_output - from).max(1) as u32,
                kind: tok.kind,
                is_keyword: tok.is_keyword,
            });
            self.last_output_from = from;
            self.last_start_offset = start_offset;
            let node = self.inp(input_id);
            node.next_out += 1;
            let finished = node.next_out == node.tokens.len();
            if finished {
                self.output[from as usize].next_out += 1;
                if self.output[from as usize].next_out == inputs.len() {
                    self.free_before();
                }
            }
            return true;
        }
        false
    }

    fn recover_from_hole(&mut self, start_offset: i64, pos_inc: i64) -> i64 {
        let from = self.input_from;
        self.inp(from).node = from;
        let previous = from - pos_inc;
        let out_index = if previous >= 0 {
            let min_to = self.inp(previous).min_to;
            if min_to < from {
                self.inp(min_to).output_node + 1
            } else {
                self.max_pos()
            }
        } else {
            self.max_pos() + 1
        };
        self.inp(from).output_node = out_index;
        let out = self.outp(out_index);
        if out.node == -1 {
            out.node = out_index;
            out.start = start_offset;
        } else {
            out.start = start_offset.max(out.start);
        }
        out.inputs.push(from);
        out_index
    }

    fn run(mut self) -> Vec<FlatTok> {
        self.inp(0).node = 0;
        self.inp(0).output_node = 0;
        self.outp(0).node = 0;
        self.outp(0).inputs.push(0);
        self.outp(0).start = 0;
        let mut next_token = 0usize;
        loop {
            if self.release_buffered() {
                continue;
            }
            if self.done {
                break;
            }
            let Some(tok) = self.toks.get(next_token) else {
                self.done = true;
                continue;
            };
            let idx = next_token;
            next_token += 1;
            let pos_inc = i64::from(tok.pos_inc);
            let start_offset = i64::from(tok.start);
            let end_offset = i64::from(tok.end);
            let input_to = {
                self.input_from += pos_inc;
                self.input_from + i64::from(tok.pos_len)
            };
            let from = self.input_from;
            let src_node = self.inp(from).node;
            if src_node == -1 {
                self.recover_from_hole(start_offset, pos_inc);
            } else {
                let src_out = self.inp(from).output_node;
                let prev_out = self.inp(from - pos_inc).output_node;
                let prev_min_to = self.inp(from - pos_inc).min_to;
                let mut cur_out = src_out;
                if pos_inc > 1 && src_out - prev_out <= 1 && prev_min_to != from {
                    self.outp(src_out).inputs.retain(|n| *n != from);
                    self.inp(from).output_node = -1;
                    let prev_end = self.outp(src_out).end;
                    cur_out = self.recover_from_hole(start_offset, pos_inc);
                    self.outp(cur_out).end = prev_end;
                }
                let out = self.outp(cur_out);
                if out.start == -1 || start_offset > out.start {
                    out.start = start_offset.max(out.start);
                }
            }
            let src = self.inp(from);
            src.tokens.push(idx);
            src.max_to = src.max_to.max(input_to);
            src.min_to = src.min_to.min(input_to);
            let src_output = src.output_node;
            let dest = self.inp(input_to);
            if dest.node == -1 {
                dest.node = input_to;
            }
            let dest_output = dest.output_node;
            let output_end = src_output + 1;
            if output_end > dest_output {
                if dest_output != -1 {
                    self.outp(dest_output).inputs.retain(|n| *n != input_to);
                }
                self.outp(output_end).inputs.push(input_to);
                self.inp(input_to).output_node = output_end;
            }
            let dest_out = self.inp(input_to).output_node;
            let out_dest = self.outp(dest_out);
            if out_dest.end == -1 || end_offset < out_dest.end {
                out_dest.end = end_offset;
            }
        }
        self.out
    }
}

fn flatten_tokens(toks: &[FlatTok]) -> Vec<FlatTok> {
    Flattener {
        toks,
        input: Vec::new(),
        output: Vec::new(),
        input_from: -1,
        output_from: 0,
        last_output_from: -1,
        last_start_offset: 0,
        done: false,
        out: Vec::new(),
    }
    .run()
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
        let lens: Vec<_> = flat.iter_tokens().map(|t| t.pos_len).collect();
        assert_eq!(lens, vec![2, 1, 1]);
    }

    #[test]
    fn flatten_keeps_the_span_of_a_multi_word_synonym() {
        let mut graph = TokenBuffer::new();
        graph.push_token("my", 0, 2, 1, 1, TokenKind::Word);
        graph.push_token("cavy", 3, 13, 1, 2, TokenKind::Word);
        graph.push_token("guinea", 3, 9, 0, 1, TokenKind::Word);
        graph.push_token("pig", 10, 13, 1, 1, TokenKind::Word);
        graph.push_token("snores", 14, 20, 1, 1, TokenKind::Word);
        let mut flat = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(&FlattenGraphFilter::new(), &mut pending, &graph, &mut flat);
        let got: Vec<_> = flat
            .iter_tokens()
            .map(|t| {
                (
                    t.text.to_owned(),
                    t.pos_inc,
                    t.pos_len,
                    t.start_utf16,
                    t.end_utf16,
                )
            })
            .collect();
        let want: Vec<(String, u32, u32, u32, u32)> = vec![
            ("my".to_owned(), 1, 1, 0, 2),
            ("cavy".to_owned(), 1, 2, 3, 13),
            ("guinea".to_owned(), 0, 1, 3, 9),
            ("pig".to_owned(), 1, 1, 10, 13),
            ("snores".to_owned(), 1, 1, 14, 20),
        ];
        assert_eq!(got, want);
    }
}
