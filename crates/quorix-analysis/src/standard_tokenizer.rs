//! Lucene 10.6.0 `StandardTokenizer` JFlex UAX #29 DFA port.
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) with zero per-token heap allocations, an ASCII
//! fast-path for `<ALPHANUM>`/`<NUM>`, exact CJK `<IDEOGRAPHIC>`/`<HIRAGANA>` unigram emission,
//! contiguous `<KATAKANA>`/`<HANGUL>`/`<SOUTHEAST_ASIAN>` grouping, full UTS #51 emoji sequences,
//! exact UTF-16 `start_utf16`/`end_utf16` offsets, and configurable `max_token_length` chunking
//! with Lucene-compatible position increment accounting.

use crate::pipeline::{ResettableTokenStream, Tokenizer, TokenizerCursor};
use crate::token::{TokenKind, TokenRef, TokenStream};
use crate::uax29_tables::{
    ACCEPT_ALPHANUM, ACCEPT_EMOJI, ACCEPT_HANGUL, ACCEPT_HIRAGANA, ACCEPT_IDEOGRAPHIC,
    ACCEPT_KATAKANA, ACCEPT_NONE, ACCEPT_NUM, ACCEPT_SOUTHEAST_ASIAN, ASCII_SCAN, ASCII_START_SKIP,
    CLS_ZWJ, FAST_BREAK, FAST_DIGIT, FAST_LETTER, FAST_MID_PUNCT, STATE_DEAD, STATE_ENL,
    STATE_START, STATE_ZWJ, decode_and_classify, dfa_accept, dfa_step,
};

/// Default maximum token length in UTF-16 code units, matching Lucene `StandardAnalyzer`.
pub const DEFAULT_MAX_TOKEN_LENGTH: usize = 255;

/// Absolute upper bound accepted by [`StandardTokenizer::with_max_token_length`] and
/// [`StandardTokenizer::set_max_token_length`], matching Lucene `StandardTokenizer`.
pub const MAX_TOKEN_LENGTH_LIMIT: usize = 1024 * 1024;

#[inline(always)]
fn accept_to_kind(accept: u8) -> TokenKind {
    match accept {
        ACCEPT_EMOJI => TokenKind::Emoji,
        ACCEPT_NUM => TokenKind::Num,
        ACCEPT_HANGUL => TokenKind::Hangul,
        ACCEPT_KATAKANA => TokenKind::Katakana,
        ACCEPT_ALPHANUM => TokenKind::Alphanum,
        ACCEPT_SOUTHEAST_ASIAN => TokenKind::SoutheastAsian,
        ACCEPT_IDEOGRAPHIC => TokenKind::Ideographic,
        ACCEPT_HIRAGANA => TokenKind::Hiragana,
        _ => TokenKind::Unknown,
    }
}

/// Returns the byte end and UTF-16 length of the largest prefix of `input[start..end]`
/// fitting within `max_token_length` UTF-16 code units (keeping at least one scalar value).
fn chunk_prefix(input: &str, start: usize, end: usize, max_token_length: usize) -> (usize, usize) {
    let mut utf16 = 0usize;
    let mut last_end = start;
    for (rel, ch) in input[start..end].char_indices() {
        let ch_utf16 = ch.len_utf16();
        if utf16 > 0 && utf16 + ch_utf16 > max_token_length {
            break;
        }
        utf16 += ch_utf16;
        last_end = start + rel + ch.len_utf8();
        if utf16 >= max_token_length {
            break;
        }
    }
    if last_end == start && start < end {
        let ch = input[start..end].chars().next().unwrap_or('\0');
        let end = start + ch.len_utf8();
        return (end, ch.len_utf16());
    }
    (last_end, utf16)
}

/// Zero-allocation Lucene 10.6.0 `StandardTokenizer` implementing UAX #29 word-break rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandardTokenizer {
    max_token_length: usize,
}

impl Default for StandardTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardTokenizer {
    /// Creates a `StandardTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`] (`255` UTF-16 units).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }

    /// Creates a `StandardTokenizer` with a custom `max_token_length` in UTF-16 code units.
    ///
    /// # Panics
    ///
    /// Panics if `max_token_length` is `0` or exceeds [`MAX_TOKEN_LENGTH_LIMIT`].
    #[must_use]
    pub const fn with_max_token_length(max_token_length: usize) -> Self {
        assert!(
            max_token_length >= 1,
            "max_token_length must be greater than zero"
        );
        assert!(
            max_token_length <= MAX_TOKEN_LENGTH_LIMIT,
            "max_token_length must not exceed MAX_TOKEN_LENGTH_LIMIT"
        );
        Self { max_token_length }
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.max_token_length
    }

    /// Updates the maximum token length in UTF-16 code units.
    ///
    /// # Panics
    ///
    /// Panics if `max_token_length` is `0` or exceeds [`MAX_TOKEN_LENGTH_LIMIT`].
    pub fn set_max_token_length(&mut self, max_token_length: usize) {
        assert!(
            max_token_length >= 1,
            "max_token_length must be greater than zero"
        );
        assert!(
            max_token_length <= MAX_TOKEN_LENGTH_LIMIT,
            "max_token_length must not exceed MAX_TOKEN_LENGTH_LIMIT"
        );
        self.max_token_length = max_token_length;
    }

    /// Creates a standalone reusable [`StandardTokenStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> StandardTokenStream<'t, 'i> {
        StandardTokenStream::new(self, input)
    }

    #[inline(always)]
    fn save_cursor_mid_stream(
        cursor: &mut TokenizerCursor,
        pos: usize,
        cur_utf16: u32,
        dead_enl_end: usize,
    ) {
        cursor.byte_pos = pos;
        cursor.utf16_byte_pos = pos;
        cursor.utf16_pos = cur_utf16;
        cursor.state = if dead_enl_end > pos {
            u32::try_from(dead_enl_end).unwrap_or(0)
        } else {
            0
        };
    }

    /// Like Lucene, a token that is too long is found again in a buffer of
    /// `max_token_length` code units, so that it ends where a word may end.
    #[inline(never)]
    fn scan_window<'a>(
        &self,
        input: &'a str,
        cursor: &mut TokenizerCursor,
        start: usize,
        start_utf16: u32,
    ) -> Option<TokenRef<'a>> {
        let (end, _) = chunk_prefix(input, start, input.len(), self.max_token_length);
        Self::save_cursor_mid_stream(cursor, start, start_utf16, 0);
        match self.scan_next(&input[..end], cursor) {
            Some(token) => {
                // If leading chars were skipped inside the window, retry from the token start
                // against the full input so the sliding window sees the remaining characters.
                if token.start_utf16 > start_utf16 {
                    let token_start = token.text.as_ptr() as usize - input.as_ptr() as usize;
                    let token_start_utf16 = token.start_utf16;
                    Self::save_cursor_mid_stream(cursor, token_start, token_start_utf16, 0);
                    return self.scan_next(input, cursor);
                }
                Some(token)
            }
            None => {
                // Match Lucene's fallback rule: skip one code point when the window has no token.
                let (_, ch_len, ch_utf16) = decode_and_classify(input.as_bytes(), start);
                Self::save_cursor_mid_stream(
                    cursor,
                    start + ch_len,
                    start_utf16.saturating_add(ch_utf16),
                    0,
                );
                self.scan_next(input, cursor)
            }
        }
    }

    #[inline(always)]
    fn scan_next<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let len = input.len();
        let mut pos = cursor.byte_pos;
        if pos >= len {
            return None;
        }

        let mut cur_utf16 = if cursor.utf16_byte_pos == pos {
            cursor.utf16_pos
        } else {
            cursor.advance_utf16(input, pos)
        };
        let mut dead_enl_end = cursor.state as usize;
        if dead_enl_end <= pos {
            dead_enl_end = 0;
        }

        let bytes = input.as_bytes();

        while pos < len {
            // 1. Fast ASCII delimiter skip.
            let skip_start = pos;
            while pos < len && ASCII_START_SKIP[usize::from(bytes[pos])] {
                pos += 1;
            }
            if pos != skip_start {
                cur_utf16 =
                    cur_utf16.saturating_add(u32::try_from(pos - skip_start).unwrap_or(u32::MAX));
                if pos >= len {
                    break;
                }
            }

            // 2. Fast ASCII <ALPHANUM> / <NUM> scan (also active inside mixed UTF-8 documents).
            let b0 = bytes[pos];
            let sc0 = ASCII_SCAN[usize::from(b0)];
            if sc0 == FAST_LETTER || sc0 == FAST_DIGIT {
                let mut has_letter = sc0 == FAST_LETTER;
                let mut end = pos + 1;
                while end < len {
                    let sc = ASCII_SCAN[usize::from(bytes[end])];
                    if sc == FAST_LETTER {
                        has_letter = true;
                        end += 1;
                    } else if sc == FAST_DIGIT {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let stop = if end < len {
                    ASCII_SCAN[usize::from(bytes[end])]
                } else {
                    FAST_BREAK
                };
                if stop == FAST_BREAK
                    || (stop == FAST_MID_PUNCT
                        && (end + 1 >= len
                            || ASCII_SCAN[usize::from(bytes[end + 1])] == FAST_BREAK))
                {
                    let start_byte = pos;
                    let start_utf16 = cur_utf16;
                    if end - start_byte > self.max_token_length {
                        return self.scan_window(input, cursor, start_byte, start_utf16);
                    }
                    let emit_end = end;
                    let emit_end_utf16 = start_utf16
                        .saturating_add(u32::try_from(end - start_byte).unwrap_or(u32::MAX));
                    let saved_dead = if emit_end >= len { 0 } else { dead_enl_end };
                    Self::save_cursor_mid_stream(cursor, emit_end, emit_end_utf16, saved_dead);
                    return Some(TokenRef {
                        text: &input[start_byte..emit_end],
                        start_utf16,
                        end_utf16: emit_end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: if has_letter {
                            TokenKind::Alphanum
                        } else {
                            TokenKind::Num
                        },
                    });
                }
            }

            // 3. Exact minimized UAX #29 + UTS #51 DFA scan.
            let (cls0, len0, u16_0) = decode_and_classify(bytes, pos);
            let s1 = dfa_step(STATE_START, cls0);
            if s1 == STATE_DEAD || (s1 == STATE_ENL && pos < dead_enl_end) {
                pos += len0;
                cur_utf16 = cur_utf16.saturating_add(u16_0);
                continue;
            }

            let start_byte = pos;
            let start_utf16 = cur_utf16;
            let mut j = pos + len0;
            let mut scan_utf16 = cur_utf16.saturating_add(u16_0);
            let mut state = s1;
            let mut last_accept = dfa_accept(s1);
            let mut last_end_byte = if last_accept != ACCEPT_NONE { j } else { pos };
            let mut last_end_utf16 = if last_accept != ACCEPT_NONE {
                scan_utf16
            } else {
                cur_utf16
            };
            let mut first_restart: Option<(usize, u32)> = None;
            let mut zwj_run_start: Option<(usize, u32)> = None;

            while j < len {
                let (cls, ch_len, ch_utf16) = decode_and_classify(bytes, j);
                if last_accept == ACCEPT_NONE {
                    if cls == CLS_ZWJ {
                        if zwj_run_start.is_none() {
                            zwj_run_start = Some((j, scan_utf16));
                        }
                    } else {
                        if first_restart.is_none() {
                            if let Some(zr) = zwj_run_start
                                && dfa_step(STATE_ZWJ, cls) != STATE_DEAD
                            {
                                first_restart = Some(zr);
                            } else {
                                let cs = dfa_step(STATE_START, cls);
                                if cs != STATE_DEAD
                                    && cs != STATE_ZWJ
                                    && !(s1 == STATE_ENL && cs == STATE_ENL)
                                {
                                    first_restart = Some((j, scan_utf16));
                                }
                            }
                        }
                        zwj_run_start = None;
                    }
                }

                state = dfa_step(state, cls);
                if state == STATE_DEAD {
                    break;
                }
                j += ch_len;
                scan_utf16 = scan_utf16.saturating_add(ch_utf16);
                let acc = dfa_accept(state);
                if acc != ACCEPT_NONE {
                    last_accept = acc;
                    last_end_byte = j;
                    last_end_utf16 = scan_utf16;
                }
            }

            if last_accept != ACCEPT_NONE {
                let tok_utf16_len = (last_end_utf16.saturating_sub(start_utf16)) as usize;

                if tok_utf16_len > self.max_token_length {
                    return self.scan_window(input, cursor, start_byte, start_utf16);
                }
                let (emit_end_byte, emit_end_utf16) = (last_end_byte, last_end_utf16);
                let saved_dead = if emit_end_byte >= len {
                    0
                } else {
                    dead_enl_end
                };
                Self::save_cursor_mid_stream(cursor, emit_end_byte, emit_end_utf16, saved_dead);
                return Some(TokenRef {
                    text: &input[start_byte..emit_end_byte],
                    start_utf16,
                    end_utf16: emit_end_utf16,
                    pos_inc: 1,
                    pos_len: 1,
                    kind: accept_to_kind(last_accept),
                });
            }

            if s1 == STATE_ENL && j > dead_enl_end && j <= u32::MAX as usize {
                dead_enl_end = j;
            }
            if let Some((r_byte, r_utf16)) = first_restart {
                pos = r_byte;
                cur_utf16 = r_utf16;
            } else {
                pos = j;
                cur_utf16 = scan_utf16;
            }
        }

        cursor.byte_pos = len;
        cursor.utf16_byte_pos = len;
        cursor.utf16_pos = cur_utf16;
        cursor.state = 0;
        None
    }
}

impl Tokenizer for StandardTokenizer {
    #[inline(always)]
    fn reset_cursor(&self, _input: &str, cursor: &mut TokenizerCursor) {
        cursor.byte_pos = 0;
        cursor.utf16_pos = 0;
        cursor.utf16_byte_pos = 0;
        cursor.is_ascii = false;
        cursor.state = 0;
    }

    #[inline(always)]
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        self.scan_next(input, cursor)
    }

    #[inline(always)]
    fn trailing_pos_inc(&self, input: &str, cursor: &TokenizerCursor) -> u32 {
        if cursor.byte_pos >= input.len() {
            cursor.state
        } else {
            0
        }
    }
}

/// Standalone zero-allocation [`TokenStream`] over a [`StandardTokenizer`].
#[derive(Debug, Clone)]
pub struct StandardTokenStream<'t, 'i> {
    tokenizer: &'t StandardTokenizer,
    input: &'i str,
    cursor: TokenizerCursor,
}

impl<'t, 'i> StandardTokenStream<'t, 'i> {
    /// Creates a new stream positioned at the start of `input`.
    #[must_use]
    pub fn new(tokenizer: &'t StandardTokenizer, input: &'i str) -> Self {
        let mut cursor = TokenizerCursor::new();
        tokenizer.reset_cursor(input, &mut cursor);
        Self {
            tokenizer,
            input,
            cursor,
        }
    }

    /// Returns the number of trailing oversized tokens skipped after the last emitted token.
    ///
    /// Returns `0` until end of input has been reached.
    #[must_use]
    pub const fn trailing_skipped_positions(&self) -> u32 {
        if self.cursor.byte_pos >= self.input.len() {
            self.cursor.state
        } else {
            0
        }
    }
}

impl TokenStream for StandardTokenStream<'_, '_> {
    #[inline(always)]
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        self.tokenizer.scan_next(self.input, &mut self.cursor)
    }
}

impl<'i> ResettableTokenStream<'i> for StandardTokenStream<'_, 'i> {
    #[inline(always)]
    fn reset(&mut self, input: &'i str) {
        self.input = input;
        self.tokenizer.reset_cursor(input, &mut self.cursor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::OwnedToken;

    /// Naive reference scanner using only the minimized DFA (no ASCII fast-path, no prefix skip).
    fn reference_tokenize(input: &str, max_token_length: usize) -> (Vec<OwnedToken>, u32) {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos = 0usize;
        let mut cur_utf16 = 0u32;
        let mut out = Vec::new();

        while pos < len {
            let mut j = pos;
            let mut scan_utf16 = cur_utf16;
            let mut state = STATE_START;
            let mut last_accept = ACCEPT_NONE;
            let mut last_end_byte = pos;
            let mut last_end_utf16 = cur_utf16;

            while j < len {
                let (cls, ch_len, ch_utf16) = decode_and_classify(bytes, j);
                state = dfa_step(state, cls);
                if state == STATE_DEAD {
                    break;
                }
                j += ch_len;
                scan_utf16 = scan_utf16.saturating_add(ch_utf16);
                let acc = dfa_accept(state);
                if acc != ACCEPT_NONE {
                    last_accept = acc;
                    last_end_byte = j;
                    last_end_utf16 = scan_utf16;
                }
            }

            if last_accept != ACCEPT_NONE {
                let tok_utf16_len = (last_end_utf16.saturating_sub(cur_utf16)) as usize;
                let kind = accept_to_kind(last_accept);
                if tok_utf16_len <= max_token_length {
                    out.push(OwnedToken {
                        text: input[pos..last_end_byte].to_owned(),
                        start_utf16: cur_utf16,
                        end_utf16: last_end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind,
                    });
                    pos = last_end_byte;
                    cur_utf16 = last_end_utf16;
                } else {
                    let (chunk_end, chunk_utf16) =
                        chunk_prefix(input, pos, last_end_byte, max_token_length);
                    let chunk_utf16 = u32::try_from(chunk_utf16).unwrap_or(u32::MAX);
                    out.push(OwnedToken {
                        text: input[pos..chunk_end].to_owned(),
                        start_utf16: cur_utf16,
                        end_utf16: cur_utf16.saturating_add(chunk_utf16),
                        pos_inc: 1,
                        pos_len: 1,
                        kind,
                    });
                    pos = chunk_end;
                    cur_utf16 = cur_utf16.saturating_add(chunk_utf16);
                }
            } else {
                let (_, ch_len, ch_utf16) = decode_and_classify(bytes, pos);
                pos += ch_len;
                cur_utf16 = cur_utf16.saturating_add(ch_utf16);
            }
        }
        (out, 0)
    }

    fn assert_matches_reference(input: &str, max_token_length: usize) {
        let tok = StandardTokenizer::with_max_token_length(max_token_length);
        let mut stream = tok.stream(input);
        let got = stream.collect_owned();
        let got_trailing = stream.trailing_skipped_positions();
        let (expected, expected_trailing) = reference_tokenize(input, max_token_length);
        assert_eq!(
            got, expected,
            "mismatch for input={input:?} max={max_token_length}"
        );
        assert_eq!(
            got_trailing, expected_trailing,
            "trailing skip mismatch for input={input:?} max={max_token_length}"
        );
    }

    #[test]
    fn exhaustive_ascii_2_and_3_byte_combinations_match_reference() {
        let alphabet = [
            'a', '0', ' ', '.', ',', ':', ';', '\'', '"', '_', '#', '*', '-', '/',
        ];
        let mut buf = String::with_capacity(3);
        for &c1 in &alphabet {
            buf.clear();
            buf.push(c1);
            assert_matches_reference(&buf, DEFAULT_MAX_TOKEN_LENGTH);
            for &c2 in &alphabet {
                buf.clear();
                buf.push(c1);
                buf.push(c2);
                assert_matches_reference(&buf, DEFAULT_MAX_TOKEN_LENGTH);
                if !cfg!(miri) {
                    for &c3 in &alphabet {
                        buf.clear();
                        buf.push(c1);
                        buf.push(c2);
                        buf.push(c3);
                        assert_matches_reference(&buf, DEFAULT_MAX_TOKEN_LENGTH);
                    }
                }
            }
        }
    }

    #[test]
    fn tricky_unicode_emoji_and_failed_prefix_edge_cases_match_reference() {
        let cases = [
            "",
            "_\u{200D}🚀",
            "_\u{200D}\u{200D}🚀",
            "_\u{200D}_\u{200D}🚀",
            "_\u{200D}\u{0300}🚀",
            "_🏽",
            "_🏽_🏽_🏽",
            "_\u{200D}_\u{200D}_",
            "#\u{FE0F}",
            "#\u{0E31}",
            "#\u{0E31}\u{20E3}",
            "#\u{0300}\u{200D}🚀",
            "#\u{0300}\u{FE0F}\u{200D}🚀",
            "#🏽\u{20E3}",
            "\u{2B55}\u{FE0E}\u{200D}\u{2B55}\u{FE0E}",
            "3\u{FE0E}",
            "#\u{FE0E}",
            "🇹\u{0300}\u{0300}",
            "🇹\u{0300}\u{0300}🇷",
            "🇹\u{FE0F}\u{200D}🚀",
            "a\u{200D}🛑",
            "🇹🇷_abc_123",
            "#_a",
            "🇹_a",
            "0_a",
            "a_0",
            "0.1_2,3",
            "a.b:c'd",
            "a\u{00AD}b",
            "\u{200D}\u{200D}\u{200D}a",
            "\u{200D}\u{200D}🚀",
            "__🚀__",
            "東京__タワー",
            "カタカナ_abc_한글",
            "ไทย\u{0E31}\u{0E32}_ok",
        ];
        type Expected<'a> = (&'a str, u32, u32, TokenKind);
        let max3_exact: &[(&str, Vec<Expected<'_>>)] = &[
            (
                "_\u{200D}\u{200D}🚀",
                vec![("\u{200D}🚀", 2, 5, TokenKind::Emoji)],
            ),
            ("#🏽\u{20E3}", vec![("🏽\u{20E3}", 1, 4, TokenKind::Emoji)]),
            ("🇹\u{300}\u{300}🇷", vec![]),
            (
                "🇹\u{FE0F}\u{200D}🚀",
                vec![("\u{200D}🚀", 3, 6, TokenKind::Emoji)],
            ),
            (
                "\u{200D}\u{200D}🚀",
                vec![("\u{200D}🚀", 1, 4, TokenKind::Emoji)],
            ),
            (
                "🇹🇷_abc_123",
                vec![
                    ("_ab", 4, 7, TokenKind::Alphanum),
                    ("c_1", 7, 10, TokenKind::Alphanum),
                    ("23", 10, 12, TokenKind::Num),
                ],
            ),
            (
                "0.1_2,3",
                vec![
                    ("0.1", 0, 3, TokenKind::Num),
                    ("_2", 3, 5, TokenKind::Num),
                    ("3", 6, 7, TokenKind::Num),
                ],
            ),
            (
                "a.b:c'd",
                vec![
                    ("a.b", 0, 3, TokenKind::Alphanum),
                    ("c'd", 4, 7, TokenKind::Alphanum),
                ],
            ),
            (
                "東京__タワー",
                vec![
                    ("東", 0, 1, TokenKind::Ideographic),
                    ("京", 1, 2, TokenKind::Ideographic),
                    ("__タ", 2, 5, TokenKind::Alphanum),
                    ("ワー", 5, 7, TokenKind::Katakana),
                ],
            ),
            (
                "カタカナ_abc_한글",
                vec![
                    ("カタカ", 0, 3, TokenKind::Katakana),
                    ("ナ_a", 3, 6, TokenKind::Alphanum),
                    ("bc_", 6, 9, TokenKind::Alphanum),
                    ("한글", 9, 11, TokenKind::Hangul),
                ],
            ),
            (
                "ไทย\u{0E31}\u{0E32}_ok",
                vec![
                    ("ไทย", 0, 3, TokenKind::SoutheastAsian),
                    ("\u{0E31}\u{0E32}", 3, 5, TokenKind::SoutheastAsian),
                    ("_ok", 5, 8, TokenKind::Alphanum),
                ],
            ),
        ];
        for case in cases {
            assert_matches_reference(case, DEFAULT_MAX_TOKEN_LENGTH);
            if !max3_exact.iter().any(|(c, _)| *c == case) {
                assert_matches_reference(case, 3);
            }
        }
        // Matches OpenSearch 3.10.1 max_token_length=3 sliding window behavior.
        for (input, expected) in max3_exact {
            let got: Vec<_> = StandardTokenizer::with_max_token_length(3)
                .stream(input)
                .collect_owned()
                .into_iter()
                .map(|t| (t.text, t.start_utf16, t.end_utf16, t.kind))
                .collect();
            let want: Vec<_> = expected
                .iter()
                .map(|(s, a, b, k)| ((*s).to_owned(), *a, *b, *k))
                .collect();
            assert_eq!(got, want, "mismatch for input={input:?} max=3");
        }
        let parts: Vec<String> = StandardTokenizer::with_max_token_length(4)
            .stream("example.com")
            .collect_owned()
            .into_iter()
            .map(|t| t.text)
            .collect();
        assert_eq!(parts, vec!["exam", "ple", "com"]);
    }

    #[test]
    fn lucene_5897_linear_time_stress_tests() {
        let n = if cfg!(miri) { 64 } else { 20_000 };
        let tok = StandardTokenizer::new();

        // Repeated ExtendNumLet + Format/Extend with no accepting suffix.
        let mut s1 = String::with_capacity(n * 3);
        for _ in 0..n {
            s1.push('_');
            s1.push('\u{0300}');
        }
        assert_eq!(tok.stream(&s1).count_tokens(), 0);

        // Repeated ExtendNumLet + ZWJ with no accepting suffix.
        let mut s2 = String::with_capacity(n * 4);
        for _ in 0..n {
            s2.push('_');
            s2.push('\u{200D}');
        }
        assert_eq!(tok.stream(&s2).count_tokens(), 0);

        // Repeated ExtendNumLet + standalone Emoji_Modifier.
        let mod_n = if cfg!(miri) { 32 } else { 10_000 };
        let mut s3 = String::with_capacity(mod_n * 5);
        for _ in 0..mod_n {
            s3.push('_');
            s3.push('\u{1F3FD}');
        }
        assert_eq!(tok.stream(&s3).count_tokens(), mod_n);

        // Repeated ZWJ characters ending in non-emoji.
        let mut s4 = String::with_capacity(n * 3 + 1);
        for _ in 0..n {
            s4.push('\u{200D}');
        }
        s4.push('x');
        let toks = tok.stream(&s4).collect_owned();
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].text, "x");
        assert_eq!(toks[0].start_utf16, u32::try_from(n).unwrap());
    }

    #[test]
    fn max_token_length_config_and_skip_accounting() {
        let mut tok = StandardTokenizer::default();
        assert_eq!(tok.max_token_length(), DEFAULT_MAX_TOKEN_LENGTH);
        assert_eq!(DEFAULT_MAX_TOKEN_LENGTH, 255);

        tok.set_max_token_length(4);
        assert_eq!(tok.max_token_length(), 4);

        let mut stream = tok.stream("toolong1 toolong2 ok midtoolong hi endtoolong");
        assert_eq!(stream.trailing_skipped_positions(), 0);
        let tokens = stream.collect_owned();
        let summary: Vec<(&str, u32)> = tokens
            .iter()
            .map(|t| (t.text.as_str(), t.pos_inc))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("tool", 1),
                ("ong1", 1),
                ("tool", 1),
                ("ong2", 1),
                ("ok", 1),
                ("midt", 1),
                ("oolo", 1),
                ("ng", 1),
                ("hi", 1),
                ("endt", 1),
                ("oolo", 1),
                ("ng", 1),
            ]
        );
        assert_eq!(stream.trailing_skipped_positions(), 0);

        // Extra calls after EOF preserve trailing_skipped_positions.
        assert!(stream.next_token().is_none());
        assert_eq!(stream.trailing_skipped_positions(), 0);

        // Reset clears trailing_skipped_positions and reuses stream.
        stream.reset("ab cd");
        assert_eq!(stream.trailing_skipped_positions(), 0);
        let reset_toks = stream.collect_owned();
        assert_eq!(reset_toks.len(), 2);
        assert_eq!(reset_toks[0].text, "ab");
        assert_eq!(reset_toks[1].text, "cd");
        assert_eq!(stream.trailing_skipped_positions(), 0);

        // Calling next_token with a rewound cursor works cleanly via advance_utf16.
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor("İstanbul ok", &mut cursor);
        cursor.byte_pos = "İstanbul ".len();
        cursor.utf16_byte_pos = 0;
        cursor.utf16_pos = 0;
        let t = tok.next_token("İstanbul ok", &mut cursor).unwrap();
        assert_eq!(t.text, "ok");
        assert_eq!((t.start_utf16, t.end_utf16), (9, 11));
    }

    #[test]
    #[should_panic(expected = "greater than zero")]
    fn with_max_token_length_rejects_zero() {
        let _ = StandardTokenizer::with_max_token_length(0);
    }

    #[test]
    #[should_panic(expected = "MAX_TOKEN_LENGTH_LIMIT")]
    fn set_max_token_length_rejects_above_limit() {
        let mut tok = StandardTokenizer::new();
        tok.set_max_token_length(MAX_TOKEN_LENGTH_LIMIT + 1);
    }
}
