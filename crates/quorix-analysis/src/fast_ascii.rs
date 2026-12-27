//! Safe table-based ASCII fast path for `StandardTokenizer` and fused root-lowercase execution,
//! delegating to the isolated AArch64 NEON 16-byte kernel in `simd_ascii` when available.

use crate::pipeline::{TokenFilter, TokenizerCursor};
use crate::standard_tokenizer::StandardTokenizer;
use crate::token::{TokenKind, TokenRef};
use crate::uax29_tables::{
    ASCII_SCAN, ASCII_START_SKIP, FAST_BREAK, FAST_DIGIT, FAST_LETTER, FAST_MID_PUNCT,
};

#[inline(always)]
fn save_cursor<const TRACK_UTF16: bool>(
    cursor: &mut TokenizerCursor,
    pos: usize,
    cur_utf16: u32,
    dead_enl_end: usize,
    len: usize,
) {
    cursor.byte_pos = pos;
    cursor.utf16_byte_pos = pos;
    if TRACK_UTF16 {
        cursor.utf16_pos = cur_utf16;
    }
    cursor.state = if pos < len && dead_enl_end > pos {
        u32::try_from(dead_enl_end).unwrap_or(0)
    } else {
        0
    };
}

#[inline(always)]
fn lowercase_ascii_into<'b>(src: &[u8], buf: &'b mut String) -> &'b str {
    buf.clear();
    let len = src.len();
    // Convert each ASCII byte in a single pass via a small stack buffer for typical tokens
    // (`<= 64` bytes), falling back to `make_ascii_lowercase` for longer spans.
    if len <= 64 {
        let mut tmp = [0u8; 64];
        for (dst, &b) in tmp[..len].iter_mut().zip(src) {
            *dst = b.to_ascii_lowercase();
        }
        if let Ok(s) = std::str::from_utf8(&tmp[..len]) {
            buf.push_str(s);
            return buf.as_str();
        }
    }
    if let Ok(s) = std::str::from_utf8(src) {
        buf.push_str(s);
        buf.make_ascii_lowercase();
    }
    buf.as_str()
}

#[cold]
fn lowercase_fallback_into<'b>(
    text: &str,
    pos: usize,
    buf: &'b mut String,
    lc_filter: &dyn TokenFilter,
) -> &'b str {
    buf.clear();
    if text[pos..].is_ascii() {
        buf.push_str(text);
        buf[pos..].make_ascii_lowercase();
    } else {
        buf.reserve(text.len());
        buf.push_str(&text[..pos]);
        lc_filter.lowercase_root_tail_into(&text[pos..], buf);
    }
    buf.as_str()
}

#[inline(always)]
pub(crate) fn lowercase_general<'a, 'b>(
    text: &'a str,
    buf: &'b mut String,
    lc_filter: &dyn TokenFilter,
) -> &'b str
where
    'a: 'b,
{
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 0x80 || b.is_ascii_uppercase() {
            return lowercase_fallback_into(text, i, buf, lc_filter);
        }
    }
    text
}

/// Scans the next token from `input` without lowercasing (used by `StandardTokenizer::stream`).
#[inline(always)]
pub(crate) fn scan_standard_next<'a, const TRACK_UTF16: bool>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    max_token_length: usize,
) -> Option<TokenRef<'a>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos = cursor.byte_pos;
    if pos >= len {
        return None;
    }
    let mut cur_utf16 = if TRACK_UTF16 {
        if cursor.utf16_byte_pos == pos {
            cursor.utf16_pos
        } else {
            cursor.advance_utf16(input, pos)
        }
    } else {
        0
    };
    let mut dead_enl_end = cursor.state as usize;
    if dead_enl_end <= pos {
        dead_enl_end = 0;
    }

    let skip_start = pos;
    while pos < len && ASCII_START_SKIP[usize::from(bytes[pos])] {
        pos += 1;
    }
    if pos != skip_start {
        if TRACK_UTF16 {
            cur_utf16 =
                cur_utf16.saturating_add(u32::try_from(pos - skip_start).unwrap_or(u32::MAX));
        }
        if pos >= len {
            save_cursor::<TRACK_UTF16>(cursor, len, cur_utf16, 0, len);
            return None;
        }
    }

    let b0 = bytes[pos];
    let sc0 = ASCII_SCAN[usize::from(b0)];
    if sc0 == FAST_LETTER || sc0 == FAST_DIGIT {
        let mut kind_bits = sc0;
        let start = pos;
        let mut end = pos + 1;
        // One byte over the limit decides that a window is needed. Reading to the end of a long
        // word would repeat work for every window.
        let scan_end = len.min(end.saturating_add(max_token_length));
        while end < scan_end {
            let sc = ASCII_SCAN[usize::from(bytes[end])];
            if !matches!(sc, FAST_LETTER | FAST_DIGIT) {
                break;
            }
            kind_bits |= sc;
            end += 1;
        }
        if end - start > max_token_length {
            return StandardTokenizer::with_max_token_length(max_token_length).scan_window_at(
                input,
                cursor,
                start,
                cur_utf16,
                dead_enl_end,
            );
        }
        let has_letter = (kind_bits & FAST_LETTER) != 0;
        let stop = if end < len {
            ASCII_SCAN[usize::from(bytes[end])]
        } else {
            FAST_BREAK
        };
        if stop == FAST_BREAK
            || (stop == FAST_MID_PUNCT
                && (end + 1 >= len || ASCII_SCAN[usize::from(bytes[end + 1])] == FAST_BREAK))
        {
            let end_utf16 = if TRACK_UTF16 {
                cur_utf16.saturating_add(u32::try_from(end - start).unwrap_or(u32::MAX))
            } else {
                0
            };
            save_cursor::<TRACK_UTF16>(cursor, end, end_utf16, dead_enl_end, len);
            return Some(TokenRef {
                text: &input[start..end],
                start_utf16: cur_utf16,
                end_utf16,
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

    let dfa_u16 = if TRACK_UTF16 { cur_utf16 } else { 0 };
    StandardTokenizer::with_max_token_length(max_token_length).scan_dfa_at(
        input,
        cursor,
        pos,
        dfa_u16,
        dead_enl_end,
    )
}

/// Safe fused table scan + lowercase for a single token.
#[inline(always)]
pub(crate) fn scan_table_next<'a, 'b, const TRACK_UTF16: bool>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    buf: &'b mut String,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
) -> Option<TokenRef<'b>>
where
    'a: 'b,
{
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos = cursor.byte_pos;
    if pos >= len {
        return None;
    }
    let mut cur_utf16 = if TRACK_UTF16 {
        if cursor.utf16_byte_pos == pos {
            cursor.utf16_pos
        } else {
            cursor.advance_utf16(input, pos)
        }
    } else {
        0
    };
    let mut dead_enl_end = cursor.state as usize;
    if dead_enl_end <= pos {
        dead_enl_end = 0;
    }

    let skip_start = pos;
    while pos < len && ASCII_START_SKIP[usize::from(bytes[pos])] {
        pos += 1;
    }
    if pos != skip_start {
        if TRACK_UTF16 {
            cur_utf16 =
                cur_utf16.saturating_add(u32::try_from(pos - skip_start).unwrap_or(u32::MAX));
        }
        if pos >= len {
            save_cursor::<TRACK_UTF16>(cursor, len, cur_utf16, 0, len);
            return None;
        }
    }

    let b0 = bytes[pos];
    let sc0 = ASCII_SCAN[usize::from(b0)];
    if sc0 == FAST_LETTER || sc0 == FAST_DIGIT {
        let mut has_letter = sc0 == FAST_LETTER;
        // Bit 5 (0x20) is 1 for all lowercase letters and digits, 0 for all uppercase ASCII letters.
        let mut lower_bit = b0 & 0x20;
        let start = pos;
        let mut end = pos + 1;
        let scan_end = len.min(end.saturating_add(max_token_length));
        while end < scan_end {
            let b = bytes[end];
            let sc = ASCII_SCAN[usize::from(b)];
            if sc == FAST_LETTER {
                has_letter = true;
                lower_bit &= b;
                end += 1;
            } else if sc == FAST_DIGIT {
                end += 1;
            } else {
                break;
            }
        }
        if end - start > max_token_length {
            let dfa_u16 = if TRACK_UTF16 { cur_utf16 } else { 0 };
            let mut tok = StandardTokenizer::with_max_token_length(max_token_length)
                .scan_window_at(input, cursor, start, dfa_u16, dead_enl_end)?;
            tok.text = lowercase_general(tok.text, buf, lc_filter);
            return Some(tok);
        }
        let stop = if end < len {
            ASCII_SCAN[usize::from(bytes[end])]
        } else {
            FAST_BREAK
        };
        if stop == FAST_BREAK
            || (stop == FAST_MID_PUNCT
                && (end + 1 >= len || ASCII_SCAN[usize::from(bytes[end + 1])] == FAST_BREAK))
        {
            let end_utf16 = if TRACK_UTF16 {
                cur_utf16.saturating_add(u32::try_from(end - start).unwrap_or(u32::MAX))
            } else {
                0
            };
            save_cursor::<TRACK_UTF16>(cursor, end, end_utf16, dead_enl_end, len);
            let text = if lower_bit != 0 {
                &input[start..end]
            } else {
                lowercase_ascii_into(&bytes[start..end], buf)
            };
            return Some(TokenRef {
                text,
                start_utf16: cur_utf16,
                end_utf16,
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

    let dfa_u16 = if TRACK_UTF16 { cur_utf16 } else { 0 };
    let mut tok = StandardTokenizer::with_max_token_length(max_token_length).scan_dfa_at(
        input,
        cursor,
        pos,
        dfa_u16,
        dead_enl_end,
    )?;
    tok.text = lowercase_general(tok.text, buf, lc_filter);
    Some(tok)
}

/// Fused `StandardTokenizer` + root lowercase next-token entrypoint.
#[inline(always)]
pub(crate) fn next_standard_lowercase<'a, 'b, const TRACK_UTF16: bool>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    buf: &'b mut String,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    fast_block: &'b mut crate::simd_ascii::FastBlockState,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
) -> Option<TokenRef<'b>>
where
    'a: 'b,
{
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    {
        crate::simd_ascii::next_standard_lowercase_simd::<TRACK_UTF16>(
            input,
            cursor,
            buf,
            fast_block,
            max_token_length,
            lc_filter,
        )
    }
    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
    {
        scan_table_next::<TRACK_UTF16>(input, cursor, buf, max_token_length, lc_filter)
    }
}

/// Safe fused table loop starting at `(pos, cur_utf16, dead_enl_end)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_for_each_table_from<const TRACK_UTF16: bool, E, F>(
    input: &str,
    mut pos: usize,
    mut cur_utf16: u32,
    mut dead_enl_end: usize,
    buf: &mut String,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
    mut visit: F,
) -> Result<u32, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut cursor = TokenizerCursor::new();
    let tokenizer = StandardTokenizer::with_max_token_length(max_token_length);

    while pos < len {
        let skip_start = pos;
        while pos < len && ASCII_START_SKIP[usize::from(bytes[pos])] {
            pos += 1;
        }
        if pos != skip_start {
            if TRACK_UTF16 {
                cur_utf16 =
                    cur_utf16.saturating_add(u32::try_from(pos - skip_start).unwrap_or(u32::MAX));
            }
            if pos >= len {
                return Ok(0);
            }
        }

        let b0 = bytes[pos];
        let sc0 = ASCII_SCAN[usize::from(b0)];
        if sc0 == FAST_LETTER || sc0 == FAST_DIGIT {
            let mut has_letter = sc0 == FAST_LETTER;
            let mut lower_bit = b0 & 0x20;
            let start = pos;
            let mut end = pos + 1;
            let scan_end = len.min(end.saturating_add(max_token_length));
            while end < scan_end {
                let b = bytes[end];
                let sc = ASCII_SCAN[usize::from(b)];
                if sc == FAST_LETTER {
                    has_letter = true;
                    lower_bit &= b;
                    end += 1;
                } else if sc == FAST_DIGIT {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start > max_token_length {
                let dfa_u16 = if TRACK_UTF16 { cur_utf16 } else { 0 };
                let Some(mut tok) =
                    tokenizer.scan_window_at(input, &mut cursor, start, dfa_u16, dead_enl_end)
                else {
                    return Ok(cursor.state);
                };
                tok.text = lowercase_general(tok.text, buf, lc_filter);
                visit(tok)?;
                pos = cursor.byte_pos;
                if TRACK_UTF16 {
                    cur_utf16 = cursor.utf16_pos;
                }
                dead_enl_end = cursor.state as usize;
                if dead_enl_end <= pos {
                    dead_enl_end = 0;
                }
                continue;
            }
            let stop = if end < len {
                ASCII_SCAN[usize::from(bytes[end])]
            } else {
                FAST_BREAK
            };
            if stop == FAST_BREAK
                || (stop == FAST_MID_PUNCT
                    && (end + 1 >= len || ASCII_SCAN[usize::from(bytes[end + 1])] == FAST_BREAK))
            {
                let end_utf16 = if TRACK_UTF16 {
                    cur_utf16.saturating_add(u32::try_from(end - start).unwrap_or(u32::MAX))
                } else {
                    0
                };
                let text = if lower_bit != 0 {
                    &input[start..end]
                } else {
                    lowercase_ascii_into(&bytes[start..end], buf)
                };
                visit(TokenRef {
                    text,
                    start_utf16: cur_utf16,
                    end_utf16,
                    pos_inc: 1,
                    pos_len: 1,
                    kind: if has_letter {
                        TokenKind::Alphanum
                    } else {
                        TokenKind::Num
                    },
                })?;
                pos = end;
                cur_utf16 = end_utf16;
                if dead_enl_end <= pos {
                    dead_enl_end = 0;
                }
                continue;
            }
        }

        let dfa_u16 = if TRACK_UTF16 { cur_utf16 } else { 0 };
        let Some(mut tok) = tokenizer.scan_dfa_at(input, &mut cursor, pos, dfa_u16, dead_enl_end)
        else {
            return Ok(cursor.state);
        };
        tok.text = lowercase_general(tok.text, buf, lc_filter);
        visit(tok)?;
        pos = cursor.byte_pos;
        if TRACK_UTF16 {
            cur_utf16 = cursor.utf16_pos;
        }
        dead_enl_end = cursor.state as usize;
        if dead_enl_end <= pos {
            dead_enl_end = 0;
        }
    }
    Ok(0)
}

#[inline(always)]
pub(crate) fn try_for_each_table<const TRACK_UTF16: bool, E, F>(
    input: &str,
    buf: &mut String,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
    visit: F,
) -> Result<u32, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    try_for_each_table_from::<TRACK_UTF16, E, F>(
        input,
        0,
        0,
        0,
        buf,
        max_token_length,
        lc_filter,
        visit,
    )
}

/// Dispatches to the SIMD 64-byte/16-byte kernel on AArch64 / x86_64 (non-Miri) or the safe
/// table loop elsewhere.
#[inline(always)]
pub(crate) fn try_for_each_standard_lowercase<const TRACK_UTF16: bool, E, F>(
    input: &str,
    buf: &mut String,
    max_token_length: usize,
    lc_filter: &dyn TokenFilter,
    visit: F,
) -> Result<u32, E>
where
    F: FnMut(TokenRef<'_>) -> Result<(), E>,
{
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    {
        crate::simd_ascii::try_for_each_standard_lowercase_simd::<TRACK_UTF16, E, F>(
            input,
            buf,
            max_token_length,
            lc_filter,
            visit,
        )
    }
    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
    {
        try_for_each_table::<TRACK_UTF16, E, F>(input, buf, max_token_length, lc_filter, visit)
    }
}

/// Safe entrypoint used by unit tests to verify table-path parity even on AArch64.
#[cfg(test)]
fn for_each_table_reference<F>(input: &str, max_token_length: usize, mut visit: F)
where
    F: FnMut(TokenRef<'_>),
{
    let lc = crate::filters::IcuLowercaseFilter::root();
    let mut buf = String::new();
    let _ = try_for_each_table::<true, (), _>(input, &mut buf, max_token_length, &lc, |tok| {
        visit(tok);
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::IcuLowercaseFilter;
    use crate::pipeline::{AnalysisScratch, Analyzer, TokenEmitter};
    use crate::token::{OwnedToken, TokenStream};

    fn reference_standard_lowercase(
        input: &str,
        max_token_length: usize,
    ) -> (Vec<OwnedToken>, u32) {
        let tok = StandardTokenizer::with_max_token_length(max_token_length);
        let lc = IcuLowercaseFilter::root();
        let mut ref_stream = tok.reference_stream(input);
        let mut buf = crate::pipeline::TokenBuffer::new();
        let mut out = Vec::new();
        while let Some(t) = ref_stream.next_token() {
            buf.clear();
            let mut em = TokenEmitter::new(&mut buf);
            lc.apply(t, &mut em);
            while let Some(lt) = buf.pop_token() {
                out.push(lt.to_owned_token());
            }
        }
        (out, ref_stream.trailing_skipped_positions())
    }

    fn assert_full_parity(input: &str, max_token_length: usize) {
        let (expected, exp_trailing) = reference_standard_lowercase(input, max_token_length);

        let analyzer =
            Analyzer::builder(StandardTokenizer::with_max_token_length(max_token_length))
                .token_filter(IcuLowercaseFilter::root())
                .build();
        let mut scratch = AnalysisScratch::new();

        // 1. AnalyzerPipeline::next_token
        let mut pipe = analyzer.pipeline(input, &mut scratch);
        let got_pipe = pipe.collect_owned();
        let got_pipe_trailing = pipe.trailing_pos_inc();
        assert_eq!(
            got_pipe, expected,
            "pipeline mismatch on {input:?} max={max_token_length}"
        );
        assert_eq!(
            got_pipe_trailing, exp_trailing,
            "pipeline trailing mismatch on {input:?}"
        );

        // 2. try_for_each_token (NEON on aarch64, table elsewhere) with UTF-16 offsets
        let mut got_fe = Vec::new();
        let fe_trailing = analyzer
            .try_for_each_token::<(), _>(input, &mut scratch, |t| {
                got_fe.push(t.to_owned_token());
                Ok(())
            })
            .unwrap();
        assert_eq!(
            got_fe, expected,
            "for_each mismatch on {input:?} max={max_token_length}"
        );
        assert_eq!(
            fe_trailing, exp_trailing,
            "for_each trailing mismatch on {input:?}"
        );

        // 3. try_for_each_token_without_offsets
        let mut got_no_off = Vec::new();
        analyzer
            .try_for_each_token_without_offsets::<(), _>(input, &mut scratch, |t| {
                got_no_off.push((t.text.to_owned(), t.pos_inc, t.pos_len, t.kind));
                Ok(())
            })
            .unwrap();
        let exp_no_off: Vec<_> = expected
            .iter()
            .map(|t| (t.text.clone(), t.pos_inc, t.pos_len, t.kind))
            .collect();
        assert_eq!(
            got_no_off, exp_no_off,
            "no_offsets mismatch on {input:?} max={max_token_length}"
        );

        // 4. Safe table path parity (explicitly checked even on aarch64)
        let mut got_table = Vec::new();
        for_each_table_reference(input, max_token_length, |t| {
            got_table.push(t.to_owned_token());
        });
        assert_eq!(
            got_table, expected,
            "table path mismatch on {input:?} max={max_token_length}"
        );

        // 5. Standalone StandardTokenizer::stream vs reference_stream
        let st = StandardTokenizer::with_max_token_length(max_token_length);
        let got_raw = st.stream(input).collect_owned();
        let exp_raw = st.reference_stream(input).collect_owned();
        assert_eq!(
            got_raw, exp_raw,
            "raw stream mismatch on {input:?} max={max_token_length}"
        );
    }

    #[test]
    fn standard_lowercase_then_filters_and_stream_filter_parity() {
        use crate::filters::UniqueTokenFilter;
        use crate::pipeline::StopWordFilter;
        use crate::registry::ENGLISH_STOP_WORDS;

        let std_stop = Analyzer::builder(StandardTokenizer::new())
            .token_filter(IcuLowercaseFilter::root())
            .token_filter(StopWordFilter::new(ENGLISH_STOP_WORDS.iter().copied()))
            .build();
        let std_unique = Analyzer::builder(StandardTokenizer::new())
            .token_filter(IcuLowercaseFilter::root())
            .token_filter(UniqueTokenFilter::new(true))
            .build();
        let lc = IcuLowercaseFilter::root();
        let stop = StopWordFilter::new(ENGLISH_STOP_WORDS.iter().copied());
        let st = StandardTokenizer::new();
        let mut scratch = AnalysisScratch::new();

        let samples = [
            "",
            "The quick brown fox and the lazy dog in 2026!",
            "GET /products/17924 HTTP/1.1 AND THE CAT",
            "İstanbul'da hava çok güzel, the Quick Brown FOX jumps.",
            "the the AND of a",
            "a.b c,d e:f g'h i_j #k *l 123.456 THE END of",
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi",
        ];
        for s in samples {
            // Compare standard+stop against reference stream + manual two-stage filters.
            let mut raw = crate::pipeline::TokenBuffer::new();
            let mut s1 = crate::pipeline::TokenBuffer::new();
            let mut s2 = crate::pipeline::TokenBuffer::new();
            for t in st.reference_stream(s).collect_owned() {
                raw.push_token_ref(t.as_ref());
            }
            let mut p0 = 0u32;
            let mut p1 = 0u32;
            crate::pipeline::run_filter_stage(&lc, &mut p0, &raw, &mut s1);
            crate::pipeline::run_filter_stage(&stop, &mut p1, &s1, &mut s2);
            let exp: Vec<_> = s2.iter_tokens().map(TokenRef::to_owned_token).collect();
            let mut pipe = std_stop.pipeline(s, &mut scratch);
            let got = pipe.collect_owned();
            assert_eq!(got, exp, "standard+stop mismatch on {s:?}");
            assert_eq!(
                pipe.trailing_pos_inc(),
                p0.saturating_add(p1),
                "trailing mismatch on {s:?}"
            );

            // Stream filter path (buffer_full_stream skipping filter[0]).
            let mut s_u = crate::pipeline::TokenBuffer::new();
            let mut pu = 0u32;
            crate::pipeline::run_filter_stage(
                &UniqueTokenFilter::new(true),
                &mut pu,
                &s1,
                &mut s_u,
            );
            let exp_u: Vec<_> = s_u.iter_tokens().map(TokenRef::to_owned_token).collect();
            let got_u = std_unique.pipeline(s, &mut scratch).collect_owned();
            assert_eq!(got_u, exp_u, "standard+unique mismatch on {s:?}");
        }
    }

    #[test]
    fn deterministic_edge_cases_and_multilingual_parity() {
        let long_a = "A".repeat(254);
        let long_b = "A".repeat(255);
        let long_c = "A".repeat(256);
        let long_d = format!(
            "{}B{}123{}",
            "a".repeat(255),
            "c".repeat(300),
            "D".repeat(50)
        );
        let long_mixed = format!("{}é{}", "x".repeat(254), "Y".repeat(260));
        let cases = [
            "",
            " ",
            "   \t\n\r  ",
            "a",
            "A",
            "0",
            "01234567",
            "012345678",
            "0123456789ABCDEF",
            "0123456789ABCDEFG",
            "abcdefgh IJKLMNOP qrstuvwx YZ123456 7890",
            "GET /products/17924 HTTP/1.1",
            "GET /static/bundle-16539 HTTP/2.0",
            "GET /docs/guide/9446.css HTTP/1.1",
            "a.b c. d, e,f g: h:i j' k'l m; n;o p_ q_r #a *b a# b*",
            "1.1 2,000 3:45 4'5 6_7 8# 9* #️⃣",
            "a\"b\"c \"HELLO\" 'WORLD' (Test), [FOO]; {BAR}:",
            "alpha, beta. gamma: delta; epsilon! zeta? eta/theta",
            "ALPHA, BETA. GAMMA: DELTA; EPSILON! ZETA? ETA/THETA",
            "the cat sat on a mat and ate the rat",
            "              a,              a.              a_b",
            "aaaaaaaaaaaaaaa,b",
            "aaaaaaaaaaaaaa,b",
            "aaaaaaaaaaaaaaa. b",
            "İstanbul IĞDIR ılgaz ŞĞÖÜÇ İSTANBUL i\u{0307}stanbul",
            "Σίσυφος ΣΟΦΟΣ ΑΛΦΑ ΒΗΤΑ",
            "東京タワー 日本語ひらがなカタカナ 我是中国人 한국어 안녕하세요",
            "🚀 👨‍👩‍👧‍👦 🇹🇷 👍🏽 #️⃣ a🚀b A🚀B foo_🚀_bar",
            "café naïve résumé a\u{0300}b A\u{0301}B e\u{0301}x",
            "_\u{0300}_\u{0300}abc _\u{200D}🚀 __a__ a__b",
            "a.é 1,٢ a'\u{200D} a.\u{0300}b AB.CD ef.GH",
            "12345678.90123456 12345678, 12345678: 12345678_9",
            "ABCDEFG\u{00E9}HIJKLMNO",
            "aaaaaaaéBBBBBBB",
            "a b c d e f g h i j k l m n o p",
            "A B C D E F G H I J K L M N O P",
            "ab cd ef gh ij kl mn op qr st uv wx yz",
            "AB CD EF GH IJ KL MN OP QR ST UV WX YZ",
            long_a.as_str(),
            long_b.as_str(),
            long_c.as_str(),
            long_d.as_str(),
            long_mixed.as_str(),
        ];
        for case in cases {
            assert_full_parity(case, 255);
            assert_full_parity(case, 16);
            assert_full_parity(case, 4);
            assert_full_parity(case, 3);
            assert_full_parity(case, 1);
        }
    }

    #[test]
    fn long_runs_and_boundary_alignments_match_reference() {
        let n = if cfg!(miri) { 128 } else { 1_024 };
        let bases = [
            "_".repeat(n) + "a",
            "_\u{1F3FB}".repeat(n) + "a",
            "a".repeat(n),
            "a'".repeat(n),
            "a".repeat(63) + "_",
            "a".repeat(63) + "'",
            "a".repeat(64) + "_",
            "a".repeat(64) + "'",
            "a".repeat(65) + "_",
            "a".repeat(65) + "'",
            "a".repeat(255) + "_",
            "a".repeat(255) + "'",
            "a".repeat(256) + "_",
            "a".repeat(256) + "'",
        ];
        let mut s = String::new();
        for base in &bases {
            if cfg!(miri) {
                for &align in &[0usize, 1, 15, 16, 63] {
                    s.clear();
                    for _ in 0..align {
                        s.push(' ');
                    }
                    s.push_str(base);
                    assert_full_parity(&s, 255);
                }
            } else {
                for align in 0..64 {
                    s.clear();
                    for _ in 0..align {
                        s.push(' ');
                    }
                    s.push_str(base);
                    assert_full_parity(&s, 255);
                }
            }
        }
    }

    #[test]
    fn random_strings_parity_against_reference() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let pieces: &[&str] = &[
            "a",
            "z",
            "A",
            "Z",
            "0",
            "9",
            " ",
            "\t",
            "\n",
            ".",
            ",",
            ":",
            ";",
            "'",
            "\"",
            "_",
            "#",
            "*",
            "-",
            "/",
            "(",
            ")",
            "!",
            "?",
            "ab",
            "AB",
            "a0",
            "9Z",
            "HELLO",
            "world",
            "12345",
            "İstanbul",
            "ı",
            "İ",
            "Ş",
            "ğ",
            "ü",
            "ö",
            "ç",
            "Σ",
            "ς",
            "é",
            "\u{0300}",
            "\u{0307}",
            "\u{200D}",
            "\u{FE0F}",
            "東",
            "カ",
            "한",
            "ไ",
            "🚀",
            "🇹",
            "🇷",
            "🏽",
            "\u{00AD}",
        ];
        let ascii_pieces: &[&str] = &[
            "a",
            "b",
            "Z",
            "Q",
            "0",
            "7",
            " ",
            "  ",
            ".",
            ",",
            ":",
            ";",
            "'",
            "\"",
            "_",
            "#",
            "*",
            "-",
            "/",
            "word",
            "WORD",
            "MiXeD",
            "123456789",
            "abcdefghij",
            "ABCDEFGHIJ",
        ];

        let mut buf = String::new();
        for i in 0..5_000 {
            buf.clear();
            let pool = if i % 2 == 0 { pieces } else { ascii_pieces };
            let count = (next_u64() % 64) as usize;
            for _ in 0..count {
                let idx = (next_u64() as usize) % pool.len();
                buf.push_str(pool[idx]);
            }
            assert_full_parity(&buf, 255);
            if i % 8 == 0 {
                assert_full_parity(&buf, 16);
                assert_full_parity(&buf, 5);
            }
        }
    }
}
