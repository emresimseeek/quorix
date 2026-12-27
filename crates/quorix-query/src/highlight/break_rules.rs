//! Sentence and word break rules derived from ICU4J 2.4 (`com.ibm.icu.impl.data.BreakIteratorRules`,
//! Revision 1.10, and `com.ibm.icu.text.RuleBasedBreakIterator`, ICU4J license — ICU4J 1.3.1 and
//! later), which `java.text.BreakIterator` also follows.
//!
//! Where OpenSearch 3.10.1's recorded answers diverge from ICU4J 2.4, the difference is noted
//! inline:
//! - In sentence rules, `$notlc` matches any non-lowercase Unicode letter (`L && !Ll`) rather than
//!   only Latin `A-Z`, and `$sent_start` excludes all letters (`L`) rather than only `Ll | A-Z`.
//! - Comma (`,`) is excluded from `$sent_start` (observed on `End. , comma.`).
//! - After a period followed by one or more ASCII quotes (`'` or `"`), which belong to both
//!   `$start` and `$end`, a letter breaks immediately after the quote (observed on `e.s.d.'s`,
//!   `a.'s`, `a.'S`, `a."s`, `a.''s`, and `a..'s`), opening punctuation starts a lookahead after
//!   the quote (`a.'(b)`), and a `$sent_start` character breaks before the quote (`a.': s`); a
//!   digit or space after the quote does not break (`a.'1`, `a.' s`).
//! - After a period followed by at least two whitespace characters (such as `\n\n`, `\n\t`,
//!   `\n `, ` \n`, or `  `), a break is placed before any Unicode letter or `$sent_start`
//!   character (observed on `2005).\n\nl-Asparaginase`, `compounds.\n\nβ-Glucosidase`,
//!   `fungus.\n\temb|FN689670.1`, `com.  beta`, and `text.\n\n§ Additional`; a single `\n`
//!   does not break before lowercase, as in `C.\ncellulans`, and `,` or digits never break.
//! - In backward turnaround, closing punctuation (`$end`) may sit directly between `$period` and
//!   `$sent_start | $notlc` with no intervening space (observed on `L.): use` and `L.): isolation`).

use quorix_analysis::{UnicodeCategory, unicode_category};

use super::utf16::utf16_len;

const PARA_SEP: char = '\u{2029}';

const CAT_LU: u8 = 0;
const CAT_LL: u8 = 1;
const CAT_ND: u8 = 2;
const CAT_ZS: u8 = 3;
const CAT_CC: u8 = 4;
const CAT_PC: u8 = 5;
const CAT_PD: u8 = 6;
const CAT_PS: u8 = 7;
const CAT_PE: u8 = 8;
const CAT_SC: u8 = 9;
const CAT_OTHER: u8 = 10;

/// Precomputed `UnicodeCategory` mapping for ASCII bytes `0x00..=0x7F`.
const ASCII_CAT: [u8; 128] = {
    let mut t = [CAT_OTHER; 128];
    let mut i = 0_usize;
    while i < 128 {
        let b = i as u8;
        t[i] = match b {
            b'A'..=b'Z' => CAT_LU,
            b'a'..=b'z' => CAT_LL,
            b'0'..=b'9' => CAT_ND,
            b' ' => CAT_ZS,
            b'_' => CAT_PC,
            b'-' => CAT_PD,
            b'(' | b'[' | b'{' => CAT_PS,
            b')' | b']' | b'}' => CAT_PE,
            b'$' => CAT_SC,
            0x00..=0x1F | 0x7F => CAT_CC,
            _ => CAT_OTHER,
        };
        i += 1;
    }
    t
};

#[inline]
fn char_category(ch: char) -> UnicodeCategory {
    if ch.is_ascii() {
        match ASCII_CAT[ch as usize] {
            CAT_LU => UnicodeCategory::UppercaseLetter,
            CAT_LL => UnicodeCategory::LowercaseLetter,
            CAT_ND => UnicodeCategory::DecimalNumber,
            CAT_ZS => UnicodeCategory::SpaceSeparator,
            CAT_CC => UnicodeCategory::Control,
            CAT_PC => UnicodeCategory::ConnectorPunctuation,
            CAT_PD => UnicodeCategory::DashPunctuation,
            CAT_PS => UnicodeCategory::OpenPunctuation,
            CAT_PE => UnicodeCategory::ClosePunctuation,
            CAT_SC => UnicodeCategory::CurrencySymbol,
            _ => UnicodeCategory::Other,
        }
    } else {
        unicode_category(ch)
    }
}

#[inline]
fn is_danda(ch: char) -> bool {
    matches!(ch, '\u{0964}' | '\u{0965}')
}

#[inline]
fn is_sent_term(ch: char) -> bool {
    matches!(ch, '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}')
}

#[inline]
fn is_sent_period(ch: char) -> bool {
    matches!(ch, '.' | '\u{FF0E}')
}

#[inline]
fn is_ignore(gc: UnicodeCategory) -> bool {
    matches!(
        gc,
        UnicodeCategory::NonspacingMark | UnicodeCategory::EnclosingMark | UnicodeCategory::Format
    )
}

#[inline]
fn is_letter(gc: UnicodeCategory) -> bool {
    matches!(
        gc,
        UnicodeCategory::UppercaseLetter
            | UnicodeCategory::LowercaseLetter
            | UnicodeCategory::TitlecaseLetter
            | UnicodeCategory::ModifierLetter
            | UnicodeCategory::OtherLetter
    )
}

#[inline]
fn is_digit(gc: UnicodeCategory) -> bool {
    matches!(
        gc,
        UnicodeCategory::DecimalNumber
            | UnicodeCategory::LetterNumber
            | UnicodeCategory::OtherNumber
    )
}

#[inline]
fn is_sent_space(ch: char, gc: UnicodeCategory) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | '\x0C' | '\u{2028}') || gc == UnicodeCategory::SpaceSeparator
}

#[inline]
fn is_sent_start_punct(ch: char, gc: UnicodeCategory) -> bool {
    matches!(ch, '"' | '\'')
        || matches!(
            gc,
            UnicodeCategory::OpenPunctuation | UnicodeCategory::InitialPunctuation
        )
}

#[inline]
fn is_sent_end_punct(ch: char, gc: UnicodeCategory) -> bool {
    matches!(ch, '"' | '\'')
        || matches!(
            gc,
            UnicodeCategory::ClosePunctuation | UnicodeCategory::FinalPunctuation
        )
}

/// Non-lowercase letter (`L && !Ll`), matching OpenSearch's recorded sentence-break answers for
/// non-Latin scripts such as Turkish (`İ`, `Ç`, `Ş`, `Ö`, `Ü`, `Ğ`).
#[inline]
fn is_sent_notlc(gc: UnicodeCategory) -> bool {
    is_letter(gc) && gc != UnicodeCategory::LowercaseLetter
}

/// Sentence-start character excluding letters, digits, comma (black-box OpenSearch answer on
/// `End. , comma.`), punctuation/space/terminator/period/paragraph-separator, and ignored marks.
#[inline]
fn is_sent_start_char(ch: char, gc: UnicodeCategory) -> bool {
    !(is_letter(gc)
        || is_sent_space(ch, gc)
        || is_sent_start_punct(ch, gc)
        || is_sent_end_punct(ch, gc)
        || is_digit(gc)
        || is_sent_term(ch)
        || is_sent_period(ch)
        || ch == ','
        || ch == PARA_SEP
        || is_ignore(gc))
}

#[derive(Clone, Copy)]
enum SentState {
    Start,
    AfterDanda,
    AfterPeriod,
    /// Saw `$period [$period $end]*` ending with one or more ASCII quotes (`'` or `"`) starting
    /// at the given byte offset.
    AfterPeriodQuote(usize),
    /// Saw `$period [$period $end]* $space+`: `true` when at least two whitespace chars matched.
    AfterPeriodSp(bool),
    AfterPeriodSpOpen(usize),
    AfterTerm,
    AfterTermSp,
}

/// Advances from `start_byte` to the next sentence boundary strictly after `start_byte` using the
/// forward rules of ICU4J 2.4 `SentenceBreakRules` (adjusted for the black-box OpenSearch
/// differences documented at the module level). Returns `None` when `start_byte >= text.len()`.
pub(super) fn sentence_next_after(text: &str, start_byte: usize) -> Option<usize> {
    if start_byte >= text.len() {
        return None;
    }
    let bytes = text.as_bytes();
    let mut abs = start_byte;
    let mut state = SentState::Start;

    while abs < bytes.len() {
        if matches!(state, SentState::Start) {
            // In UTF-8, every character below U+0800 encodes exclusively with bytes < 0xE0
            // (ASCII + 2-byte sequences). None of `danda` (U+0964..=U+0965), `PARA_SEP`
            // (U+2029), or non-ASCII period/terminator characters lie below U+0800, and ignored
            // marks are no-ops in `Start`, so skipping bytes < 0xE0 other than '.', '!', '?'
            // always lands on a char boundary and preserves exact behavior.
            while abs < bytes.len() {
                let b = bytes[abs];
                if b < 0xE0 && !matches!(b, b'.' | b'!' | b'?') {
                    abs += 1;
                } else {
                    break;
                }
            }
            if abs >= bytes.len() {
                return Some(text.len());
            }
        }
        let b = bytes[abs];
        let (ch, ch_len) = if b < 0x80 {
            (b as char, 1)
        } else {
            let Some(c) = text[abs..].chars().next() else {
                return Some(text.len());
            };
            (c, c.len_utf8())
        };
        let gc = char_category(ch);
        if is_ignore(gc) {
            abs += ch_len;
            continue;
        }
        if ch == PARA_SEP {
            return Some(abs + ch_len);
        }

        let mut reprocess = true;
        while reprocess {
            reprocess = false;
            match state {
                SentState::Start => {
                    if is_danda(ch) {
                        state = SentState::AfterDanda;
                    } else if is_sent_period(ch) {
                        state = SentState::AfterPeriod;
                    } else if is_sent_term(ch) {
                        state = SentState::AfterTerm;
                    }
                }
                SentState::AfterDanda => {
                    if is_sent_space(ch, gc) {
                        state = SentState::AfterDanda;
                    } else {
                        return Some(abs);
                    }
                }
                SentState::AfterPeriod => {
                    if is_sent_period(ch) {
                        state = SentState::AfterPeriod;
                    } else if is_sent_start_punct(ch, gc) && is_sent_end_punct(ch, gc) {
                        state = SentState::AfterPeriodQuote(abs);
                    } else if is_sent_end_punct(ch, gc) {
                        state = SentState::AfterPeriod;
                    } else if is_sent_space(ch, gc) {
                        state = SentState::AfterPeriodSp(false);
                    } else if is_sent_start_punct(ch, gc) || is_sent_start_char(ch, gc) {
                        state = SentState::AfterPeriodSpOpen(abs);
                    } else {
                        state = SentState::Start;
                        reprocess = true;
                    }
                }
                SentState::AfterPeriodQuote(quote_abs) => {
                    if is_sent_start_punct(ch, gc) && is_sent_end_punct(ch, gc) {
                        state = SentState::AfterPeriodQuote(quote_abs);
                    } else if is_sent_period(ch) || is_sent_end_punct(ch, gc) {
                        state = SentState::AfterPeriod;
                    } else if is_sent_space(ch, gc) {
                        state = SentState::AfterPeriodSp(false);
                    } else if is_letter(gc) {
                        return Some(abs);
                    } else if is_sent_start_punct(ch, gc) {
                        state = SentState::AfterPeriodSpOpen(abs);
                    } else if is_sent_start_char(ch, gc) {
                        return Some(quote_abs);
                    } else {
                        state = SentState::Start;
                        reprocess = true;
                    }
                }
                SentState::AfterPeriodSp(multi_sp) => {
                    if is_sent_space(ch, gc) {
                        state = SentState::AfterPeriodSp(true);
                    } else if is_sent_notlc(gc)
                        || (multi_sp && (is_letter(gc) || is_sent_start_char(ch, gc)))
                    {
                        return Some(abs);
                    } else if is_sent_start_punct(ch, gc) || is_sent_start_char(ch, gc) {
                        state = SentState::AfterPeriodSpOpen(abs);
                    } else {
                        state = SentState::Start;
                        reprocess = true;
                    }
                }
                SentState::AfterPeriodSpOpen(break_abs) => {
                    if is_sent_start_punct(ch, gc) || is_sent_start_char(ch, gc) {
                        state = SentState::AfterPeriodSpOpen(break_abs);
                    } else if is_letter(gc) {
                        return Some(break_abs);
                    } else {
                        state = SentState::Start;
                        reprocess = true;
                    }
                }
                SentState::AfterTerm => {
                    if is_sent_term(ch) || is_sent_period(ch) || is_sent_end_punct(ch, gc) {
                        state = SentState::AfterTerm;
                    } else if is_sent_space(ch, gc) {
                        state = SentState::AfterTermSp;
                    } else {
                        return Some(abs);
                    }
                }
                SentState::AfterTermSp => {
                    if is_sent_space(ch, gc) {
                        state = SentState::AfterTermSp;
                    } else {
                        return Some(abs);
                    }
                }
            }
        }
        abs += ch_len;
    }
    Some(text.len())
}

#[derive(Clone, Copy)]
enum BackPeriod {
    None,
    /// Saw `[$sent_start | $notlc] $start*` walking backwards.
    SawTrigger,
    /// Saw `[$sent_start | $notlc] $start* $space+` walking backwards.
    SawSpace,
    /// Saw `[$sent_start | $notlc] $start* $space+ $end+` walking backwards.
    SawEnd,
}

#[derive(Clone, Copy)]
enum BackTerm {
    None,
    /// Saw `[$sent_start | $lc | $digit] $start*` walking backwards.
    SawTrigger,
    /// Saw `[$sent_start | $lc | $digit] $start* $space+` walking backwards.
    SawSpace,
    /// Saw `[$sent_start | $lc | $digit] $start* $space* $end+` walking backwards.
    SawEnd,
}

/// Walks backwards from `before_byte` to a safe turnaround position matching ICU4J 2.4
/// `RuleBasedBreakIterator.handlePrevious()` and the two backward rules in
/// `BreakIteratorRules.SentenceBreakRules`:
/// - `![$sent_start $notlc] $start* $space+ $end* $period;`
/// - `![$sent_start $lc $digit] $start* $space* $end* $term;`
///
/// As in ICU4J 2.4 `handlePrevious()`, turning around at `$period` or `$term` returns the byte
/// offset of that punctuation character itself. When no forward break occurs before `offset`,
/// `previous()` therefore yields the period offset (matching OpenSearch's recorded answers on
/// sequences like `M. +1`, `I. +27`, and `article.\n==== Refs`).
pub(super) fn sentence_handle_previous(text: &str, before_byte: usize) -> usize {
    let mut p_state = BackPeriod::None;
    let mut t_state = BackTerm::None;

    for (idx, ch) in text[..before_byte.min(text.len())].char_indices().rev() {
        let gc = char_category(ch);
        if is_ignore(gc) {
            continue;
        }
        if ch == PARA_SEP {
            return idx + ch.len_utf8();
        }

        let is_sp = is_sent_space(ch, gc);
        let is_st = is_sent_start_punct(ch, gc);
        let is_en = is_sent_end_punct(ch, gc);
        let is_ss = is_sent_start_char(ch, gc);
        let is_p_trig = is_ss || is_sent_notlc(gc);
        let is_t_trig = is_ss || gc == UnicodeCategory::LowercaseLetter || is_digit(gc);

        p_state = match p_state {
            BackPeriod::None => {
                if is_p_trig {
                    BackPeriod::SawTrigger
                } else {
                    BackPeriod::None
                }
            }
            BackPeriod::SawTrigger => {
                if is_sp {
                    BackPeriod::SawSpace
                } else if is_en {
                    BackPeriod::SawEnd
                } else if is_st || is_p_trig {
                    BackPeriod::SawTrigger
                } else {
                    BackPeriod::None
                }
            }
            BackPeriod::SawSpace => {
                if is_sp {
                    BackPeriod::SawSpace
                } else if is_en {
                    BackPeriod::SawEnd
                } else if is_sent_period(ch) {
                    return idx;
                } else if is_p_trig {
                    BackPeriod::SawTrigger
                } else {
                    BackPeriod::None
                }
            }
            BackPeriod::SawEnd => {
                if is_en {
                    BackPeriod::SawEnd
                } else if is_sent_period(ch) {
                    return idx;
                } else if is_p_trig {
                    BackPeriod::SawTrigger
                } else {
                    BackPeriod::None
                }
            }
        };

        t_state = match t_state {
            BackTerm::None => {
                if is_t_trig {
                    BackTerm::SawTrigger
                } else {
                    BackTerm::None
                }
            }
            BackTerm::SawTrigger => {
                if is_sp {
                    BackTerm::SawSpace
                } else if is_en {
                    BackTerm::SawEnd
                } else if is_sent_term(ch) {
                    return idx;
                } else if is_st || is_t_trig {
                    BackTerm::SawTrigger
                } else {
                    BackTerm::None
                }
            }
            BackTerm::SawSpace => {
                if is_sp {
                    BackTerm::SawSpace
                } else if is_en {
                    BackTerm::SawEnd
                } else if is_sent_term(ch) {
                    return idx;
                } else if is_t_trig {
                    BackTerm::SawTrigger
                } else {
                    BackTerm::None
                }
            }
            BackTerm::SawEnd => {
                if is_en {
                    BackTerm::SawEnd
                } else if is_sent_term(ch) {
                    return idx;
                } else if is_t_trig {
                    BackTerm::SawTrigger
                } else {
                    BackTerm::None
                }
            }
        };
    }

    0
}

/// Walks forward from `known_byte` (a previously visited break position at or before
/// `offset_byte`) using only forward sentence rules, matching OpenSearch's recorded answers on
/// repeat `preceding()` calls within the same document (which do not re-trigger the backward
/// `$period` turnaround on sequences like `article.\n==== Refs`).
pub(super) fn sentence_from_known_break(
    text: &str,
    known_byte: usize,
    offset_byte: usize,
) -> (usize, usize) {
    if text.is_empty() {
        return (0, 0);
    }
    let anchor = offset_byte.min(text.len());
    let mut last = known_byte.min(anchor);
    while let Some(next) = sentence_next_after(text, last) {
        if next >= anchor {
            return (last, next);
        }
        if next <= last {
            break;
        }
        last = next;
    }
    (last, text.len())
}

/// Returns `(start_byte, end_byte)` of the sentence interval containing `offset_byte`: the last
/// break strictly before `offset_byte` (per ICU4J 2.4 `previous()`) and the first break at or
/// after `offset_byte` (per `following(offset - 1)`).
pub(super) fn sentence_prev_and_next(text: &str, offset_byte: usize) -> (usize, usize) {
    if text.is_empty() {
        return (0, 0);
    }
    let anchor = offset_byte.min(text.len());
    if anchor == 0 {
        return (0, sentence_next_after(text, 0).unwrap_or(0));
    }
    let safe = sentence_handle_previous(text, anchor);
    sentence_from_known_break(text, safe, anchor)
}

/// Returns the last sentence break strictly before `offset_u16`, in UTF-16 code units, matching
/// ICU4J 2.4 `BreakIterator.preceding(offset)`.
pub(super) fn sentence_preceding_u16(text: &str, offset_u16: usize) -> usize {
    if text.is_empty() || offset_u16 == 0 {
        return 0;
    }
    let mut cursor = super::utf16::Utf16Cursor::new(text);
    let anchor_byte = cursor.byte_floor(u32::try_from(offset_u16).unwrap_or(u32::MAX));
    let (start_byte, _) = sentence_prev_and_next(text, anchor_byte);
    cursor.u16_of_byte(start_byte) as usize
}

/// Computes full-text sentence break offsets in UTF-8 bytes by walking `sentence_next_after`.
pub(super) fn sentence_boundaries(text: &str) -> Vec<usize> {
    if text.is_empty() {
        return vec![0];
    }
    let mut out = vec![0];
    let mut pos = 0_usize;
    while let Some(next) = sentence_next_after(text, pos) {
        if next <= pos {
            break;
        }
        out.push(next);
        pos = next;
    }
    out
}

#[inline]
fn char_and_cat(s: &str, pos: usize) -> Option<(char, UnicodeCategory, usize)> {
    let ch = s[pos..].chars().next()?;
    let gc = char_category(ch);
    Some((ch, gc, pos + ch.len_utf8()))
}

// ICU4J 2.4 `WordBreakRules` character classes.
#[inline]
fn is_kanji(ch: char) -> bool {
    ch == '\u{3005}'
        || ('\u{3400}'..='\u{4DB5}').contains(&ch)
        || ('\u{4E00}'..='\u{9FA5}').contains(&ch)
        || ('\u{F900}'..='\u{FA6A}').contains(&ch)
}

#[inline]
fn is_kata(ch: char) -> bool {
    ('\u{3099}'..='\u{309C}').contains(&ch) || ('\u{30A1}'..='\u{30FE}').contains(&ch)
}

#[inline]
fn is_hira(ch: char) -> bool {
    ('\u{3041}'..='\u{309E}').contains(&ch) || ch == '\u{30FC}'
}

#[inline]
fn is_word_letter_base(ch: char, gc: UnicodeCategory) -> bool {
    (is_letter(gc) || gc == UnicodeCategory::SpacingMark)
        && !(is_kanji(ch) || is_kata(ch) || is_hira(ch))
}

#[inline]
fn is_word_mid_word(ch: char, gc: UnicodeCategory) -> bool {
    matches!(ch, '\u{00AD}' | '\u{2027}' | '"' | '\'' | '.')
        || gc == UnicodeCategory::DashPunctuation
}

#[inline]
fn is_word_mid_num(ch: char) -> bool {
    matches!(ch, '"' | '\'' | ',' | '\u{066B}' | '.')
}

#[inline]
fn is_word_pre_num(ch: char, gc: UnicodeCategory) -> bool {
    ch != '\u{00A2}' && (gc == UnicodeCategory::CurrencySymbol || matches!(ch, '#' | '.'))
}

#[inline]
fn is_word_post_num(ch: char) -> bool {
    matches!(
        ch,
        '%' | '&' | '\u{00A2}' | '\u{066A}' | '\u{2030}' | '\u{2031}'
    )
}

#[inline]
fn is_word_ls(ch: char) -> bool {
    matches!(ch, '\n' | '\x0C' | '\u{2028}' | PARA_SEP)
}

#[inline]
fn is_word_ws(ch: char, gc: UnicodeCategory) -> bool {
    ch == '\t' || gc == UnicodeCategory::SpaceSeparator
}

#[inline]
fn skip_ignored(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos] >= 0x80 {
        let Some((ch, gc, next)) = char_and_cat(s, pos) else {
            break;
        };
        if is_ignore(gc) && ch != '\u{00AD}' {
            pos = next;
        } else {
            break;
        }
    }
    pos
}

fn consume_let_run(s: &str, start: usize) -> Option<usize> {
    let mut pos = start;
    let mut matched = false;
    loop {
        let p = if matched { skip_ignored(s, pos) } else { pos };
        let Some((ch, gc, next)) = char_and_cat(s, p) else {
            break;
        };
        if is_word_letter_base(ch, gc) {
            pos = skip_ignored(s, next);
            matched = true;
        } else {
            break;
        }
    }
    matched.then_some(pos)
}

fn consume_dgt_run(s: &str, start: usize) -> Option<usize> {
    let mut pos = start;
    let mut matched = false;
    loop {
        let p = if matched { skip_ignored(s, pos) } else { pos };
        let Some((_, gc, next)) = char_and_cat(s, p) else {
            break;
        };
        if is_digit(gc) {
            pos = skip_ignored(s, next);
            matched = true;
        } else {
            break;
        }
    }
    matched.then_some(pos)
}

fn consume_word(s: &str, start: usize) -> Option<usize> {
    let mut pos = consume_let_run(s, start)?;
    loop {
        let p = skip_ignored(s, pos);
        let Some((ch, gc, after_mid)) = char_and_cat(s, p) else {
            break;
        };
        if is_word_mid_word(ch, gc) {
            let after_mid = skip_ignored(s, after_mid);
            if let Some(next_end) = consume_let_run(s, after_mid) {
                pos = next_end;
                continue;
            }
        }
        break;
    }
    let p = skip_ignored(s, pos);
    if let Some((ch, _, next)) = char_and_cat(s, p)
        && is_danda(ch)
    {
        pos = skip_ignored(s, next);
    }
    Some(pos)
}

fn consume_number(s: &str, start: usize) -> Option<usize> {
    let mut pos = consume_dgt_run(s, start)?;
    loop {
        let p = skip_ignored(s, pos);
        let Some((ch, _, after_mid)) = char_and_cat(s, p) else {
            break;
        };
        if is_word_mid_num(ch) {
            let after_mid = skip_ignored(s, after_mid);
            if let Some(next_end) = consume_dgt_run(s, after_mid) {
                pos = next_end;
                continue;
            }
        }
        break;
    }
    Some(pos)
}

/// Matches `($number$word)*($number$post_num?)?` from ICU4J 2.4 `WordBreakRules`.
fn consume_word_num_tail(s: &str, mut pos: usize) -> usize {
    loop {
        let p = skip_ignored(s, pos);
        let Some(num_end) = consume_number(s, p) else {
            return pos;
        };
        let p_after = skip_ignored(s, num_end);
        if let Some(word_end) = consume_word(s, p_after) {
            pos = word_end;
            continue;
        }
        pos = num_end;
        let p_post = skip_ignored(s, pos);
        if let Some((ch, _, next)) = char_and_cat(s, p_post)
            && is_word_post_num(ch)
        {
            pos = skip_ignored(s, next);
        }
        return pos;
    }
}

fn next_word_token_end(s: &str, pos: usize) -> usize {
    let Some((ch, gc, single_end)) = char_and_cat(s, pos) else {
        return s.len();
    };
    let mut best = skip_ignored(s, single_end);

    if let Some(w_end) = consume_word(s, pos) {
        best = best.max(consume_word_num_tail(s, w_end));
    } else if is_digit(gc) {
        best = best.max(consume_word_num_tail(s, pos));
    }

    if is_word_pre_num(ch, gc) {
        best = best.max(consume_word_num_tail(s, single_end));
    }

    // $ws*\r?$ls?
    {
        let mut p = pos;
        let mut matched_ws = false;
        while let Some((c, g, next)) =
            char_and_cat(s, if matched_ws { skip_ignored(s, p) } else { p })
        {
            if is_word_ws(c, g) {
                p = skip_ignored(s, next);
                matched_ws = true;
            } else {
                break;
            }
        }
        let check_r = if matched_ws { skip_ignored(s, p) } else { p };
        if let Some(('\r', _, after_r)) = char_and_cat(s, check_r) {
            p = skip_ignored(s, after_r);
            matched_ws = true;
        }
        let check_ls = if matched_ws { skip_ignored(s, p) } else { p };
        if let Some((c, _, after_ls)) = char_and_cat(s, check_ls)
            && is_word_ls(c)
        {
            p = skip_ignored(s, after_ls);
            matched_ws = true;
        }
        if matched_ws {
            best = best.max(p);
        }
    }

    if is_kata(ch) {
        let mut p = skip_ignored(s, single_end);
        while let Some((c, _, next)) = char_and_cat(s, p) {
            if is_kata(c) {
                p = skip_ignored(s, next);
            } else {
                break;
            }
        }
        best = best.max(p);
    }

    if is_hira(ch) {
        let mut p = skip_ignored(s, single_end);
        while let Some((c, _, next)) = char_and_cat(s, p) {
            if is_hira(c) {
                p = skip_ignored(s, next);
            } else {
                break;
            }
        }
        best = best.max(p);
    }

    if is_kanji(ch) {
        let mut p = skip_ignored(s, single_end);
        while let Some((c, _, next)) = char_and_cat(s, p) {
            if is_kanji(c) {
                p = skip_ignored(s, next);
            } else {
                break;
            }
        }
        best = best.max(p);
    }

    skip_ignored(s, best)
}

/// Emits `(byte_offset, u16_offset)` word breaks inside `text[w_lo..w_hi]` matching ICU4J 2.4
/// `WordBreakRules`.
pub(super) fn word_window(
    text: &str,
    range: (usize, usize),
    w_lo_u16: i64,
    anchored: (bool, bool),
    out: &mut Vec<(usize, i64)>,
) {
    let (w_lo, w_hi) = range;
    let (lo_anchored, hi_anchored) = anchored;
    let slice = &text[w_lo..w_hi];
    out.clear();
    if slice.is_empty() {
        if lo_anchored && hi_anchored {
            out.push((w_lo, w_lo_u16));
        }
        return;
    }

    let mut pos = 0_usize;
    let mut cur_u16 = w_lo_u16;
    if lo_anchored {
        out.push((w_lo, cur_u16));
    }
    while pos < slice.len() {
        let next = next_word_token_end(slice, pos).max(
            slice[pos..]
                .chars()
                .next()
                .map_or(slice.len(), |c| pos + c.len_utf8()),
        );
        cur_u16 += i64::from(utf16_len(&slice[pos..next]));
        pos = next;
        if pos < slice.len() || hi_anchored {
            out.push((w_lo + pos, cur_u16));
        }
    }
}

/// Computes full-text word break offsets in UTF-8 bytes using ICU4J 2.4 `WordBreakRules`.
pub(super) fn word_boundaries(text: &str) -> Vec<usize> {
    if text.is_empty() {
        return vec![0];
    }
    let mut pairs = Vec::new();
    word_window(text, (0, text.len()), 0, (true, true), &mut pairs);
    pairs.into_iter().map(|(b, _)| b).collect()
}

/// Returns `true` when `idx` lies on a safe ASCII whitespace/alphanumeric transition for
/// isolating local word-break windows.
#[inline]
pub(super) fn is_safe_word_window_boundary(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 || idx >= bytes.len() {
        return true;
    }
    let prev = bytes[idx - 1];
    let cur = bytes[idx];
    (matches!(prev, b' ' | b'\t' | b'\n') && cur.is_ascii_alphanumeric())
        || (prev.is_ascii_alphanumeric() && matches!(cur, b' ' | b'\t'))
}
