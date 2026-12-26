//! The `unified` highlighter with the `sentence` boundary scanner: passages are cut around each
//! match the way a sentence break iterator bounded by the fragment size does, and scored with
//! the length and frequency weights of the default passage scorer.

use hashbrown::HashMap;
use icu_segmenter::options::{SentenceBreakInvariantOptions, WordBreakInvariantOptions};
use icu_segmenter::{SentenceSegmenter, WordSegmenter};

use super::config::{BoundaryScanner, HighlightOrder};
use super::extract::HighlightSpan;
use super::scoring::{ScoredPassage, compute_boundaries};
use super::utf16::{Utf16Cursor, snap_byte_ceil, snap_byte_floor, utf16_len};

const K1: f32 = 1.2;
const B: f32 = 0.75;
const PIVOT: f32 = 87.0;
const PARA_SEP_UTF8: &[u8] = "\u{2029}".as_bytes();
const SENT_INITIAL_PAD: usize = 512;
const WORD_INITIAL_PAD: usize = 64;

/// Break offsets in UTF-16 units.
pub(super) fn boundaries_u16(text: &str, scanner: BoundaryScanner) -> Vec<i64> {
    let mut out = Vec::new();
    let mut units = 0_i64;
    let mut next = compute_boundaries(text, scanner).into_iter().peekable();
    for (byte, ch) in text.char_indices() {
        while next.next_if(|&b| b <= byte).is_some() {
            out.push(units);
        }
        units += ch.len_utf16() as i64;
    }
    for _ in next {
        out.push(units);
    }
    if scanner == BoundaryScanner::Sentence {
        // A paragraph mark always ends a sentence.
        let mut units = 0_i64;
        for ch in text.chars() {
            units += ch.len_utf16() as i64;
            if ch == '\u{2029}' {
                out.push(units);
            }
        }
        out.sort_unstable();
    } else if scanner == BoundaryScanner::Word {
        adjust_jdk_word_boundaries(text, &mut out);
    }
    out.dedup();
    out
}

/// Adjusts ICU4X word breaks to match OpenJDK `BreakIterator.getWordInstance(Locale.ROOT)`:
/// curly quotes and mid-word punctuation outside `[:Pd::Pc:\u00ad\u2027"'\\.]` split words, while
/// dashes (`Pd`) between alphanumeric characters keep them joined.
fn adjust_jdk_word_boundaries(text: &str, out: &mut Vec<i64>) {
    let chars: Vec<(i64, char)> = text
        .chars()
        .scan(0_i64, |units, ch| {
            let start = *units;
            *units += ch.len_utf16() as i64;
            Some((start, ch))
        })
        .collect();
    let mut drop_offsets: Vec<i64> = Vec::new();
    for (idx, &(pos, ch)) in chars.iter().enumerate() {
        let len = ch.len_utf16() as i64;
        match ch {
            '\u{003A}' | '\u{00B7}' | '\u{055A}' | '\u{2018}' | '\u{2019}' | '\u{201B}'
            | '\u{201C}' | '\u{201D}' | '\u{2024}' | '\u{2032}' | '\u{FF07}' => {
                out.push(pos);
                out.push(pos + len);
            }
            '-' | '\u{2010}' | '\u{2011}' | '\u{2013}' | '\u{2014}'
                if idx > 0
                    && idx + 1 < chars.len()
                    && chars[idx - 1].1.is_alphanumeric()
                    && chars[idx + 1].1.is_alphanumeric() =>
            {
                drop_offsets.push(pos);
                drop_offsets.push(pos + len);
            }
            _ => {}
        }
    }
    if !drop_offsets.is_empty() {
        drop_offsets.sort_unstable();
        drop_offsets.dedup();
        out.retain(|off| drop_offsets.binary_search(off).is_err());
    }
    out.sort_unstable();
}

/// Conservative check for scripts requiring dictionary/LSTM word segmentation (Thai, Lao,
/// Myanmar, Khmer, CJK). Non-complex scripts use the fast zero-payload word segmenter.
#[inline]
fn has_complex_script(s: &str) -> bool {
    if s.is_ascii() {
        return false;
    }
    s.chars().any(|c| {
        let cp = c as u32;
        cp >= 0x0E00
            && matches!(
                cp,
                0x0E00..=0x109F
                    | 0x1780..=0x17FF
                    | 0x1950..=0x19DF
                    | 0x1A20..=0x1AAF
                    | 0x2E80..=0x9FFF
                    | 0xA9E0..=0xA9FF
                    | 0xAA60..=0xAA7F
                    | 0xF900..=0xFAFF
                    | 0xFE30..=0xFE4F
                    | 0xFF00..=0xFFEF
                    | 0x20000..=0x3FFFF
            )
    })
}

/// Finds the byte position right after the last `\n` or `\u{2029}` inside `bytes[lo..hi]`.
fn last_sentence_sep_end(bytes: &[u8], lo: usize, hi: usize) -> Option<usize> {
    let mut i = hi;
    while i > lo {
        i -= 1;
        if bytes[i] == b'\n' {
            return Some(i + 1);
        }
        if bytes[i] == 0xA9 && i >= lo + 2 && bytes[i - 1] == 0x80 && bytes[i - 2] == 0xE2 {
            return Some(i + 1);
        }
    }
    None
}

/// Returns `true` when a break at `rel` inside `slice` cannot be suppressed or shifted by bytes
/// at or after `slice.len()` under UAX #29 sentence rules.
fn is_sentence_break_final_right(slice: &str, rel: usize, hi_anchored: bool) -> bool {
    if hi_anchored {
        return true;
    }
    if rel >= slice.len() {
        return false;
    }
    let before = &slice.as_bytes()[..rel];
    if before.ends_with(b"\n") || before.ends_with(PARA_SEP_UTF8) {
        return true;
    }
    // Once a break is followed by any alphabetic char or paragraph separator inside `slice`,
    // lookahead rules (SB5-SB11) are decided within `slice`.
    let tail = &slice[rel..];
    for ch in tail.chars() {
        if ch.is_ascii_alphabetic()
            || ch == '\n'
            || ch == '\u{2029}'
            || (!ch.is_ascii() && ch.is_alphabetic())
        {
            return true;
        }
    }
    false
}

/// Computes verified sentence breaks in `text[w_lo..w_hi]` as `(byte_offset, u16_offset)` pairs.
fn compute_sentence_window(
    text: &str,
    range: (usize, usize),
    w_lo_u16: i64,
    anchored: (bool, bool),
    raw_breaks: &mut Vec<usize>,
    out: &mut Vec<(usize, i64)>,
) {
    let (w_lo, w_hi) = range;
    let (lo_anchored, hi_anchored) = anchored;
    let slice = &text[w_lo..w_hi];
    raw_breaks.clear();
    let seg = SentenceSegmenter::new(SentenceBreakInvariantOptions::default());
    raw_breaks.extend(seg.segment_str(slice));
    if slice.contains('\u{2029}') {
        for (idx, _) in slice.match_indices('\u{2029}') {
            raw_breaks.push(idx + PARA_SEP_UTF8.len());
        }
        raw_breaks.sort_unstable();
    }
    raw_breaks.dedup();

    // Without a left anchor, skip breaks up through the first alphanumeric character so sentence
    // terminators right before `w_lo` cannot leave missing context (e.g. SB7 abbreviations).
    let min_rel = if lo_anchored {
        0
    } else {
        slice
            .char_indices()
            .find(|(_, c)| c.is_alphanumeric())
            .map_or(slice.len(), |(i, c)| i + c.len_utf8())
    };

    out.clear();
    let mut prev_b = 0_usize;
    let mut cur_u16 = w_lo_u16;
    for &rel in raw_breaks.iter() {
        if rel > slice.len() {
            continue;
        }
        if rel > prev_b {
            cur_u16 += i64::from(utf16_len(&slice[prev_b..rel]));
            prev_b = rel;
        }
        if rel == 0 && !lo_anchored {
            continue;
        }
        if !lo_anchored && rel <= min_rel {
            continue;
        }
        if !is_sentence_break_final_right(slice, rel, hi_anchored) {
            continue;
        }
        out.push((w_lo + rel, cur_u16));
    }
}

/// Computes verified word breaks in `text[w_lo..w_hi]` as `(byte_offset, u16_offset)` pairs,
/// applying the same mid-word punctuation and hyphen adjustments as [`boundaries_u16`].
fn compute_word_window(
    text: &str,
    range: (usize, usize),
    w_lo_u16: i64,
    anchored: (bool, bool),
    scratch: (&mut Vec<usize>, &mut Vec<i64>),
    out: &mut Vec<(usize, i64)>,
) {
    let (w_lo, w_hi) = range;
    let (lo_anchored, hi_anchored) = anchored;
    let (raw_breaks, u16_breaks) = scratch;
    let slice = &text[w_lo..w_hi];
    raw_breaks.clear();
    let complex = has_complex_script(slice);
    if complex {
        let seg = WordSegmenter::new_auto(WordBreakInvariantOptions::default());
        raw_breaks.extend(seg.segment_str(slice));
    } else {
        let seg = WordSegmenter::new_for_non_complex_scripts(WordBreakInvariantOptions::default());
        raw_breaks.extend(seg.segment_str(slice));
    }
    if raw_breaks.first() != Some(&0) {
        raw_breaks.insert(0, 0);
    }
    if raw_breaks.last() != Some(&slice.len()) {
        raw_breaks.push(slice.len());
    }

    u16_breaks.clear();
    let mut prev_b = 0_usize;
    let mut cur_u16 = 0_i64;
    for &rel in raw_breaks.iter() {
        if rel > prev_b {
            cur_u16 += i64::from(utf16_len(&slice[prev_b..rel]));
            prev_b = rel;
        }
        u16_breaks.push(cur_u16);
    }
    adjust_jdk_word_boundaries(slice, u16_breaks);
    u16_breaks.dedup();

    out.clear();
    let mut cursor_rel = 0_usize;
    let mut cursor_u16 = 0_i64;
    for &rel_u16 in u16_breaks.iter() {
        if rel_u16 == 0 && !lo_anchored {
            continue;
        }
        while cursor_rel < slice.len() && cursor_u16 < rel_u16 {
            let Some(ch) = slice[cursor_rel..].chars().next() else {
                break;
            };
            cursor_rel += ch.len_utf8();
            cursor_u16 += ch.len_utf16() as i64;
        }
        if cursor_rel == slice.len() && !hi_anchored {
            continue;
        }
        out.push((w_lo + cursor_rel, w_lo_u16 + rel_u16));
    }
}

/// Lazily computes verified sentence or word break offsets around requested positions instead of
/// segmenting the entire document upfront.
struct LocalBreaks<'a> {
    text: &'a str,
    scanner: BoundaryScanner,
    content_len: i64,
    cursor: Utf16Cursor<'a>,
    cached: Vec<(usize, i64)>,
    safe_lo_u16: i64,
    safe_hi_u16: i64,
    lo_is_bof: bool,
    hi_is_eof: bool,
    has_cache: bool,
    raw_breaks: Vec<usize>,
    u16_breaks: Vec<i64>,
}

impl<'a> LocalBreaks<'a> {
    fn new(text: &'a str, scanner: BoundaryScanner, content_len: i64) -> Self {
        Self {
            text,
            scanner,
            content_len,
            cursor: Utf16Cursor::new(text),
            cached: Vec::new(),
            safe_lo_u16: 0,
            safe_hi_u16: 0,
            lo_is_bof: false,
            hi_is_eof: false,
            has_cache: false,
            raw_breaks: Vec::new(),
            u16_breaks: Vec::new(),
        }
    }

    fn build_window(
        &mut self,
        b_target: usize,
        b_target_u16: i64,
        pad_left: usize,
        pad_right: usize,
    ) {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        let (w_lo, w_hi, lo_anchored, hi_anchored) = match self.scanner {
            BoundaryScanner::Sentence => {
                let raw_lo = b_target.saturating_sub(pad_left);
                let (w_lo, lo_anc) = if raw_lo == 0 {
                    (0, true)
                } else {
                    let snapped = snap_byte_floor(self.text, raw_lo);
                    if let Some(sep_end) =
                        last_sentence_sep_end(bytes, snapped, b_target.saturating_sub(1))
                    {
                        (sep_end, true)
                    } else {
                        (snapped, false)
                    }
                };
                let raw_hi = b_target.saturating_add(pad_right).min(len);
                let (w_hi, hi_anc) = if raw_hi == len {
                    (len, true)
                } else {
                    let snapped = snap_byte_ceil(self.text, raw_hi);
                    // Avoid splitting `\r\n` at either boundary.
                    let adjusted = if snapped < len
                        && snapped > 0
                        && bytes[snapped - 1] == b'\r'
                        && bytes[snapped] == b'\n'
                    {
                        snapped + 1
                    } else {
                        snapped
                    };
                    (adjusted, adjusted == len)
                };
                (w_lo, w_hi, lo_anc, hi_anc)
            }
            BoundaryScanner::Word | BoundaryScanner::Chars => {
                let mut w_lo = b_target.saturating_sub(pad_left.max(1));
                while w_lo > 0
                    && !(bytes[w_lo - 1].is_ascii_whitespace()
                        && !bytes[w_lo].is_ascii_whitespace())
                {
                    w_lo -= 1;
                }
                let mut w_hi = b_target.saturating_add(pad_right.max(1)).min(len);
                while w_hi < len
                    && !(bytes[w_hi].is_ascii_whitespace()
                        && (w_hi == 0 || !bytes[w_hi - 1].is_ascii_whitespace()))
                {
                    w_hi += 1;
                }
                // Whitespace boundaries isolate UAX #29 word rules and hyphen joins; drop outer
                // synthetic bounds when not at BOF/EOF so only verified interior breaks remain.
                (w_lo, w_hi, w_lo == 0, w_hi == len)
            }
        };

        let w_lo_u16 = b_target_u16 - i64::from(utf16_len(&self.text[w_lo..b_target]));
        match self.scanner {
            BoundaryScanner::Sentence => compute_sentence_window(
                self.text,
                (w_lo, w_hi),
                w_lo_u16,
                (lo_anchored, hi_anchored),
                &mut self.raw_breaks,
                &mut self.cached,
            ),
            BoundaryScanner::Word | BoundaryScanner::Chars => compute_word_window(
                self.text,
                (w_lo, w_hi),
                w_lo_u16,
                (lo_anchored, hi_anchored),
                (&mut self.raw_breaks, &mut self.u16_breaks),
                &mut self.cached,
            ),
        }

        self.lo_is_bof = w_lo == 0;
        self.hi_is_eof = w_hi == len;
        if let (Some(&(_, first_u16)), Some(&(_, last_u16))) =
            (self.cached.first(), self.cached.last())
        {
            self.safe_lo_u16 = if self.lo_is_bof { 0 } else { first_u16 };
            self.safe_hi_u16 = if self.hi_is_eof {
                self.content_len
            } else {
                last_u16
            };
            self.has_cache = true;
        } else {
            self.has_cache = false;
        }
    }

    fn initial_pad(&self) -> usize {
        match self.scanner {
            BoundaryScanner::Sentence => SENT_INITIAL_PAD,
            BoundaryScanner::Word | BoundaryScanner::Chars => WORD_INITIAL_PAD,
        }
    }

    /// Last break strictly before `offset` in UTF-16 units, returning `(byte_offset, u16_offset)`.
    fn preceding(&mut self, offset: i64) -> (usize, i64) {
        if offset <= 0 {
            return (0, 0);
        }
        if self.has_cache
            && (offset > self.safe_lo_u16 || self.lo_is_bof)
            && (offset <= self.safe_hi_u16 || self.hi_is_eof)
        {
            let idx = self.cached.partition_point(|&(_, u)| u < offset);
            if idx > 0 {
                return self.cached[idx - 1];
            }
            if self.lo_is_bof {
                return (0, 0);
            }
        }

        let target_u16 = u32::try_from(offset).unwrap_or(u32::MAX);
        let b_target = self.cursor.byte_floor(target_u16);
        let b_target_u16 = i64::from(self.cursor.u16_of_byte(b_target));
        let len = self.text.len();
        let mut pad_left = self.initial_pad();
        let pad_right = self.initial_pad();
        loop {
            let eff_left = if pad_left >= b_target {
                b_target
            } else {
                pad_left
            };
            self.build_window(b_target, b_target_u16, eff_left, pad_right);
            if self.has_cache {
                let idx = self.cached.partition_point(|&(_, u)| u < offset);
                if idx > 0 {
                    return self.cached[idx - 1];
                }
            }
            if self.lo_is_bof || eff_left >= b_target {
                return (0, 0);
            }
            pad_left = pad_left.saturating_mul(4).min(len);
        }
    }

    /// First break strictly after `offset` in UTF-16 units, or `None` when none exists.
    fn following(&mut self, offset: i64) -> Option<(usize, i64)> {
        if offset >= self.content_len {
            return None;
        }
        if self.has_cache
            && (offset >= self.safe_lo_u16 || self.lo_is_bof)
            && (offset < self.safe_hi_u16 || self.hi_is_eof)
        {
            let idx = self.cached.partition_point(|&(_, u)| u <= offset);
            if let Some(&hit) = self.cached.get(idx) {
                return Some(hit);
            }
            if self.hi_is_eof {
                return None;
            }
        }

        let clamped = offset.max(0);
        let target_u16 = u32::try_from(clamped).unwrap_or(u32::MAX);
        let b_target = self.cursor.byte_floor(target_u16);
        let b_target_u16 = i64::from(self.cursor.u16_of_byte(b_target));
        let len = self.text.len();
        let rem_right = len.saturating_sub(b_target);
        let pad_left = self.initial_pad();
        let mut pad_right = self.initial_pad();
        loop {
            let eff_right = if pad_right >= rem_right {
                rem_right
            } else {
                pad_right
            };
            self.build_window(b_target, b_target_u16, pad_left, eff_right);
            if self.has_cache {
                let idx = self.cached.partition_point(|&(_, u)| u <= offset);
                if let Some(&hit) = self.cached.get(idx) {
                    return Some(hit);
                }
            }
            if self.hi_is_eof || eff_right >= rem_right {
                return None;
            }
            pad_right = pad_right.saturating_mul(4).min(len);
        }
    }
}

struct Scanner<'a> {
    text_bytes: &'a [u8],
    bounded: bool,
    main: LocalBreaks<'a>,
    inner: Option<LocalBreaks<'a>>,
    max_len: i64,
    window_start: i64,
    window_end: i64,
    window_end_byte: usize,
    inner_start: i64,
    inner_start_byte: usize,
    inner_end: i64,
    inner_end_byte: usize,
}

impl<'a> Scanner<'a> {
    fn inner_breaks(&mut self) -> &mut LocalBreaks<'a> {
        let text = self.main.text;
        let content_len = self.main.content_len;
        self.inner
            .get_or_insert_with(|| LocalBreaks::new(text, BoundaryScanner::Word, content_len))
    }

    fn is_hard_break(&self, byte_end: usize) -> bool {
        byte_end <= self.text_bytes.len() && self.text_bytes[..byte_end].ends_with(PARA_SEP_UTF8)
    }

    fn preceding(&mut self, offset: i64) -> i64 {
        if !self.bounded {
            let (sb, su) = self.main.preceding(offset);
            self.inner_start_byte = sb;
            self.inner_start = su;
            match self.main.following(offset - 1) {
                Some((eb, eu)) => {
                    self.inner_end_byte = eb;
                    self.inner_end = eu;
                }
                None => {
                    self.inner_end_byte = self.text_bytes.len();
                    self.inner_end = i64::MAX;
                }
            }
            return self.inner_start;
        }
        if offset > self.window_start && offset < self.window_end {
            self.inner_start = self.inner_end;
            self.inner_start_byte = self.inner_end_byte;
            self.inner_end = self.window_end;
            self.inner_end_byte = self.window_end_byte;
        } else {
            let (wsb, wsu) = self.main.preceding(offset);
            self.window_start = wsu;
            self.inner_start = wsu;
            self.inner_start_byte = wsb;
            match self.main.following(offset - 1) {
                Some((web, weu)) => {
                    self.window_end = weu;
                    self.window_end_byte = web;
                    self.inner_end = weu;
                    self.inner_end_byte = web;
                }
                None => {
                    self.window_end = -1;
                    self.window_end_byte = self.text_bytes.len();
                    self.inner_end = -1;
                    self.inner_end_byte = self.text_bytes.len();
                }
            }
            while self.inner_end >= 0
                && self.inner_end - self.inner_start < self.max_len
                && !self.is_hard_break(self.inner_end_byte)
            {
                let Some((neb, neu)) = self.main.following(self.inner_end) else {
                    break;
                };
                if neu - self.inner_start > self.max_len {
                    break;
                }
                self.window_end = neu;
                self.window_end_byte = neb;
                self.inner_end = neu;
                self.inner_end_byte = neb;
            }
        }
        if self.inner_end - self.inner_start > self.max_len {
            if offset - self.max_len > self.inner_start {
                let (wb, wu) = self.inner_breaks().preceding(offset - self.max_len);
                if wu > self.inner_start {
                    self.inner_start = wu;
                    self.inner_start_byte = wb;
                }
            }
            let remaining = (self.max_len - (offset - self.inner_start)).max(0);
            if offset + remaining < self.window_end {
                match self.inner_breaks().following(offset + remaining) {
                    Some((eb, eu)) if eu < self.window_end => {
                        self.inner_end = eu;
                        self.inner_end_byte = eb;
                    }
                    _ => {
                        self.inner_end = self.window_end;
                        self.inner_end_byte = self.window_end_byte;
                    }
                }
            }
        }
        self.inner_start
    }
}

struct Passage {
    start: i64,
    start_byte: usize,
    end: i64,
    end_byte: usize,
    score: f32,
    matches: Vec<usize>,
}

impl Passage {
    fn empty() -> Self {
        Self {
            start: -1,
            start_byte: 0,
            end: -1,
            end_byte: 0,
            score: 0.0,
            matches: Vec::new(),
        }
    }
}

fn weight(content_len: i64, doc_freq: usize) -> f32 {
    let num_docs = 1.0 + content_len as f32 / PIVOT;
    (K1 + 1.0) * (1.0 + (f64::from(num_docs) + 0.5) / (doc_freq as f64 + 0.5)).ln() as f32
}

fn score(
    passage: &Passage,
    spans: &[HighlightSpan],
    doc_freq: &HashMap<&str, usize>,
    len: i64,
) -> f32 {
    let mut in_passage: Vec<(&str, usize)> = Vec::new();
    for &i in &passage.matches {
        let term = spans[i].term.as_str();
        match in_passage.iter_mut().find(|(t, _)| *t == term) {
            Some(entry) => entry.1 += 1,
            None => in_passage.push((term, 1)),
        }
    }
    let passage_len = (passage.end - passage.start) as f32;
    let norm = K1 * ((1.0 - B) + B * (passage_len / PIVOT));
    let mut total = 0.0_f64;
    for (term, freq) in in_passage {
        let tf = freq as f32 / (freq as f32 + norm);
        total += f64::from(tf * weight(len, doc_freq[term]));
    }
    total *= f64::from(1.0 + 1.0 / (PIVOT + passage.start as f32).ln());
    total as f32
}

/// Passages for `spans` (sorted by start), best `max_passages` of them, in document order or
/// by score.
pub(super) fn select_bounded(
    text: &str,
    spans: &[HighlightSpan],
    scanner_kind: BoundaryScanner,
    fragment_size: usize,
    max_passages: usize,
    order: HighlightOrder,
) -> Vec<ScoredPassage> {
    if text.is_empty() || spans.is_empty() {
        return Vec::new();
    }
    let content_len = i64::from(utf16_len(text));
    // Words and sentences without a size limit are cut at the plain breaks.
    let bounded = scanner_kind == BoundaryScanner::Sentence && fragment_size > 0;
    let mut scanner = Scanner {
        text_bytes: text.as_bytes(),
        bounded,
        main: LocalBreaks::new(text, scanner_kind, content_len),
        inner: None,
        max_len: i64::try_from(fragment_size).unwrap_or(i64::MAX),
        window_start: -1,
        window_end: -1,
        window_end_byte: text.len(),
        inner_start: -1,
        inner_start_byte: 0,
        inner_end: 0,
        inner_end_byte: 0,
    };
    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for s in spans {
        *doc_freq.entry(s.term.as_str()).or_default() += 1;
    }

    let mut queue: Vec<Passage> = Vec::new();
    let mut passage = Passage::empty();
    let add = |mut p: Passage, queue: &mut Vec<Passage>| -> Passage {
        if p.start == -1 {
            return p;
        }
        p.score = score(&p, spans, &doc_freq, content_len);
        let lowest = |q: &[Passage]| {
            q.iter()
                .enumerate()
                .min_by(|a, b| {
                    a.1.score
                        .total_cmp(&b.1.score)
                        .then(a.1.start.cmp(&b.1.start))
                })
                .map(|(i, _)| i)
        };
        if queue.len() == max_passages
            && let Some(i) = lowest(queue)
            && p.score < queue[i].score
        {
            return Passage::empty();
        }
        queue.push(p);
        if queue.len() > max_passages
            && let Some(i) = lowest(queue)
        {
            queue.swap_remove(i);
        }
        Passage::empty()
    };

    for (i, span) in spans.iter().enumerate() {
        let start = i64::from(span.start_utf16);
        let end = i64::from(span.end_utf16);
        if start < content_len && end > content_len {
            continue;
        }
        if start >= passage.end {
            passage = add(
                std::mem::replace(&mut passage, Passage::empty()),
                &mut queue,
            );
            if start >= content_len {
                break;
            }
            let p_start = scanner.preceding(start + 1);
            if p_start >= 0 {
                passage.start = p_start;
                passage.start_byte = scanner.inner_start_byte;
            } else {
                passage.start = 0;
                passage.start_byte = 0;
            }
            if scanner.inner_end <= content_len {
                passage.end = scanner.inner_end;
                passage.end_byte = scanner.inner_end_byte.min(text.len());
            } else {
                passage.end = content_len;
                passage.end_byte = text.len();
            }
        }
        passage.matches.push(i);
    }
    add(passage, &mut queue);

    queue.sort_by_key(|p| p.start);
    if order == HighlightOrder::Score {
        queue.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    queue
        .into_iter()
        .filter_map(|p| {
            let start = snap_byte_floor(text, p.start_byte);
            let end = snap_byte_ceil(text, p.end_byte).max(start);
            let raw = &text[start..end];
            let slice = raw.trim();
            let start = start + (raw.len() - raw.trim_start().len());
            let end = start + slice.len();
            (end > start).then_some(ScoredPassage {
                start_byte: start,
                end_byte: end,
                score: f64::from(p.score),
            })
        })
        .collect()
}
