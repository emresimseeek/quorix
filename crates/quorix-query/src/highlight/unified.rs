//! The `unified` highlighter with the `sentence` or `word` boundary scanner: passages are cut
//! around each match following OpenSearch's `BoundedBreakIteratorScanner` over ICU4J 2.4 sentence
//! and word break rules, and scored with Lucene's default passage scorer.

use hashbrown::HashMap;

use super::break_rules::{
    is_safe_word_window_boundary, sentence_boundaries, sentence_from_known_break,
    sentence_next_after, sentence_prev_and_next, word_boundaries, word_window,
};
use super::config::{BoundaryScanner, HighlightOrder};
use super::extract::HighlightSpan;
use super::scoring::ScoredPassage;
use super::utf16::{Utf16Cursor, snap_byte_ceil, snap_byte_floor, utf16_len};

const K1: f32 = 1.2;
const B: f32 = 0.75;
const PIVOT: f32 = 87.0;
const PARA_SEP_UTF8: &[u8] = "\u{2029}".as_bytes();
const WORD_INITIAL_PAD: usize = 64;

/// Break offsets in UTF-16 units using ICU4J 2.4 break rules for `sentence` and `word`.
pub(super) fn boundaries_u16(text: &str, scanner: BoundaryScanner) -> Vec<i64> {
    let raw = match scanner {
        BoundaryScanner::Sentence => sentence_boundaries(text),
        BoundaryScanner::Word => word_boundaries(text),
        BoundaryScanner::Chars => {
            let mut b: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
            b.push(text.len());
            b
        }
    };
    let mut out = Vec::with_capacity(raw.len());
    let mut units = 0_i64;
    let mut next = raw.into_iter().peekable();
    for (byte, ch) in text.char_indices() {
        while next.next_if(|&b| b <= byte).is_some() {
            out.push(units);
        }
        units += ch.len_utf16() as i64;
    }
    for _ in next {
        out.push(units);
    }
    out.dedup();
    out
}

/// Lazily computes verified word break offsets around requested positions instead of scanning the
/// entire document upfront.
struct LocalWordBreaks<'a> {
    text: &'a str,
    content_len: i64,
    cursor: Utf16Cursor<'a>,
    cached: Vec<(usize, i64)>,
    safe_lo_u16: i64,
    safe_hi_u16: i64,
    lo_is_bof: bool,
    hi_is_eof: bool,
    has_cache: bool,
}

impl<'a> LocalWordBreaks<'a> {
    fn new(text: &'a str, content_len: i64) -> Self {
        Self {
            text,
            content_len,
            cursor: Utf16Cursor::new(text),
            cached: Vec::new(),
            safe_lo_u16: 0,
            safe_hi_u16: 0,
            lo_is_bof: false,
            hi_is_eof: false,
            has_cache: false,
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
        let mut w_lo = b_target.saturating_sub(pad_left.max(1));
        while w_lo > 0 && !is_safe_word_window_boundary(bytes, w_lo) {
            w_lo -= 1;
        }
        let mut w_hi = b_target.saturating_add(pad_right.max(1)).min(len);
        while w_hi < len && !is_safe_word_window_boundary(bytes, w_hi) {
            w_hi += 1;
        }
        let w_lo_u16 = b_target_u16 - i64::from(utf16_len(&self.text[w_lo..b_target]));
        word_window(
            self.text,
            (w_lo, w_hi),
            w_lo_u16,
            (w_lo == 0, w_hi == len),
            &mut self.cached,
        );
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
        let mut pad_left = WORD_INITIAL_PAD;
        loop {
            let eff_left = pad_left.min(b_target);
            self.build_window(b_target, b_target_u16, eff_left, WORD_INITIAL_PAD);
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
        let mut pad_right = WORD_INITIAL_PAD;
        loop {
            let eff_right = pad_right.min(rem_right);
            self.build_window(b_target, b_target_u16, WORD_INITIAL_PAD, eff_right);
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

/// Alloc-free sentence boundary cursor backed directly by ICU4J 2.4 `handlePrevious` /
/// `handleNext` rules, avoiding upfront window scanning and UTF-16 recomputation.
///
/// Tracks the last forward break returned in the current document so repeat `preceding()` calls
/// scan forward without re-triggering backward `$period` turnarounds (matching OpenSearch's
/// recorded answers on sequences like `article.\n==== Refs`).
struct SentenceCursor<'a> {
    text: &'a str,
    content_len: i64,
    cursor: Utf16Cursor<'a>,
    prev_end_byte: Option<usize>,
}

impl<'a> SentenceCursor<'a> {
    fn new(text: &'a str, content_len: i64) -> Self {
        Self {
            text,
            content_len,
            cursor: Utf16Cursor::new(text),
            prev_end_byte: None,
        }
    }

    /// Returns `((start_byte, start_u16), (end_byte, end_u16))` bracketing `offset`.
    fn prev_and_next(&mut self, offset: i64) -> ((usize, i64), (usize, i64)) {
        if offset <= 0 {
            let end_byte = sentence_next_after(self.text, 0).unwrap_or(self.text.len());
            let end_u16 = i64::from(utf16_len(&self.text[..end_byte]));
            self.prev_end_byte = Some(end_byte);
            return ((0, 0), (end_byte, end_u16));
        }
        let target_u16 = u32::try_from(offset).unwrap_or(u32::MAX);
        let anchor_byte = self.cursor.byte_floor(target_u16);
        let anchor_u16 = i64::from(self.cursor.u16_of_byte(anchor_byte));
        let (start_byte, end_byte) = match self.prev_end_byte {
            Some(known) if known <= anchor_byte => {
                sentence_from_known_break(self.text, known, anchor_byte)
            }
            _ => sentence_prev_and_next(self.text, anchor_byte),
        };
        self.prev_end_byte = Some(end_byte);
        let start_u16 = if start_byte <= anchor_byte {
            anchor_u16 - i64::from(utf16_len(&self.text[start_byte..anchor_byte]))
        } else {
            anchor_u16 + i64::from(utf16_len(&self.text[anchor_byte..start_byte]))
        };
        let end_u16 = if end_byte >= anchor_byte {
            anchor_u16 + i64::from(utf16_len(&self.text[anchor_byte..end_byte]))
        } else {
            start_u16
        };
        ((start_byte, start_u16), (end_byte, end_u16))
    }

    fn next_after(&self, cur_byte: usize, cur_u16: i64) -> Option<(usize, i64)> {
        if cur_u16 >= self.content_len || cur_byte >= self.text.len() {
            return None;
        }
        let next_byte = sentence_next_after(self.text, cur_byte)?;
        if next_byte <= cur_byte {
            return None;
        }
        let next_u16 = cur_u16 + i64::from(utf16_len(&self.text[cur_byte..next_byte]));
        Some((next_byte, next_u16))
    }
}

enum MainBreaks<'a> {
    Sentence(SentenceCursor<'a>),
    Word(LocalWordBreaks<'a>),
}

impl<'a> MainBreaks<'a> {
    fn prev_and_next(&mut self, offset: i64) -> ((usize, i64), (usize, i64)) {
        match self {
            Self::Sentence(s) => s.prev_and_next(offset),
            Self::Word(w) => {
                let start = w.preceding(offset);
                let end = w
                    .following(offset - 1)
                    .unwrap_or((w.text.len(), w.content_len));
                (start, end)
            }
        }
    }

    fn next_after(&mut self, cur_byte: usize, cur_u16: i64) -> Option<(usize, i64)> {
        match self {
            Self::Sentence(s) => s.next_after(cur_byte, cur_u16),
            Self::Word(w) => w.following(cur_u16),
        }
    }
}

struct Scanner<'a> {
    text: &'a str,
    content_len: i64,
    bounded: bool,
    split_para_sep: bool,
    main: MainBreaks<'a>,
    inner: Option<LocalWordBreaks<'a>>,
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
    fn inner_breaks(&mut self) -> &mut LocalWordBreaks<'a> {
        let text = self.text;
        let content_len = self.content_len;
        self.inner
            .get_or_insert_with(|| LocalWordBreaks::new(text, content_len))
    }

    fn is_hard_break(&self, byte_end: usize) -> bool {
        // OpenSearch `BoundedBreakIteratorScanner` expands across U+2029 inside a single value;
        // stop only when the caller joined distinct multi-value entries with U+2029.
        self.split_para_sep
            && byte_end <= self.text.len()
            && self.text.as_bytes()[..byte_end].ends_with(PARA_SEP_UTF8)
    }

    fn preceding(&mut self, offset: i64) -> i64 {
        if !self.bounded {
            let ((sb, su), (eb, eu)) = self.main.prev_and_next(offset);
            self.inner_start_byte = sb;
            self.inner_start = su;
            self.inner_end_byte = eb;
            self.inner_end = eu;
            return self.inner_start;
        }
        if offset > self.window_start && offset < self.window_end {
            self.inner_start = self.inner_end;
            self.inner_start_byte = self.inner_end_byte;
            self.inner_end = self.window_end;
            self.inner_end_byte = self.window_end_byte;
        } else {
            let ((wsb, wsu), (web, weu)) = self.main.prev_and_next(offset);
            self.window_start = wsu;
            self.inner_start = wsu;
            self.inner_start_byte = wsb;
            self.window_end = weu;
            self.window_end_byte = web;
            self.inner_end = weu;
            self.inner_end_byte = web;
            while self.inner_end >= 0
                && self.inner_end - self.inner_start < self.max_len
                && !self.is_hard_break(self.inner_end_byte)
            {
                let Some((neb, neu)) = self.main.next_after(self.inner_end_byte, self.inner_end)
                else {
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
                let limit = offset - self.max_len;
                let (wb, wu) = self.inner_breaks().preceding(limit);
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

/// Scores a passage by grouping matches on `term_id`. Exact terms each have their own `term_id`,
/// while terms expanded from one multi-term automaton (prefix, wildcard, regexp, fuzzy) share one
/// `term_id` and summed doc frequency, matching Lucene 10.6 `FieldOffsetStrategy`.
fn score(
    passage: &Passage,
    spans: &[HighlightSpan],
    doc_freq: &HashMap<usize, usize>,
    len: i64,
) -> f32 {
    let mut in_passage: Vec<(usize, usize)> = Vec::new();
    for &i in &passage.matches {
        let term_id = spans[i].term_id;
        match in_passage.iter_mut().find(|(id, _)| *id == term_id) {
            Some(entry) => entry.1 += 1,
            None => in_passage.push((term_id, 1)),
        }
    }
    let passage_len = (passage.end - passage.start) as f32;
    let norm = K1 * ((1.0 - B) + B * (passage_len / PIVOT));
    let mut total = 0.0_f64;
    for (term_id, freq) in in_passage {
        let tf = freq as f32 / (freq as f32 + norm);
        total += f64::from(tf * weight(len, doc_freq[&term_id]));
    }
    total *= f64::from(1.0_f32 + 1.0_f32 / (f64::from(PIVOT + passage.start as f32).ln() as f32));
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
    split_para_sep: bool,
) -> Vec<ScoredPassage> {
    if text.is_empty() || spans.is_empty() {
        return Vec::new();
    }
    let content_len = i64::from(utf16_len(text));
    // Words and sentences without a size limit are cut at the plain breaks.
    let bounded = scanner_kind == BoundaryScanner::Sentence && fragment_size > 0;
    let main = match scanner_kind {
        BoundaryScanner::Sentence => MainBreaks::Sentence(SentenceCursor::new(text, content_len)),
        BoundaryScanner::Word | BoundaryScanner::Chars => {
            MainBreaks::Word(LocalWordBreaks::new(text, content_len))
        }
    };
    let mut scanner = Scanner {
        text,
        content_len,
        bounded,
        split_para_sep,
        main,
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
    let mut doc_freq: HashMap<usize, usize> = HashMap::new();
    for s in spans {
        *doc_freq.entry(s.term_id).or_default() += 1;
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
            if scanner.inner_end >= 0 && scanner.inner_end <= content_len {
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
            // Matches Java `String.trim()`, which strips only code units <= U+0020 (keeps NBSP).
            let stripped_end = raw.trim_end_matches(['\u{2029}', '\0']);
            let slice = stripped_end.trim_matches(|c| c <= ' ');
            let lead = stripped_end.len() - stripped_end.trim_start_matches(|c| c <= ' ').len();
            let start = start + lead;
            let end = start + slice.len();
            (end > start).then_some(ScoredPassage {
                start_byte: start,
                end_byte: end,
                score: f64::from(p.score),
            })
        })
        .collect()
}
