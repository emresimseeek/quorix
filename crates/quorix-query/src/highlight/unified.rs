//! The `unified` highlighter with the `sentence` boundary scanner: passages are cut around each
//! match the way a sentence break iterator bounded by the fragment size does, and scored with
//! the length and frequency weights of the default passage scorer.

use std::collections::HashMap;

use super::config::{BoundaryScanner, HighlightOrder};
use super::extract::HighlightSpan;
use super::scoring::{ScoredPassage, compute_boundaries};
use super::utf16::{utf16_len, utf16_offset_to_byte_ceil, utf16_offset_to_byte_floor};

const K1: f32 = 1.2;
const B: f32 = 0.75;
const PIVOT: f32 = 87.0;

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
        out.retain(|off| !drop_offsets.contains(off));
    }
    out.sort_unstable();
}

/// Last break before `offset`, or the first one.
fn preceding(b: &[i64], offset: i64) -> i64 {
    let idx = b.partition_point(|&x| x < offset);
    if idx == 0 { b[0] } else { b[idx - 1] }
}

/// First break after `offset`, `-1` when there is none.
fn following(b: &[i64], offset: i64) -> i64 {
    let idx = b.partition_point(|&x| x <= offset);
    b.get(idx).copied().unwrap_or(-1)
}

struct Scanner<'a> {
    bounded: bool,
    main: &'a [i64],
    inner: &'a [i64],
    /// Offsets right after a paragraph mark: a passage never grows across them.
    hard_breaks: Vec<i64>,
    max_len: i64,
    window_start: i64,
    window_end: i64,
    inner_start: i64,
    inner_end: i64,
}

impl Scanner<'_> {
    fn preceding(&mut self, offset: i64) -> i64 {
        if !self.bounded {
            self.inner_start = preceding(self.main, offset);
            let end = following(self.main, offset - 1);
            self.inner_end = if end == -1 { i64::MAX } else { end };
            return self.inner_start;
        }
        if offset > self.window_start && offset < self.window_end {
            self.inner_start = self.inner_end;
            self.inner_end = self.window_end;
        } else {
            self.window_start = preceding(self.main, offset);
            self.inner_start = self.window_start;
            self.window_end = following(self.main, offset - 1);
            self.inner_end = self.window_end;
            while self.inner_end - self.inner_start < self.max_len
                && self.hard_breaks.binary_search(&self.inner_end).is_err()
            {
                let new_end = following(self.main, self.inner_end);
                if new_end == -1 || new_end - self.inner_start > self.max_len {
                    break;
                }
                self.window_end = new_end;
                self.inner_end = new_end;
            }
        }
        if self.inner_end - self.inner_start > self.max_len {
            if offset - self.max_len > self.inner_start {
                self.inner_start = self
                    .inner_start
                    .max(preceding(self.inner, offset - self.max_len));
            }
            let remaining = (self.max_len - (offset - self.inner_start)).max(0);
            if offset + remaining < self.window_end {
                let end = following(self.inner, offset + remaining);
                self.inner_end = if end == -1 {
                    self.window_end
                } else {
                    self.window_end.min(end)
                };
            }
        }
        self.inner_start
    }
}

struct Passage {
    start: i64,
    end: i64,
    score: f32,
    matches: Vec<usize>,
}

impl Passage {
    fn empty() -> Self {
        Self {
            start: -1,
            end: -1,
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
    let content_len = i64::from(utf16_len(text));
    let main = boundaries_u16(text, scanner_kind);
    let inner = boundaries_u16(text, BoundaryScanner::Word);
    if main.is_empty() || inner.is_empty() {
        return Vec::new();
    }
    let mut hard_breaks = Vec::new();
    let mut units = 0_i64;
    for ch in text.chars() {
        units += ch.len_utf16() as i64;
        if ch == '\u{2029}' {
            hard_breaks.push(units);
        }
    }
    // Words and sentences without a size limit are cut at the plain breaks.
    let bounded = scanner_kind == BoundaryScanner::Sentence && fragment_size > 0;
    let mut scanner = Scanner {
        bounded,
        main: &main,
        inner: &inner,
        hard_breaks,
        max_len: i64::try_from(fragment_size).unwrap_or(i64::MAX),
        window_start: -1,
        window_end: -1,
        inner_start: -1,
        inner_end: 0,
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
            passage.start = scanner.preceding(start + 1).max(0);
            passage.end = scanner.inner_end.min(content_len);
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
            let start = utf16_offset_to_byte_floor(text, u32::try_from(p.start).ok()?);
            let end = utf16_offset_to_byte_ceil(text, u32::try_from(p.end).ok()?);
            let slice = text[start..end].trim();
            let start = start + (text[start..end].len() - text[start..end].trim_start().len());
            let end = start + slice.len();
            (end > start).then_some(ScoredPassage {
                start_byte: start,
                end_byte: end,
                score: f64::from(p.score),
            })
        })
        .collect()
}
