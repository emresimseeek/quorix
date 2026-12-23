//! ICU4X boundary scanning (`SentenceSegmenter`, `WordSegmenter`, `Chars`), passage generation,
//! and Lucene 10 BM25 passage scoring (`UnifiedHighlighter` `DefaultPassageScorer` style).

use std::collections::HashMap;

use icu_segmenter::options::{SentenceBreakInvariantOptions, WordBreakInvariantOptions};
use icu_segmenter::{SentenceSegmenter, WordSegmenter};

use super::config::{BoundaryScanner, HighlightOrder, HighlightType};
use super::extract::HighlightSpan;
use super::utf16::{
    byte_to_utf16_offset, snap_byte_ceil, snap_byte_floor, utf16_len, utf16_offset_to_byte_ceil,
    utf16_offset_to_byte_floor,
};

/// Lucene `DefaultPassageScorer` BM25 length saturation parameter.
pub const PASSAGE_BM25_K1: f64 = 1.2;
/// Lucene `DefaultPassageScorer` BM25 length normalization parameter.
pub const PASSAGE_BM25_B: f64 = 0.8;
/// Lucene `DefaultPassageScorer` pivot length (in characters/UTF-16 units).
pub const PASSAGE_BM25_PIVOT: f64 = 87.0;

/// A candidate text passage bounded by valid UTF-8 character offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredPassage {
    /// Inclusive UTF-8 byte start offset.
    pub start_byte: usize,
    /// Exclusive UTF-8 byte end offset.
    pub end_byte: usize,
    /// BM25 passage score.
    pub score: f64,
}

/// Computes sorted UTF-8 byte boundaries using the configured [`BoundaryScanner`].
///
/// Always includes `0` and `text.len()`, and every returned offset is guaranteed to lie on a
/// valid UTF-8 character boundary.
#[must_use]
pub fn compute_boundaries(text: &str, scanner: BoundaryScanner) -> Vec<usize> {
    if text.is_empty() {
        return vec![0];
    }
    match scanner {
        BoundaryScanner::Sentence => {
            let segmenter = SentenceSegmenter::new(SentenceBreakInvariantOptions::default());
            let mut b: Vec<usize> = segmenter.segment_str(text).collect();
            if b.first() != Some(&0) {
                b.insert(0, 0);
            }
            if b.last() != Some(&text.len()) {
                b.push(text.len());
            }
            b
        }
        BoundaryScanner::Word => {
            let segmenter = WordSegmenter::new_auto(WordBreakInvariantOptions::default());
            let mut b: Vec<usize> = segmenter.segment_str(text).collect();
            if b.first() != Some(&0) {
                b.insert(0, 0);
            }
            if b.last() != Some(&text.len()) {
                b.push(text.len());
            }
            b
        }
        BoundaryScanner::Chars => {
            let mut b: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
            b.push(text.len());
            b
        }
    }
}

/// Selects and orders the top passages for `text` given extracted match spans.
#[must_use]
pub fn select_passages(
    text: &str,
    spans: &[HighlightSpan],
    highlight_type: HighlightType,
    scanner: BoundaryScanner,
    fragment_size: usize,
    number_of_fragments: usize,
    order: HighlightOrder,
) -> Vec<ScoredPassage> {
    if text.is_empty() || spans.is_empty() {
        return Vec::new();
    }

    // `number_of_fragments == 0`: return the entire field with all matches highlighted.
    if number_of_fragments == 0 {
        let score = score_passage(text, 0, text.len(), spans);
        return vec![ScoredPassage {
            start_byte: 0,
            end_byte: text.len(),
            score,
        }];
    }

    if highlight_type == HighlightType::Unified
        && matches!(scanner, BoundaryScanner::Sentence | BoundaryScanner::Word)
    {
        return super::unified::select_bounded(
            text,
            spans,
            scanner,
            fragment_size,
            number_of_fragments,
            order,
        );
    }

    let boundaries = compute_boundaries(text, scanner);
    let target_len = fragment_size.max(1);
    let candidates = match highlight_type {
        HighlightType::Unified => build_unified_passages(text, spans, &boundaries, target_len),
        HighlightType::Fvh => build_window_passages(text, spans, &boundaries, target_len),
        HighlightType::Plain => build_plain_passages(text, spans, &boundaries, target_len),
    };

    if candidates.is_empty() {
        return Vec::new();
    }

    // Rank candidates by descending BM25 score, tie-break by document start offset ascending.
    let mut ranked = candidates;
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.start_byte.cmp(&b.start_byte))
    });

    // Greedily select top `number_of_fragments` non-overlapping passages.
    let mut selected: Vec<ScoredPassage> =
        Vec::with_capacity(number_of_fragments.min(ranked.len()));
    for cand in ranked {
        if selected.len() >= number_of_fragments {
            break;
        }
        let overlaps = selected
            .iter()
            .any(|s| cand.start_byte < s.end_byte && cand.end_byte > s.start_byte);
        if !overlaps {
            selected.push(cand);
        }
    }

    // Apply requested ordering (`score` vs document order).
    match order {
        HighlightOrder::Score => {
            selected.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.start_byte.cmp(&b.start_byte))
            });
        }
        HighlightOrder::None => {
            selected.sort_by_key(|p| p.start_byte);
        }
    }

    selected
}

/// Builds sentence/boundary-aligned candidate passages for [`HighlightType::Unified`].
fn build_unified_passages(
    text: &str,
    spans: &[HighlightSpan],
    boundaries: &[usize],
    target_len: usize,
) -> Vec<ScoredPassage> {
    if boundaries.len() < 2 {
        return Vec::new();
    }

    let mut passages = Vec::new();
    let mut i = 0_usize;
    while i + 1 < boundaries.len() {
        let mut p_start = boundaries[i];
        let mut p_end = boundaries[i + 1];

        // Trim leading whitespace inside the segment boundary cleanly.
        let trimmed_start = p_start
            + text[p_start..p_end]
                .char_indices()
                .find(|(_, c)| !c.is_whitespace())
                .map_or(0, |(idx, _)| idx);
        p_start = trimmed_start;

        // Only emit passages that contain at least one match span.
        let has_match = spans
            .iter()
            .any(|s| s.start_byte < p_end && s.end_byte > p_start);
        if !has_match {
            i += 1;
            continue;
        }

        // If the matched boundary slice is shorter than `target_len`, grow by merging adjacent
        // boundaries while staying within ~`target_len` UTF-16 units (unless a single match
        // requires more).
        let mut j = i + 1;
        while j + 1 < boundaries.len() {
            let cur_len = utf16_len(&text[p_start..p_end]) as usize;
            let next_end = boundaries[j + 1];
            let next_len = utf16_len(&text[p_start..next_end]) as usize;
            if cur_len >= target_len || next_len > target_len.saturating_mul(3) / 2 {
                break;
            }
            p_end = next_end;
            j += 1;
        }

        // Trim trailing whitespace.
        let trimmed_end = p_start + text[p_start..p_end].trim_end().len();
        if trimmed_end > p_start {
            let seg_len = utf16_len(&text[p_start..trimmed_end]) as usize;
            let seg_match_count = spans
                .iter()
                .filter(|s| s.start_byte < trimmed_end && s.end_byte > p_start)
                .count();
            if seg_len > target_len.saturating_mul(3) / 2
                && (seg_match_count > 1 || seg_len > target_len.saturating_mul(2))
            {
                // Sentence exceeds the requested fragment_size: split into word-boundary chunks
                // around target_len so multiple matches produce distinct fragments (OpenSearch
                // UnifiedHighlighter LengthGoalBreakIterator behavior).
                let slice = &text[p_start..trimmed_end];
                let word_bounds = compute_boundaries(slice, BoundaryScanner::Word);
                let mut c_idx = 0_usize;
                while c_idx + 1 < word_bounds.len() {
                    let mut c_start = p_start + word_bounds[c_idx];
                    let lead = text[c_start..trimmed_end]
                        .char_indices()
                        .find(|(_, c)| !c.is_whitespace())
                        .map_or(0, |(idx, _)| idx);
                    c_start += lead;
                    if c_start >= trimmed_end {
                        break;
                    }
                    let mut c_end_idx = c_idx + 1;
                    while c_end_idx + 1 < word_bounds.len() {
                        let cand_end = p_start + word_bounds[c_end_idx];
                        let cand_len = utf16_len(&text[c_start..cand_end]) as usize;
                        if cand_len >= target_len {
                            break;
                        }
                        c_end_idx += 1;
                    }
                    let mut c_end = p_start + word_bounds[c_end_idx];
                    c_end = c_start + text[c_start..c_end].trim_end().len();
                    if c_end > c_start {
                        let chunk_spans: Vec<&HighlightSpan> = spans
                            .iter()
                            .filter(|s| s.start_byte < c_end && s.end_byte > c_start)
                            .collect();
                        let chunk_len = utf16_len(&text[c_start..c_end]) as usize;
                        if chunk_spans.len() > 1
                            && (chunk_len > target_len
                                || (c_start > p_start && chunk_len < target_len))
                        {
                            // Multiple distinct matches inside a chunk that either exceeds
                            // `target_len` or started late after an unmatched prefix: split into
                            // separate non-overlapping fragments, expanding the first fragment
                            // backwards across word boundaries to reach `target_len`.
                            let mut prev_end = c_start;
                            for (si, sp) in chunk_spans.iter().enumerate() {
                                let frag_end = if si + 1 == chunk_spans.len() {
                                    c_end
                                } else {
                                    sp.end_byte.min(c_end)
                                };
                                let frag_start = if si == 0 && c_start > p_start {
                                    let mut expanded = c_start;
                                    let mut w_idx = c_idx;
                                    while w_idx > 0
                                        && (utf16_len(&text[expanded..frag_end]) as usize)
                                            < target_len
                                    {
                                        w_idx -= 1;
                                        let cand = p_start + word_bounds[w_idx];
                                        let lead = text[cand..frag_end]
                                            .char_indices()
                                            .find(|(_, c)| !c.is_whitespace())
                                            .map_or(0, |(idx, _)| idx);
                                        expanded = cand + lead;
                                    }
                                    expanded
                                } else if si == 0 {
                                    prev_end
                                } else {
                                    sp.start_byte.max(prev_end)
                                };
                                let s_trim = frag_start
                                    + text[frag_start..frag_end]
                                        .char_indices()
                                        .find(|(_, c)| !c.is_whitespace())
                                        .map_or(0, |(idx, _)| idx);
                                let e_trim = s_trim + text[s_trim..frag_end].trim_end().len();
                                if e_trim > s_trim {
                                    let score = score_passage(text, s_trim, e_trim, spans);
                                    passages.push(ScoredPassage {
                                        start_byte: s_trim,
                                        end_byte: e_trim,
                                        score,
                                    });
                                }
                                prev_end = frag_end;
                            }
                        } else if !chunk_spans.is_empty() {
                            let score = score_passage(text, c_start, c_end, spans);
                            passages.push(ScoredPassage {
                                start_byte: c_start,
                                end_byte: c_end,
                                score,
                            });
                        }
                    }
                    c_idx = c_end_idx;
                }
            } else {
                let score = score_passage(text, p_start, trimmed_end, spans);
                passages.push(ScoredPassage {
                    start_byte: p_start,
                    end_byte: trimmed_end,
                    score,
                });
            }
        }
        i = j;
    }
    passages
}

/// Builds match-centered fixed-size windows snapped to scanner boundaries for [`HighlightType::Fvh`].
fn build_window_passages(
    text: &str,
    spans: &[HighlightSpan],
    boundaries: &[usize],
    target_len: usize,
) -> Vec<ScoredPassage> {
    let mut passages = Vec::new();
    let half = (target_len / 2) as u32;
    let total_u16 = utf16_len(text);

    for span in spans {
        let mid_u16 = span.start_utf16 + (span.end_utf16.saturating_sub(span.start_utf16)) / 2;
        let win_start_u16 = mid_u16.saturating_sub(half);
        let win_end_u16 = (win_start_u16.saturating_add(target_len as u32)).min(total_u16);

        let raw_start = utf16_offset_to_byte_floor(text, win_start_u16);
        let raw_end = utf16_offset_to_byte_ceil(text, win_end_u16);

        let mut p_start = snap_to_boundary_floor(boundaries, raw_start).min(span.start_byte);
        let mut p_end = snap_to_boundary_ceil(boundaries, raw_end).max(span.end_byte);

        // If snapping produced an overly large window (e.g. a very long sentence), fall back to
        // safe raw UTF-8 char boundaries around the match.
        let snapped_u16 = utf16_len(&text[p_start..p_end]) as usize;
        if snapped_u16 > target_len.saturating_mul(2) && target_len >= 8 {
            p_start = snap_byte_floor(text, raw_start).min(span.start_byte);
            p_end = snap_byte_ceil(text, raw_end).max(span.end_byte);
        }

        let p_start_trim = p_start
            + text[p_start..p_end]
                .char_indices()
                .find(|(_, c)| !c.is_whitespace())
                .map_or(0, |(idx, _)| idx);
        let p_end_trim = p_start_trim + text[p_start_trim..p_end].trim_end().len();
        if p_end_trim > p_start_trim {
            let score = score_passage(text, p_start_trim, p_end_trim, spans);
            passages.push(ScoredPassage {
                start_byte: p_start_trim,
                end_byte: p_end_trim,
                score,
            });
        }
    }
    passages
}

/// Builds linear boundary-snapped fragments for [`HighlightType::Plain`].
fn build_plain_passages(
    text: &str,
    spans: &[HighlightSpan],
    boundaries: &[usize],
    target_len: usize,
) -> Vec<ScoredPassage> {
    build_unified_passages(text, spans, boundaries, target_len)
}

/// Computes Lucene 10 BM25 passage score (omitting the constant `(k1 + 1)` factor per repo rule).
///
/// ```text
/// norm = k1 * (1 - b + b * (passage_len_utf16 / pivot))
/// score = sum_{distinct term t} (weight(t) * tf(t) / (tf(t) + norm)) + diversity_bonus
/// ```
#[must_use]
pub fn score_passage(
    text: &str,
    start_byte: usize,
    end_byte: usize,
    spans: &[HighlightSpan],
) -> f64 {
    let p_start = snap_byte_floor(text, start_byte);
    let p_end = snap_byte_ceil(text, end_byte).max(p_start);
    let passage_len = f64::from(utf16_len(&text[p_start..p_end]).max(1));

    let mut term_counts: HashMap<usize, (f64, f64)> = HashMap::new();
    let mut prev_term: Option<usize> = None;
    let mut proximity_transitions = 0_u32;

    for s in spans {
        if s.end_byte <= p_start || s.start_byte >= p_end {
            continue;
        }
        let entry = term_counts
            .entry(s.term_id)
            .or_insert((0.0, f64::from(s.weight.max(0.01))));
        entry.0 += 1.0;
        if let Some(pt) = prev_term
            && pt != s.term_id
        {
            proximity_transitions += 1;
        }
        prev_term = Some(s.term_id);
    }

    if term_counts.is_empty() {
        return 0.0;
    }

    let norm = PASSAGE_BM25_K1
        * (1.0 - PASSAGE_BM25_B + PASSAGE_BM25_B * (passage_len / PASSAGE_BM25_PIVOT));

    let mut score = 0.0_f64;
    for &(tf, weight) in term_counts.values() {
        score += weight * tf / (tf + norm);
    }

    // Small diversity & proximity bonus favoring passages with multiple distinct query terms.
    let distinct = term_counts.len() as f64;
    score += 0.1 * (distinct - 1.0).max(0.0);
    score += 0.05 * f64::from(proximity_transitions);

    let _ = byte_to_utf16_offset;
    score
}

fn snap_to_boundary_floor(boundaries: &[usize], pos: usize) -> usize {
    let idx = boundaries.partition_point(|&b| b <= pos);
    if idx == 0 { 0 } else { boundaries[idx - 1] }
}

fn snap_to_boundary_ceil(boundaries: &[usize], pos: usize) -> usize {
    let idx = boundaries.partition_point(|&b| b < pos);
    if idx >= boundaries.len() {
        *boundaries.last().unwrap_or(&pos)
    } else {
        boundaries[idx]
    }
}
