//! The `plain` highlighter: re-analyzes the text and cuts fragments with Lucene's rules.
//!
//! Tokens are streamed through the analyzer in one pass with a forward UTF-16 cursor, grouped by
//! overlapping offset, marked when a query clause matches at that position, and cut by the
//! fragmenter before each later distinct group. Phrase clauses mark a token only inside a phrase
//! match, and the span fragmenter never breaks a fragment inside one.

use std::collections::{HashMap, HashSet};

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};

use super::config::ResolvedHighlightConfig;
use super::config::{DEFAULT_POST_TAG, DEFAULT_PRE_TAG, Fragmenter};
use super::extract::{
    AnalyzerKind, ExtractedQueryTerms, PhraseSpec, analyze_to_tokens, analyzer_kind,
};
use super::render::encode_text;
use super::utf16::{Utf16Cursor, utf16_len, utf16_offset_to_byte_floor};

/// Upper bound on the position combinations tried for one sloppy phrase.
const MAX_PHRASE_COMBINATIONS: usize = 50_000;

/// A token that belongs to at least one phrase clause, retained for position verification.
pub(super) struct PhraseTok {
    pub(super) term: String,
    pub(super) pos: i64,
    pub(super) start_u16: usize,
}

/// Lightweight token event buffered during single-pass phrase highlighting so the analyzer runs
/// once without allocating strings for non-matching tokens.
struct PlainEvent {
    start_byte: usize,
    end_byte: usize,
    start_u16: usize,
    end_u16: usize,
    inc: i64,
    pos: i64,
    free_match: Option<(usize, bool)>,
    mtq_term_idx: Option<u32>,
    phrase_term_idx: Option<u32>,
}

/// Overlapping tokens share a group; only marked groups need to be kept for rendering.
struct Group {
    start_byte: usize,
    end_byte: usize,
    end_u16: usize,
    marked: bool,
}

struct Frag {
    start_byte: usize,
    end_byte: usize,
    found_ids: Vec<usize>,
    found_mtq: HashSet<String>,
}

impl Frag {
    fn new(start_byte: usize, end_byte: usize) -> Self {
        Self {
            start_byte,
            end_byte,
            found_ids: Vec::new(),
            found_mtq: HashSet::new(),
        }
    }

    fn record_match(&mut self, term_id: usize, term: &str, exact: bool) {
        if exact {
            if !self.found_ids.contains(&term_id) {
                self.found_ids.push(term_id);
            }
        } else if !self.found_mtq.contains(term) {
            self.found_mtq.insert(term.to_owned());
        }
    }

    fn distinct_count(&self) -> usize {
        self.found_ids.len() + self.found_mtq.len()
    }
}

/// Lucene's `SimpleSpanFragmenter` / `SimpleFragmenter` state.
struct FragmentState {
    span: bool,
    size: usize,
    text_len_u16: usize,
    position: i64,
    wait_for_pos: i64,
    num_frags: usize,
}

impl FragmentState {
    fn is_new_fragment(
        &mut self,
        term: &str,
        inc: i64,
        end_u16: usize,
        ranges: &HashMap<String, Vec<(i64, i64)>>,
    ) -> bool {
        if self.span {
            self.position += inc;
            if self.wait_for_pos <= self.position {
                self.wait_for_pos = -1;
            } else if self.wait_for_pos != -1 {
                return false;
            }
            if !ranges.is_empty()
                && let Some(spans) = ranges.get(term)
                && let Some(&(_, end)) = spans.iter().find(|(start, _)| *start == self.position)
            {
                self.wait_for_pos = end + 1;
            }
            let is_new = end_u16 >= self.size.saturating_mul(self.num_frags)
                && self.text_len_u16.saturating_sub(end_u16) >= (self.size >> 1);
            if is_new {
                self.num_frags += 1;
            }
            is_new
        } else {
            let is_new = end_u16 >= self.size.saturating_mul(self.num_frags);
            if is_new {
                self.num_frags += 1;
            }
            is_new
        }
    }
}

/// Highlighted fragments of `text`, at most `number_of_fragments` of them (the whole text when
/// that is `0`), in the order the request asks for.
pub(super) fn plain_fragments(
    text: &str,
    extracted: &ExtractedQueryTerms,
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    cfg: &ResolvedHighlightConfig<'_>,
) -> Vec<String> {
    if matches!(analyzer_kind(analyzer_name), AnalyzerKind::Shingle(..)) {
        return plain_fragments_shingle(text, extracted, registry, analyzer_name, cfg);
    }
    let Some(analyzer) = resolve_plain_analyzer(registry, analyzer_name) else {
        return Vec::new();
    };
    let has_phrases = !extracted.phrase_specs().is_empty();
    let buf_cap = if analyzer.char_filter_count() > 0 || analyzer.has_stream_filter() {
        text.len()
    } else {
        64
    };
    let mut scratch = AnalysisScratch::with_capacity(
        buf_cap,
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut cursor = Utf16Cursor::new(text);

    let mut state = FragmentState {
        span: cfg.fragmenter == Fragmenter::Span,
        size: cfg.fragment_size,
        text_len_u16: utf16_len(text) as usize,
        position: -1,
        wait_for_pos: -1,
        num_frags: 1,
    };
    let whole_text = cfg.number_of_fragments == 0;
    let no_match_size = cfg.no_match_size;
    let mut no_match_done = no_match_size == 0;
    let mut no_match_end = 0_usize;
    let mut frags = vec![Frag::new(0, text.len())];
    let mut marked_ranges: Vec<(usize, usize)> = Vec::new();
    let mut group: Option<Group> = None;
    let mut last_end_byte = 0_usize;
    let mut prev_pos = 0_i64;
    let mut saw_token = false;

    if has_phrases {
        let mut phrase_term_list: Vec<&str> = Vec::new();
        let mut phrase_term_ids: HashMap<&str, u32> = HashMap::new();
        for term in extracted
            .phrase_specs()
            .iter()
            .flat_map(|p| p.tokens.iter().map(String::as_str))
        {
            if let Ok(next_id) = u32::try_from(phrase_term_list.len())
                && !phrase_term_ids.contains_key(term)
            {
                phrase_term_ids.insert(term, next_id);
                phrase_term_list.push(term);
            }
        }
        let mut phrase_tokens: Vec<PhraseTok> = Vec::new();
        let mut mtq_terms: Vec<String> = Vec::new();
        let mut events: Vec<PlainEvent> = Vec::new();
        while let Some(tok) = stream.next_token() {
            let start_u16 = tok.start_utf16 as usize;
            let end_u16 = tok.end_utf16 as usize;
            if !no_match_done {
                if end_u16 >= no_match_size {
                    if end_u16 == no_match_size {
                        no_match_end = no_match_size;
                    }
                    no_match_done = true;
                } else {
                    no_match_end = end_u16;
                }
            }
            let abs_pos = prev_pos + i64::from(tok.pos_inc);
            let inc = abs_pos - prev_pos;
            let pos = abs_pos - 1;
            prev_pos = abs_pos;
            let phrase_term_idx = phrase_term_ids.get(tok.text).copied();
            if tok.end_utf16 > tok.start_utf16 && phrase_term_idx.is_some() {
                phrase_tokens.push(PhraseTok {
                    term: tok.text.to_owned(),
                    pos,
                    start_u16,
                });
            }
            let Some((start_byte, end_byte)) =
                cursor.span_to_byte_range(tok.start_utf16, tok.end_utf16)
            else {
                continue;
            };
            saw_token = true;
            let free_match = extracted.match_free_term(tok.text);
            let mtq_term_idx = if matches!(free_match, Some((_, false))) {
                let idx = u32::try_from(mtq_terms.len()).ok();
                if idx.is_some() {
                    mtq_terms.push(tok.text.to_owned());
                }
                idx
            } else {
                None
            };
            events.push(PlainEvent {
                start_byte,
                end_byte,
                start_u16,
                end_u16,
                inc,
                pos,
                free_match,
                mtq_term_idx,
                phrase_term_idx,
            });
        }
        if !saw_token {
            return Vec::new();
        }
        let ranges = phrase_ranges_from_positions(extracted, &phrase_tokens);
        for ev in events {
            let term_for_state = ev
                .phrase_term_idx
                .map_or("", |i| phrase_term_list[i as usize]);
            if let Some(g) = group.take_if(|g| ev.start_u16 >= g.end_u16) {
                last_end_byte = last_end_byte.max(g.end_byte);
                if g.marked {
                    marked_ranges.push((g.start_byte, g.end_byte));
                }
                if !whole_text && state.is_new_fragment(term_for_state, ev.inc, ev.end_u16, &ranges)
                {
                    frags.push(Frag::new(last_end_byte, text.len()));
                }
            }
            let match_info = if let Some((id, exact)) = ev.free_match {
                Some((
                    id,
                    exact,
                    ev.mtq_term_idx
                        .map_or("", |i| mtq_terms[i as usize].as_str()),
                ))
            } else if let Some(p_idx) = ev.phrase_term_idx {
                let term = phrase_term_list[p_idx as usize];
                if ranges
                    .get(term)
                    .is_some_and(|spans| spans.iter().any(|&(s, e)| s <= ev.pos && ev.pos <= e))
                {
                    extracted.match_exact_id(term).map(|id| (id, true, term))
                } else {
                    None
                }
            } else {
                None
            };
            let marked = match_info.is_some();
            if let Some((id, exact, term)) = match_info
                && let Some(frag) = frags.last_mut()
            {
                frag.record_match(id, term, exact);
            }
            match group.as_mut() {
                Some(g) => {
                    g.start_byte = g.start_byte.min(ev.start_byte);
                    g.end_byte = g.end_byte.max(ev.end_byte);
                    g.end_u16 = g.end_u16.max(ev.end_u16);
                    g.marked |= marked;
                }
                None => {
                    group = Some(Group {
                        start_byte: ev.start_byte,
                        end_byte: ev.end_byte,
                        end_u16: ev.end_u16,
                        marked,
                    });
                }
            }
        }
    } else {
        let empty_ranges: HashMap<String, Vec<(i64, i64)>> = HashMap::new();
        while let Some(tok) = stream.next_token() {
            let start_u16 = tok.start_utf16 as usize;
            let end_u16 = tok.end_utf16 as usize;
            if !no_match_done {
                if end_u16 >= no_match_size {
                    if end_u16 == no_match_size {
                        no_match_end = no_match_size;
                    }
                    no_match_done = true;
                } else {
                    no_match_end = end_u16;
                }
            }
            let Some((start_byte, end_byte)) =
                cursor.span_to_byte_range(tok.start_utf16, tok.end_utf16)
            else {
                continue;
            };
            saw_token = true;
            let abs_pos = prev_pos + i64::from(tok.pos_inc);
            let inc = abs_pos - prev_pos;
            prev_pos = abs_pos;

            if let Some(g) = group.take_if(|g| start_u16 >= g.end_u16) {
                last_end_byte = last_end_byte.max(g.end_byte);
                if g.marked {
                    marked_ranges.push((g.start_byte, g.end_byte));
                }
                if !whole_text && state.is_new_fragment(tok.text, inc, end_u16, &empty_ranges) {
                    frags.push(Frag::new(last_end_byte, text.len()));
                }
            }

            let match_info = extracted.match_free_term(tok.text);
            let marked = match_info.is_some();
            if let Some((id, exact)) = match_info
                && let Some(frag) = frags.last_mut()
            {
                frag.record_match(id, tok.text, exact);
            }

            match group.as_mut() {
                Some(g) => {
                    g.start_byte = g.start_byte.min(start_byte);
                    g.end_byte = g.end_byte.max(end_byte);
                    g.end_u16 = g.end_u16.max(end_u16);
                    g.marked |= marked;
                }
                None => {
                    group = Some(Group {
                        start_byte,
                        end_byte,
                        end_u16,
                        marked,
                    });
                }
            }
        }
        if !saw_token {
            return Vec::new();
        }
    }
    if let Some(g) = group
        && g.marked
    {
        marked_ranges.push((g.start_byte, g.end_byte));
    }
    for i in 1..frags.len() {
        frags[i - 1].end_byte = frags[i].start_byte;
    }

    let pre = cfg.pre_tags.first().map_or(DEFAULT_PRE_TAG, String::as_str);
    let post = cfg
        .post_tags
        .first()
        .map_or(DEFAULT_POST_TAG, String::as_str);
    let mut chosen: Vec<(usize, &Frag)> = frags
        .iter()
        .enumerate()
        .filter(|(_, f)| f.distinct_count() > 0)
        .collect();
    if chosen.is_empty() {
        if no_match_end == 0 {
            return Vec::new();
        }
        let byte_end =
            utf16_offset_to_byte_floor(text, u32::try_from(no_match_end).unwrap_or(u32::MAX));
        let slice = &text[..byte_end];
        return if slice.is_empty() {
            Vec::new()
        } else {
            vec![slice.to_owned()]
        };
    }
    // The highlighter returns the best fragment first whatever `order` says; equal scores keep
    // document order.
    chosen.sort_by(|a, b| {
        b.1.distinct_count()
            .cmp(&a.1.distinct_count())
            .then(a.0.cmp(&b.0))
    });
    chosen.truncate(cfg.number_of_fragments.max(1));
    chosen
        .into_iter()
        .map(|(_, frag)| render(text, frag, &marked_ranges, pre, post, cfg.html))
        .collect()
}

fn resolve_plain_analyzer(
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
) -> Option<std::sync::Arc<quorix_analysis::Analyzer>> {
    let base = match analyzer_kind(analyzer_name) {
        AnalyzerKind::Plain(name)
        | AnalyzerKind::SaytRoot(name)
        | AnalyzerKind::Shingle(_, name) => name,
    };
    registry.get(base).or_else(|| registry.get("standard"))
}

fn plain_fragments_shingle(
    text: &str,
    extracted: &ExtractedQueryTerms,
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    cfg: &ResolvedHighlightConfig<'_>,
) -> Vec<String> {
    let has_phrases = !extracted.phrase_specs().is_empty();
    let tokens = analyze_to_tokens(registry, analyzer_name, text);
    let ranges = if has_phrases {
        let phrase_tokens: Vec<PhraseTok> = tokens
            .iter()
            .map(|(term, pos_u32, s_u16, _)| PhraseTok {
                term: term.clone(),
                pos: i64::from(*pos_u32) - 1,
                start_u16: *s_u16 as usize,
            })
            .collect();
        phrase_ranges_from_positions(extracted, &phrase_tokens)
    } else {
        HashMap::new()
    };
    let mut cursor = Utf16Cursor::new(text);
    let mut state = FragmentState {
        span: cfg.fragmenter == Fragmenter::Span,
        size: cfg.fragment_size,
        text_len_u16: utf16_len(text) as usize,
        position: -1,
        wait_for_pos: -1,
        num_frags: 1,
    };
    let whole_text = cfg.number_of_fragments == 0;
    let mut frags = vec![Frag::new(0, text.len())];
    let mut marked_ranges: Vec<(usize, usize)> = Vec::new();
    let mut group: Option<Group> = None;
    let mut last_end_byte = 0_usize;
    let mut prev_pos = 0_i64;
    let mut saw_token = false;
    for (term, pos_u32, s_u16, e_u16) in tokens {
        let Some((start_byte, end_byte)) = cursor.span_to_byte_range(s_u16, e_u16) else {
            continue;
        };
        saw_token = true;
        let abs_pos = i64::from(pos_u32);
        let inc = abs_pos - prev_pos;
        let pos = abs_pos - 1;
        prev_pos = abs_pos;
        let start_u16 = s_u16 as usize;
        let end_u16 = e_u16 as usize;
        if let Some(g) = group.take_if(|g| start_u16 >= g.end_u16) {
            last_end_byte = last_end_byte.max(g.end_byte);
            if g.marked {
                marked_ranges.push((g.start_byte, g.end_byte));
            }
            if !whole_text && state.is_new_fragment(&term, inc, end_u16, &ranges) {
                frags.push(Frag::new(last_end_byte, text.len()));
            }
        }
        let match_info = if let Some((id, exact)) = extracted.match_free_term(&term) {
            Some((id, exact))
        } else if has_phrases
            && ranges
                .get(&term)
                .is_some_and(|spans| spans.iter().any(|&(s, e)| s <= pos && pos <= e))
        {
            extracted.match_exact_id(&term).map(|id| (id, true))
        } else {
            None
        };
        let marked = match_info.is_some();
        if let Some((id, exact)) = match_info
            && let Some(frag) = frags.last_mut()
        {
            frag.record_match(id, &term, exact);
        }
        match group.as_mut() {
            Some(g) => {
                g.start_byte = g.start_byte.min(start_byte);
                g.end_byte = g.end_byte.max(end_byte);
                g.end_u16 = g.end_u16.max(end_u16);
                g.marked |= marked;
            }
            None => {
                group = Some(Group {
                    start_byte,
                    end_byte,
                    end_u16,
                    marked,
                });
            }
        }
    }
    if !saw_token {
        return Vec::new();
    }
    if let Some(g) = group
        && g.marked
    {
        marked_ranges.push((g.start_byte, g.end_byte));
    }
    for i in 1..frags.len() {
        frags[i - 1].end_byte = frags[i].start_byte;
    }
    let pre = cfg.pre_tags.first().map_or(DEFAULT_PRE_TAG, String::as_str);
    let post = cfg
        .post_tags
        .first()
        .map_or(DEFAULT_POST_TAG, String::as_str);
    let mut chosen: Vec<(usize, &Frag)> = frags
        .iter()
        .enumerate()
        .filter(|(_, f)| f.distinct_count() > 0)
        .collect();
    chosen.sort_by(|a, b| {
        b.1.distinct_count()
            .cmp(&a.1.distinct_count())
            .then(a.0.cmp(&b.0))
    });
    chosen.truncate(cfg.number_of_fragments.max(1));
    chosen
        .into_iter()
        .map(|(_, frag)| render(text, frag, &marked_ranges, pre, post, cfg.html))
        .collect()
}

/// Drops the spans of terms that only a phrase matches when they lie outside every match of it.
pub(super) fn retain_phrase_matches(
    text: &str,
    extracted: &ExtractedQueryTerms,
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    spans: &mut Vec<super::extract::HighlightSpan>,
) {
    if extracted.phrase_specs().is_empty() {
        return;
    }
    let Some(analyzer) = resolve_plain_analyzer(registry, analyzer_name) else {
        return;
    };
    let tokens = collect_phrase_tokens(text, extracted, &analyzer);
    let ranges = phrase_ranges_from_positions(extracted, &tokens);
    let pos_by_start: HashMap<usize, i64> = tokens.iter().map(|t| (t.start_u16, t.pos)).collect();
    spans.retain(|s| {
        extracted.matches_free_term(&s.term)
            || ranges.get(&s.term).is_some_and(|spans| {
                pos_by_start
                    .get(&(s.start_utf16 as usize))
                    .is_some_and(|p| spans.iter().any(|&(a, b)| a <= *p && *p <= b))
            })
    });
}

fn render(
    text: &str,
    frag: &Frag,
    marked_ranges: &[(usize, usize)],
    pre: &str,
    post: &str,
    html: bool,
) -> String {
    let mut out = String::with_capacity(frag.end_byte - frag.start_byte + 16);
    let mut cursor = frag.start_byte;
    let first = marked_ranges.partition_point(|&(start, _)| start < frag.start_byte);
    for &(start, end) in &marked_ranges[first..] {
        if start >= frag.end_byte {
            break;
        }
        if start >= cursor && end <= frag.end_byte {
            out.push_str(&encode_text(&text[cursor..start], html));
            out.push_str(pre);
            out.push_str(&encode_text(&text[start..end], html));
            out.push_str(post);
            cursor = end;
        }
    }
    out.push_str(&encode_text(&text[cursor..frag.end_byte], html));
    out
}

/// Collects only tokens whose text appears in a phrase spec, streaming with minimal allocations.
fn collect_phrase_tokens(
    text: &str,
    extracted: &ExtractedQueryTerms,
    analyzer: &quorix_analysis::Analyzer,
) -> Vec<PhraseTok> {
    let phrase_terms: HashSet<&str> = extracted
        .phrase_specs()
        .iter()
        .flat_map(|p| p.tokens.iter().map(String::as_str))
        .collect();
    if phrase_terms.is_empty() {
        return Vec::new();
    }
    let buf_cap = if analyzer.char_filter_count() > 0 || analyzer.has_stream_filter() {
        text.len()
    } else {
        64
    };
    let mut scratch = AnalysisScratch::with_capacity(
        buf_cap,
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut out = Vec::new();
    let mut prev_pos = 0_i64;
    while let Some(tok) = stream.next_token() {
        let abs_pos = prev_pos + i64::from(tok.pos_inc);
        prev_pos = abs_pos;
        if tok.end_utf16 > tok.start_utf16 && phrase_terms.contains(tok.text) {
            out.push(PhraseTok {
                term: tok.text.to_owned(),
                pos: abs_pos - 1,
                start_u16: tok.start_utf16 as usize,
            });
        }
    }
    out
}

/// Inclusive position ranges of the phrase matches, per term that only phrases match.
pub(super) fn phrase_ranges_from_positions(
    extracted: &ExtractedQueryTerms,
    tokens: &[PhraseTok],
) -> HashMap<String, Vec<(i64, i64)>> {
    let mut out: HashMap<String, Vec<(i64, i64)>> = HashMap::new();
    if extracted.phrase_specs().is_empty() || tokens.is_empty() {
        return out;
    }
    let mut positions: HashMap<&str, Vec<i64>> = HashMap::new();
    for tok in tokens {
        positions
            .entry(tok.term.as_str())
            .or_default()
            .push(tok.pos);
    }
    for phrase in extracted.phrase_specs() {
        let matches = phrase_matches(phrase, &positions);
        for term in &phrase.tokens {
            if extracted.matches_free_term(term) {
                continue;
            }
            let ranges = out.entry(term.clone()).or_default();
            for m in &matches {
                if !ranges.contains(m) {
                    ranges.push(*m);
                }
            }
        }
    }
    for ranges in out.values_mut() {
        ranges.sort_unstable();
    }
    out
}

/// `(first, last)` positions of the phrase matches: in order and exact for `slop == 0`, any order
/// within `slop` extra positions otherwise.
fn phrase_matches(phrase: &PhraseSpec, positions: &HashMap<&str, Vec<i64>>) -> Vec<(i64, i64)> {
    let lists: Option<Vec<&Vec<i64>>> = phrase
        .tokens
        .iter()
        .map(|t| positions.get(t.as_str()))
        .collect();
    let Some(lists) = lists else {
        return Vec::new();
    };
    let last_rel = phrase.rel_pos.last().copied().unwrap_or(0);
    if phrase.slop == 0 {
        return lists[0]
            .iter()
            .filter(|&&p0| {
                lists
                    .iter()
                    .zip(&phrase.rel_pos)
                    .all(|(list, rel)| list.binary_search(&(p0 + rel)).is_ok())
            })
            .map(|&p0| (p0, p0 + last_rel))
            .collect();
    }
    // Per first position, the narrowest window that fits.
    let mut best: HashMap<i64, i64> = HashMap::new();
    let mut chosen = Vec::with_capacity(lists.len());
    let mut budget = MAX_PHRASE_COMBINATIONS;
    collect_sloppy(
        &lists,
        i64::from(phrase.slop),
        &mut chosen,
        &mut best,
        &mut budget,
    );
    let mut out: Vec<(i64, i64)> = best.into_iter().collect();
    out.sort_unstable();
    out
}

fn collect_sloppy(
    lists: &[&Vec<i64>],
    slop: i64,
    chosen: &mut Vec<i64>,
    best: &mut HashMap<i64, i64>,
    budget: &mut usize,
) {
    if chosen.len() == lists.len() {
        let lo = chosen.iter().copied().min().unwrap_or(0);
        let hi = chosen.iter().copied().max().unwrap_or(0);
        if hi - lo + 1 - chosen.len() as i64 <= slop {
            let end = best.entry(lo).or_insert(hi);
            *end = (*end).min(hi);
        }
        return;
    }
    for &p in lists[chosen.len()] {
        if *budget == 0 {
            return;
        }
        if chosen.contains(&p) {
            continue;
        }
        *budget -= 1;
        chosen.push(p);
        collect_sloppy(lists, slop, chosen, best, budget);
        chosen.pop();
    }
}

#[cfg(test)]
mod tests {
    use quorix_analysis::AnalyzerRegistry;
    use quorix_common::SecurityContext;

    use crate::dsl::parse_query_dsl;
    use crate::highlight::{HighlightContext, highlight_field, parse_highlight_request};

    fn run(query: &str, highlight: &str, text: &str) -> Vec<String> {
        let registry = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let ctx = HighlightContext::without_segment(&registry, &sec);
        let query = parse_query_dsl(query).unwrap();
        let request = parse_highlight_request(highlight).unwrap();
        highlight_field("t", text, &query, &request, &ctx).unwrap()
    }

    const PLAIN: &str = r#"{"fields":{"t":{"type":"plain","fragment_size":10}}}"#;

    #[test]
    fn a_phrase_marks_only_the_matched_positions_and_stays_in_one_fragment() {
        let frags = run(
            r#"{"match_phrase":{"t":"quick fox"}}"#,
            PLAIN,
            "quick fox quick running",
        );
        assert_eq!(frags, ["<em>quick</em> <em>fox</em> quick running"]);
    }

    #[test]
    fn plain_terms_mark_every_occurrence() {
        let frags = run(
            r#"{"match":{"t":"quick"}}"#,
            r#"{"fields":{"t":{"type":"plain"}}}"#,
            "quick fox quick running",
        );
        assert_eq!(frags, ["<em>quick</em> fox <em>quick</em> running"]);
    }

    #[test]
    fn the_simple_fragmenter_breaks_inside_a_phrase() {
        let frags = run(
            r#"{"match_phrase":{"t":"quick fox"}}"#,
            r#"{"fields":{"t":{"type":"plain","fragment_size":10,"fragmenter":"simple"}}}"#,
            "quick fox quick running",
        );
        assert_eq!(frags, ["<em>quick</em> <em>fox</em>"]);
    }
}
