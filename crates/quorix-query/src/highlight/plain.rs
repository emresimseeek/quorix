//! The `plain` highlighter: re-analyzes the text and cuts fragments with Lucene's rules.
//!
//! Tokens are grouped by offset, a group is marked when a query clause matches its token at that
//! position, and the fragmenter decides before each later group whether a new fragment starts.
//! Phrase clauses mark a token only inside a phrase match, and the span fragmenter never breaks
//! a fragment inside one.

use std::collections::{HashMap, HashSet};

use quorix_analysis::AnalyzerRegistry;

use super::config::ResolvedHighlightConfig;
use super::config::{DEFAULT_POST_TAG, DEFAULT_PRE_TAG, Fragmenter};
use super::extract::{ExtractedQueryTerms, PhraseSpec, analyze_to_tokens};
use super::render::encode_text;
use super::utf16::{utf16_len, utf16_span_to_byte_range};

/// Upper bound on the position combinations tried for one sloppy phrase.
const MAX_PHRASE_COMBINATIONS: usize = 50_000;

struct Tok {
    term: String,
    /// Position of the token (the first token of the text is at `0` when its increment is `1`).
    pos: i64,
    /// Position increment over the previous token.
    inc: i64,
    start_u16: usize,
    end_u16: usize,
    start_byte: usize,
    end_byte: usize,
}

/// Tokens that start at or after the end of the previous group; overlapping ones share a group.
struct Group {
    start_byte: usize,
    end_byte: usize,
    end_u16: usize,
    marked: bool,
}

struct Frag {
    start_byte: usize,
    end_byte: usize,
    found: HashSet<String>,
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
    fn is_new_fragment(&mut self, tok: &Tok, ranges: &HashMap<String, Vec<(i64, i64)>>) -> bool {
        if self.span {
            self.position += tok.inc;
            if self.wait_for_pos <= self.position {
                self.wait_for_pos = -1;
            } else if self.wait_for_pos != -1 {
                return false;
            }
            if let Some(spans) = ranges.get(&tok.term)
                && let Some(&(_, end)) = spans.iter().find(|(start, _)| *start == self.position)
            {
                self.wait_for_pos = end + 1;
            }
            let is_new = tok.end_u16 >= self.size.saturating_mul(self.num_frags)
                && self.text_len_u16.saturating_sub(tok.end_u16) >= (self.size >> 1);
            if is_new {
                self.num_frags += 1;
            }
            is_new
        } else {
            let is_new = tok.end_u16 >= self.size.saturating_mul(self.num_frags);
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
    let tokens = tokens_of(text, registry, analyzer_name);
    if tokens.is_empty() {
        return Vec::new();
    }
    let ranges = phrase_ranges(extracted, &tokens);
    let marks = |tok: &Tok| -> bool {
        extracted.matches_free_term(&tok.term)
            || ranges
                .get(&tok.term)
                .is_some_and(|spans| spans.iter().any(|&(s, e)| s <= tok.pos && tok.pos <= e))
    };

    let mut state = FragmentState {
        span: cfg.fragmenter == Fragmenter::Span,
        size: cfg.fragment_size,
        text_len_u16: utf16_len(text) as usize,
        position: -1,
        wait_for_pos: -1,
        num_frags: 1,
    };
    let whole_text = cfg.number_of_fragments == 0;
    let mut frags = vec![Frag {
        start_byte: 0,
        end_byte: text.len(),
        found: HashSet::new(),
    }];
    let mut groups: Vec<Group> = Vec::new();
    let mut group: Option<Group> = None;
    let mut last_end_byte = 0_usize;

    for tok in &tokens {
        if let Some(g) = group.take_if(|g| tok.start_u16 >= g.end_u16) {
            last_end_byte = last_end_byte.max(g.end_byte);
            groups.push(g);
            if !whole_text && state.is_new_fragment(tok, &ranges) {
                frags.push(Frag {
                    start_byte: last_end_byte,
                    end_byte: text.len(),
                    found: HashSet::new(),
                });
            }
        }
        let marked = marks(tok);
        if marked && let Some(frag) = frags.last_mut() {
            frag.found.insert(tok.term.clone());
        }
        match group.as_mut() {
            Some(g) => {
                g.start_byte = g.start_byte.min(tok.start_byte);
                g.end_byte = g.end_byte.max(tok.end_byte);
                g.end_u16 = g.end_u16.max(tok.end_u16);
                g.marked |= marked;
            }
            None => {
                group = Some(Group {
                    start_byte: tok.start_byte,
                    end_byte: tok.end_byte,
                    end_u16: tok.end_u16,
                    marked,
                });
            }
        }
    }
    groups.extend(group);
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
        .filter(|(_, f)| !f.found.is_empty())
        .collect();
    // The highlighter returns the best fragment first whatever `order` says; equal scores keep
    // document order.
    chosen.sort_by(|a, b| b.1.found.len().cmp(&a.1.found.len()).then(a.0.cmp(&b.0)));
    chosen.truncate(cfg.number_of_fragments.max(1));
    chosen
        .into_iter()
        .map(|(_, frag)| render(text, frag, &groups, pre, post, cfg.html))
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
    let tokens = tokens_of(text, registry, analyzer_name);
    let ranges = phrase_ranges(extracted, &tokens);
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

fn render(text: &str, frag: &Frag, groups: &[Group], pre: &str, post: &str, html: bool) -> String {
    let mut out = String::with_capacity(frag.end_byte - frag.start_byte + 16);
    let mut cursor = frag.start_byte;
    for g in groups {
        if g.marked && g.start_byte >= cursor && g.end_byte <= frag.end_byte {
            out.push_str(&encode_text(&text[cursor..g.start_byte], html));
            out.push_str(pre);
            out.push_str(&encode_text(&text[g.start_byte..g.end_byte], html));
            out.push_str(post);
            cursor = g.end_byte;
        }
    }
    out.push_str(&encode_text(&text[cursor..frag.end_byte], html));
    out
}

fn tokens_of(text: &str, registry: &AnalyzerRegistry, analyzer_name: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut prev_pos = 0_i64;
    for (term, pos, start_u16, end_u16) in analyze_to_tokens(registry, analyzer_name, text) {
        let Some((start_byte, end_byte)) = utf16_span_to_byte_range(text, start_u16, end_u16)
        else {
            continue;
        };
        let pos = i64::from(pos);
        out.push(Tok {
            term,
            pos: pos - 1,
            inc: pos - prev_pos,
            start_u16: start_u16 as usize,
            end_u16: end_u16 as usize,
            start_byte,
            end_byte,
        });
        prev_pos = pos;
    }
    out
}

/// Inclusive position ranges of the phrase matches, per term that only phrases match.
fn phrase_ranges(
    extracted: &ExtractedQueryTerms,
    tokens: &[Tok],
) -> HashMap<String, Vec<(i64, i64)>> {
    let mut out: HashMap<String, Vec<(i64, i64)>> = HashMap::new();
    if extracted.phrase_specs().is_empty() {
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
