//! The `fvh` highlighter: Lucene's fast vector highlighter over the tokens of a field that is
//! mapped with offsets in its term vectors.
//!
//! The query is flattened to terms and phrases and kept as a tree of terms. The matching tokens
//! of the document are read in position order and the longest phrase of the tree is taken at each
//! place. Matches are packed into fragments of `fragment_size` UTF-16 units, whose ends a boundary
//! scanner then moves. The steps and their order follow `FieldPhraseList`, `BaseFragListBuilder`
//! and `BaseFragmentsBuilder` of Lucene 10.6.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixError, QuorixResult};

use super::break_rules::sentence_preceding_u16;
use super::config::{BoundaryScanner, HighlightOrder, ResolvedHighlightConfig};
use super::extract::{ExtractedQueryTerms, FlatQuery, analyze_to_tokens};
use super::render::encode_text;
use super::unified::boundaries_u16;
use super::utf16::utf16_len;

const DEFAULT_MARGIN: i64 = 6;
const DEFAULT_PHRASE_LIMIT: usize = 256;
const DEFAULT_MAX_SCAN: usize = 20;
const DEFAULT_BOUNDARY_CHARS: &str = ".,!? \t\n";
/// Positions between two values of a field.
const POSITION_GAP: i64 = 100;
/// A phrase with alternatives at its positions and more words than this is read as single words.
const MAX_ALTERNATIVES: usize = 16;
/// End of the only fragment when `number_of_fragments` is `0`.
const WHOLE_TEXT: i64 = i32::MAX as i64;

/// A token of the document that some clause names.
#[derive(Debug, Clone)]
struct Token {
    text: String,
    start: i64,
    end: i64,
    pos: i64,
}

/// Tokens at one position; reading starts at `first` and goes round.
#[derive(Debug, Clone, Copy)]
struct Place {
    group: usize,
    first: usize,
}

/// Node of the tree of query terms.
#[derive(Debug, Default)]
struct Node {
    children: BTreeMap<String, usize>,
    /// Slop, boost and tag number of the term or phrase that ends here.
    ends: Option<(u32, f32, usize)>,
}

/// The flattened query as a tree of terms; node 0 is the root.
struct Tree {
    nodes: Vec<Node>,
    numbers: usize,
}

type Flat = (Vec<String>, u32, f32);

impl Tree {
    fn new(flat: &[Flat]) -> Self {
        let mut tree = Self {
            nodes: vec![Node::default()],
            numbers: 0,
        };
        for (terms, slop, boost) in flat {
            let mut at = 0;
            for term in terms {
                at = match tree.nodes[at].children.get(term) {
                    Some(&next) => next,
                    None => {
                        tree.nodes.push(Node::default());
                        let next = tree.nodes.len() - 1;
                        tree.nodes[at].children.insert(term.clone(), next);
                        next
                    }
                };
            }
            tree.nodes[at].ends = Some((*slop, *boost, tree.numbers));
            tree.numbers += 1;
        }
        tree
    }

    fn child(&self, node: usize, term: &str) -> Option<usize> {
        self.nodes[node].children.get(term).copied()
    }

    /// Boost and tag number when `tokens` are a complete term or phrase ending at `node`.
    fn matched(&self, node: usize, tokens: &[(Place, &Token)]) -> Option<(f32, usize)> {
        let (slop, boost, number) = self.nodes[node].ends?;
        tokens
            .windows(2)
            .all(|w| (w[1].1.pos - w[0].1.pos - 1).abs() <= i64::from(slop))
            .then_some((boost, number))
    }
}

/// A matched term or phrase: its marked ranges, boost and tag number.
#[derive(Debug, Clone, PartialEq)]
struct Match {
    ranges: Vec<(i64, i64)>,
    boost: f32,
    number: usize,
}

impl Match {
    fn new(tokens: &[(Place, &Token)], boost: f32, number: usize) -> Self {
        let mut ranges: Vec<(i64, i64)> = Vec::with_capacity(tokens.len());
        let mut last = None;
        for (_, token) in tokens {
            // Neighbours are marked together, a gap starts a new mark.
            match ranges.last_mut() {
                Some(range) if last == Some(token.pos - 1) => range.1 = token.end,
                _ => ranges.push((token.start, token.end)),
            }
            last = Some(token.pos);
        }
        Self {
            ranges,
            boost,
            number,
        }
    }

    fn start(&self) -> i64 {
        self.ranges.first().map_or(0, |r| r.0)
    }

    fn end(&self) -> i64 {
        self.ranges.last().map_or(0, |r| r.1)
    }

    fn overlaps(&self, other: &Self) -> bool {
        let ((s, e), (os, oe)) = ((self.start(), self.end()), (other.start(), other.end()));
        (s <= os && os < e) || (s < oe && oe <= e) || (os <= s && s < oe) || (os < e && e <= oe)
    }
}

/// A fragment before its ends are moved to a boundary.
#[derive(Debug, Clone)]
struct Fragment {
    start: i64,
    end: i64,
    matches: Vec<Match>,
    boost: f32,
}

/// Terms of one field and the analyzer its text is read with.
pub(super) struct FieldTerms {
    pub(super) analyzer: String,
    pub(super) terms: ExtractedQueryTerms,
}

/// The fragments of `values`, marked with what the clauses in `fields` match.
pub(super) fn fvh_fragments(
    values: &[&str],
    fields: &[FieldTerms],
    registry: &AnalyzerRegistry,
    cfg: &ResolvedHighlightConfig<'_>,
) -> QuorixResult<Vec<String>> {
    let limit = cfg
        .fvh
        .phrase_limit
        .and_then(|limit| usize::try_from(limit).ok())
        .unwrap_or(DEFAULT_PHRASE_LIMIT);
    let mut token_cache: Vec<(&str, Vec<Token>)> = Vec::new();
    let mut lists: Vec<Vec<Match>> = Vec::with_capacity(fields.len());
    for (idx, field) in fields.iter().enumerate() {
        let reused_later = fields[idx + 1..]
            .iter()
            .any(|later| later.analyzer == field.analyzer);
        let tokens = if let Some(pos) = token_cache.iter().position(|(a, _)| *a == field.analyzer) {
            if reused_later {
                token_cache[pos].1.clone()
            } else {
                token_cache.swap_remove(pos).1
            }
        } else {
            let analyzed = tokens_of(values, registry, &field.analyzer);
            if reused_later {
                token_cache.push((field.analyzer.as_str(), analyzed.clone()));
            }
            analyzed
        };
        let words: BTreeSet<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        let tree = Tree::new(&expand(flatten(&field.terms, &words)));
        lists.push(read_matches(tokens, &tree, limit));
    }
    let matches = if lists.len() == 1 {
        lists.pop().unwrap_or_default()
    } else {
        merge(lists)
    };

    let mut fragments = if cfg.number_of_fragments == 0 {
        whole(matches)
    } else {
        cut(matches, cfg)?
    };
    if fragments.is_empty() && cfg.no_match_size > 0 {
        fragments.push(Fragment {
            start: 0,
            end: i64::try_from(cfg.no_match_size).unwrap_or(WHOLE_TEXT),
            matches: Vec::new(),
            boost: 0.0,
        });
    }
    if values.len() > 1 {
        fragments = split_at_values(fragments, values);
    }
    if cfg.number_of_fragments > 0 && cfg.order == HighlightOrder::Score {
        fragments.sort_by(|a, b| {
            b.boost
                .total_cmp(&a.boost)
                .then_with(|| a.start.cmp(&b.start))
        });
    }
    if cfg.number_of_fragments > 0 {
        fragments.truncate(cfg.number_of_fragments);
    }
    let mut text = Text::new(values, cfg);
    Ok(fragments.into_iter().map(|f| text.render(f)).collect())
}

/// Tokens of all values with the positions and offsets the index gives them.
fn tokens_of(values: &[&str], registry: &AnalyzerRegistry, analyzer: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let (mut base_pos, mut base_offset) = (0_i64, 0_i64);
    for value in values {
        let mut last = base_pos;
        for (text, pos, start, end) in analyze_to_tokens(registry, analyzer, value) {
            last = base_pos + i64::from(pos);
            out.push(Token {
                text,
                start: base_offset + i64::from(start),
                end: base_offset + i64::from(end),
                pos: last,
            });
        }
        base_pos = last + POSITION_GAP;
        base_offset += i64::from(utf16_len(value)) + 1;
    }
    out
}

/// Terms and phrases of the query; patterns become the words of the document they match.
fn flatten(terms: &ExtractedQueryTerms, words: &BTreeSet<&str>) -> Vec<Flat> {
    let mut out: Vec<Flat> = Vec::new();
    let mut add = |flat: Flat| {
        if !out.contains(&flat) {
            out.push(flat);
        }
    };
    for (query, boost) in terms.flat_queries() {
        match query {
            FlatQuery::Term(term) => add((vec![term.clone()], 0, *boost)),
            FlatQuery::Pattern(index) => {
                for word in words {
                    if let Some(similarity) = terms.pattern_similarity(*index, word) {
                        add((vec![(*word).to_owned()], 0, *boost * similarity));
                    }
                }
            }
            FlatQuery::Phrase {
                places,
                slop,
                prefix,
            } => {
                let mut places = places.clone();
                if let Some(prefix) = prefix {
                    places.push(
                        words
                            .iter()
                            .filter(|w| w.starts_with(prefix.as_str()))
                            .map(|w| (*w).to_owned())
                            .collect(),
                    );
                }
                let plain = prefix.is_none() && places.iter().all(|p| p.len() == 1);
                if !plain && places.iter().map(Vec::len).sum::<usize>() > MAX_ALTERNATIVES {
                    for term in places.into_iter().flatten() {
                        add((vec![term], 0, 1.0));
                    }
                    continue;
                }
                let mut phrases: Vec<Vec<String>> = vec![Vec::new()];
                for place in &places {
                    phrases = phrases
                        .iter()
                        .flat_map(|head| {
                            place.iter().map(move |term| {
                                let mut phrase = head.clone();
                                phrase.push(term.clone());
                                phrase
                            })
                        })
                        .collect();
                }
                for phrase in phrases {
                    let slop = if phrase.len() == 1 { 0 } else { *slop };
                    add((phrase, slop, if plain { *boost } else { 1.0 }));
                }
            }
        }
    }
    out
}

/// Adds the phrases two overlapping phrases make together: `a b` and `b c` also give `a b c`.
fn expand(flat: Vec<Flat>) -> Vec<Flat> {
    let mut out: Vec<Flat> = Vec::with_capacity(flat.len());
    for (i, query) in flat.iter().enumerate() {
        if !out.contains(query) {
            out.push(query.clone());
        }
        if query.0.len() < 2 {
            continue;
        }
        for other in &flat[i + 1..] {
            if other.0.len() < 2 || other.1 != query.1 {
                continue;
            }
            for (src, dest) in [(&query.0, &other.0), (&other.0, &query.0)] {
                for from in 1..src.len() {
                    let shared = src.len() - from;
                    if shared < dest.len() && src[from..] == dest[..shared] {
                        let mut phrase = src.clone();
                        phrase.extend_from_slice(&dest[shared..]);
                        let joined = (phrase, query.1, 1.0);
                        if !out.contains(&joined) {
                            out.push(joined);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Reads the tokens in position order and takes the longest phrase of `tree` at each place.
fn read_matches(mut tokens: Vec<Token>, tree: &Tree, limit: usize) -> Vec<Match> {
    let known: BTreeSet<&str> = tree
        .nodes
        .iter()
        .flat_map(|n| n.children.keys().map(String::as_str))
        .collect();
    tokens.retain(|t| known.contains(t.text.as_str()));
    tokens.sort_by(|a, b| a.pos.cmp(&b.pos).then_with(|| a.text.cmp(&b.text)));
    let groups: Vec<&[Token]> = tokens.chunk_by(|a, b| a.pos == b.pos).collect();
    let mut stack: VecDeque<Place> = (0..groups.len())
        .map(|group| Place { group, first: 0 })
        .collect();
    // The first token of a place, in reading order, that continues at `node`.
    let step = |place: Place, node: usize| {
        let group = groups[place.group];
        (0..group.len()).find_map(|k| {
            let first = (place.first + k) % group.len();
            let next = tree.child(node, &group[first].text)?;
            let place = Place { first, ..place };
            Some(((place, &group[first]), next))
        })
    };

    let mut out: Vec<Match> = Vec::new();
    while out.len() < limit
        && let Some(place) = stack.pop_front()
    {
        let Some((token, mut node)) = step(place, 0) else {
            continue;
        };
        let mut phrase = vec![token];
        while let Some(place) = stack.pop_front() {
            if let Some((token, next)) = step(place, node) {
                phrase.push(token);
                node = next;
            } else {
                // Lucene goes on with the token it looked at last.
                let count = groups[place.group].len();
                stack.push_front(Place {
                    first: (place.first + count - 1) % count,
                    ..place
                });
                break;
            }
        }
        // The longest beginning that is a whole term or phrase; the rest is read again.
        while !phrase.is_empty() {
            let end = phrase
                .iter()
                .try_fold(0, |at, (_, token)| tree.child(at, &token.text));
            if let Some((boost, number)) = end.and_then(|at| tree.matched(at, &phrase)) {
                add_match(&mut out, Match::new(&phrase, boost, number));
                break;
            }
            if phrase.len() == 1 {
                break;
            }
            if let Some((place, _)) = phrase.pop() {
                stack.push_front(place);
            }
        }
    }
    out
}

/// A match on a marked place adds its boost to that mark.
fn add_match(list: &mut Vec<Match>, found: Match) {
    match list.iter_mut().find(|m| m.overlaps(&found)) {
        Some(earlier) => earlier.boost += found.boost,
        None => list.push(found),
    }
}

/// Joins the matches of several fields; what touches becomes one match.
fn merge(lists: Vec<Vec<Match>>) -> Vec<Match> {
    let mut all: Vec<Match> = lists.into_iter().flatten().collect();
    all.sort_by(|a, b| {
        (a.start(), a.end())
            .cmp(&(b.start(), b.end()))
            .then_with(|| a.boost.total_cmp(&b.boost))
    });
    let mut out: Vec<Match> = Vec::new();
    let mut end = i64::MIN;
    for found in all {
        match out.last_mut() {
            Some(last) if found.start() <= end => {
                end = end.max(found.end());
                last.boost += found.boost;
                last.ranges.extend(found.ranges);
                last.ranges.sort_unstable();
                let mut joined: Vec<(i64, i64)> = Vec::with_capacity(last.ranges.len());
                for range in last.ranges.drain(..) {
                    match joined.last_mut() {
                        Some(work) if range.0 <= work.1 => work.1 = work.1.max(range.1),
                        _ => joined.push(range),
                    }
                }
                last.ranges = joined;
            }
            _ => {
                end = found.end();
                out.push(found);
            }
        }
    }
    out
}

fn whole(matches: Vec<Match>) -> Vec<Fragment> {
    if matches.is_empty() {
        return Vec::new();
    }
    let boost = matches.iter().map(|m| m.boost).sum();
    vec![Fragment {
        start: 0,
        end: WHOLE_TEXT,
        matches,
        boost,
    }]
}

/// Packs the matches into fragments of `fragment_size`, each with its matches in the middle.
fn cut(matches: Vec<Match>, cfg: &ResolvedHighlightConfig<'_>) -> QuorixResult<Vec<Fragment>> {
    let margin = match cfg.fvh.fragment_offset {
        None | Some(-1) => DEFAULT_MARGIN,
        Some(margin) if margin < 0 => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("margin({margin}) is too small. It must be 0 or higher."),
            });
        }
        Some(margin) => margin,
    };
    let size = i64::try_from(cfg.fragment_size).unwrap_or(WHOLE_TEXT);
    let least = margin.saturating_mul(3).max(1);
    if size < least {
        return Err(QuorixError::IllegalArgument {
            reason: format!("fragCharSize({size}) is too small. It must be {least} or higher."),
        });
    }

    let accepts = |m: &Match, length: i64| m.ranges.len() <= 1 || length <= size;
    let mut out: Vec<Fragment> = Vec::new();
    let mut free_from = 0_i64;
    let mut queue = matches.into_iter().peekable();
    while let Some(first) = queue.next() {
        let from = first.start();
        if from < free_from {
            continue;
        }
        let mut to = first.end();
        let span_end = to.max((from - margin).max(free_from) + size);
        let mut inside = Vec::new();
        if accepts(&first, to - from) {
            inside.push(first);
        }
        while let Some(next) = queue.next_if(|m| m.end() <= span_end) {
            to = next.end();
            if accepts(&next, to - from) {
                inside.push(next);
            }
        }
        if inside.is_empty() {
            continue;
        }
        let length = to - from;
        let start = (from - ((size - length) / 2).max(0)).max(free_from);
        let end = start + length.max(size);
        free_from = end;
        out.push(Fragment {
            start,
            end,
            boost: inside.iter().map(|m| m.boost).sum(),
            matches: inside,
        });
    }
    Ok(out)
}

/// Cuts fragments that reach over several values, so that each belongs to one value.
fn split_at_values(fragments: Vec<Fragment>, values: &[&str]) -> Vec<Fragment> {
    let mut out = Vec::new();
    'fragments: for mut fragment in fragments {
        let mut value_end = 0_i64;
        for value in values {
            if value.is_empty() {
                value_end += 1;
                continue;
            }
            let value_start = value_end;
            value_end += i64::from(utf16_len(value)) + 1;
            if fragment.start >= value_start && fragment.end <= value_end {
                out.push(fragment);
                continue 'fragments;
            }
            let Some(first) = fragment.matches.first() else {
                continue 'fragments;
            };
            if fragment.start >= value_end || first.start() >= value_end {
                continue;
            }
            let start = if fragment.start > value_start {
                fragment.start
            } else {
                value_start
            };
            let end = if fragment.end > value_start && fragment.end < value_end {
                fragment.end
            } else {
                value_end
            };
            let mut inside = Vec::new();
            for found in &mut fragment.matches {
                let ranges: Vec<(i64, i64)> = found
                    .ranges
                    .iter()
                    .filter(|r| r.0 < value_end)
                    .map(|r| (r.0.max(value_start), r.1.min(value_end - 1)))
                    .collect();
                found.ranges.retain(|r| r.1 >= value_end);
                if !ranges.is_empty() {
                    inside.push(Match {
                        ranges,
                        ..found.clone()
                    });
                }
            }
            fragment.matches.retain(|m| !m.ranges.is_empty());
            out.push(Fragment {
                start,
                end,
                boost: inside.iter().map(|m| m.boost).sum(),
                matches: inside,
            });
        }
    }
    out.sort_by_key(|f| f.start);
    out
}

/// The values joined by blanks, read as far as the fragments so far needed them.
struct Text<'a> {
    values: std::slice::Iter<'a, &'a str>,
    units: Vec<u16>,
    cfg: &'a ResolvedHighlightConfig<'a>,
}

impl<'a> Text<'a> {
    fn new(values: &'a [&'a str], cfg: &'a ResolvedHighlightConfig<'a>) -> Self {
        Self {
            values: values.iter(),
            units: Vec::new(),
            cfg,
        }
    }

    fn render(&mut self, mut fragment: Fragment) -> String {
        while (self.units.len() as i64) < fragment.end
            && let Some(value) = self.values.next()
        {
            self.units.extend(value.encode_utf16());
            self.units.push(u16::from(b' '));
        }
        // Analyzers that cut words (n-grams) can give matches out of order.
        fragment.matches.sort_by_key(Match::start);
        if let Some(first) = fragment.matches.first() {
            fragment.start = fragment.start.min(first.start());
        }
        let length = self.units.len().saturating_sub(1);
        let wanted = usize::try_from(fragment.end).unwrap_or(0);
        let end = if length < wanted {
            length
        } else {
            self.end_boundary(wanted)
        };
        let start = self.start_boundary(usize::try_from(fragment.start).unwrap_or(0));

        let mut out = String::new();
        let mut at = start.min(end);
        for found in &fragment.matches {
            for &(from, to) in &found.ranges {
                let from = usize::try_from(from).unwrap_or(0).clamp(at, end);
                let to = usize::try_from(to).unwrap_or(0).clamp(from, end);
                if from == to {
                    continue;
                }
                self.push_text(&mut out, at, from);
                out.push_str(tag(self.cfg.pre_tags, found.number));
                self.push_text(&mut out, from, to);
                out.push_str(tag(self.cfg.post_tags, found.number));
                at = to;
            }
        }
        self.push_text(&mut out, at, end);
        out
    }

    fn push_text(&self, out: &mut String, from: usize, to: usize) {
        let text = String::from_utf16_lossy(&self.units[from..to]);
        out.push_str(&encode_text(&text, self.cfg.html));
    }

    fn is_boundary(&self, unit: u16) -> bool {
        self.cfg
            .fvh
            .boundary_chars
            .as_deref()
            .unwrap_or(DEFAULT_BOUNDARY_CHARS)
            .encode_utf16()
            .any(|c| c == unit)
    }

    fn max_scan(&self) -> usize {
        self.cfg
            .fvh
            .boundary_max_scan
            .and_then(|scan| usize::try_from(scan).ok())
            .unwrap_or(DEFAULT_MAX_SCAN)
    }

    fn start_boundary(&self, start: usize) -> usize {
        if start == 0 || start > self.units.len() {
            return start.min(self.units.len());
        }
        match self.cfg.fvh.boundary_scanner {
            None | Some(BoundaryScanner::Chars) => {
                let scan = self.max_scan();
                let found = (0..scan.min(start))
                    .map(|back| start - back)
                    .find(|&at| self.is_boundary(self.units[at - 1]));
                found.unwrap_or(if scan >= start { 0 } else { start })
            }
            Some(BoundaryScanner::Sentence) => {
                let text = String::from_utf16_lossy(&self.units);
                sentence_preceding_u16(&text, start)
            }
            Some(scanner) => {
                let text = String::from_utf16_lossy(&self.units[..start]);
                boundaries_u16(&text, scanner)
                    .into_iter()
                    .filter_map(|b| usize::try_from(b).ok())
                    .rfind(|&b| b < start)
                    .unwrap_or(0)
            }
        }
    }

    fn end_boundary(&self, end: usize) -> usize {
        if end >= self.units.len() {
            return self.units.len();
        }
        match self.cfg.fvh.boundary_scanner {
            None | Some(BoundaryScanner::Chars) => self.units[end..]
                .iter()
                .take(self.max_scan())
                .position(|&unit| self.is_boundary(unit))
                .map_or(end, |ahead| end + ahead),
            Some(scanner) => {
                let text = String::from_utf16_lossy(&self.units[end..]);
                boundaries_u16(&text, scanner)
                    .into_iter()
                    .filter_map(|b| usize::try_from(b).ok())
                    .find(|&b| b > 0)
                    .map_or(self.units.len(), |b| end + b)
            }
        }
    }
}

fn tag(tags: &[String], number: usize) -> &str {
    if tags.is_empty() {
        ""
    } else {
        &tags[number % tags.len()]
    }
}

#[cfg(test)]
mod tests {
    use quorix_analysis::AnalyzerRegistry;
    use quorix_common::{QuorixResult, SecurityContext};

    use crate::dsl::parse_query_dsl;
    use crate::highlight::{HighlightContext, highlight_document_values, parse_highlight_request};

    const TEXT: &str = "red fire water stone. Blue fires red water";

    fn run(values: &[&str], query: &str, options: &str) -> QuorixResult<Vec<String>> {
        let registry = AnalyzerRegistry::default();
        let sec = SecurityContext::unrestricted();
        let mut ctx = HighlightContext::without_segment(&registry, &sec);
        ctx.offset_term_vectors = Some(&|_| true);
        let request = parse_highlight_request(&format!(
            r#"{{"pre_tags":["<1>","<2>","<3>","<4>"],"post_tags":["</>"],{options}"type":"fvh","fields":{{"t":{{}}}}}}"#
        ))?;
        let query = parse_query_dsl(query)?;
        let result = highlight_document_values(|_| Some(values.to_vec()), &query, &request, &ctx)?;
        Ok(result.get("t").map(<[String]>::to_vec).unwrap_or_default())
    }

    fn marked(query: &str) -> String {
        run(&[TEXT], query, "").expect("highlight").join("|")
    }

    /// The expected texts are the answers of OpenSearch 3.10.1.
    #[test]
    fn terms_and_phrases_are_marked_and_numbered_as_in_opensearch() {
        for (query, expected) in [
            (
                r#"{"match_bool_prefix":{"t":"red fi"}}"#,
                "<1>red</> <2>fire</> water stone. Blue <3>fires</> <1>red</> water",
            ),
            (
                r#"{"fuzzy":{"t":"firs"}}"#,
                "red <1>fire</> water stone. Blue <2>fires</> red water",
            ),
            (
                r#"{"query_string":{"query":"t:fir* AND \"water stone\""}}"#,
                "red <1>fire</> <3>water stone</>. Blue <2>fires</> red water",
            ),
            (
                r#"{"bool":{"should":[{"term":{"t":"fire"}}],"filter":[{"term":{"t":"red"}}],"must":[{"term":{"t":"water"}}]}}"#,
                "<3>red</> <2>fire</> <1>water</> stone. Blue fires <3>red</> <1>water</>",
            ),
            (
                r#"{"bool":{"should":[{"term":{"t":"fire"}},{"term":{"t":"red"}},{"term":{"t":{"value":"fire","boost":2}}}]}}"#,
                "<2>red</> <3>fire</> water stone. Blue fires <2>red</> water",
            ),
            (
                r#"{"span_near":{"clauses":[{"span_term":{"t":"red"}}],"slop":0}}"#,
                "<1>red</> fire water stone. Blue fires <1>red</> water",
            ),
            (
                r#"{"span_near":{"clauses":[{"span_term":{"t":"red"}},{"span_term":{"t":"fire"}}],"slop":2}}"#,
                "",
            ),
            (r#"{"intervals":{"t":{"match":{"query":"red fire"}}}}"#, ""),
            (r#"{"combined_fields":{"query":"red","fields":["t"]}}"#, ""),
        ] {
            assert_eq!(marked(query), expected, "{query}");
        }
    }

    #[test]
    fn fragments_have_the_size_and_the_margin_of_the_request() {
        let red = r#"{"term":{"t":"red"}}"#;
        assert_eq!(
            run(&[TEXT], red, r#""fragment_size":20,"#).expect("highlight"),
            ["<1>red</> fire water stone", "Blue fires <1>red</> water"]
        );
        let error = run(&[TEXT], red, r#""fragment_size":10,"#).expect_err("too small");
        assert!(
            error
                .to_string()
                .contains("fragCharSize(10) is too small. It must be 18 or higher."),
            "{error}"
        );
        assert_eq!(
            run(&[TEXT], r#"{"term":{"t":"zz"}}"#, r#""no_match_size":12,"#).expect("highlight"),
            ["red fire water"]
        );
        assert_eq!(
            run(&[TEXT], red, r#""phrase_limit":0,"#).expect("highlight"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_phrase_prefix_is_marked_as_one_phrase() {
        assert_eq!(
            marked(r#"{"match_phrase_prefix":{"t":"red fi"}}"#),
            "<1>red fire</> water stone. Blue fires red water"
        );
    }

    #[test]
    fn overlapping_phrases_make_one_phrase() {
        let query = r#"{"bool":{"should":[{"match_phrase":{"t":"red fire"}},{"match_phrase":{"t":"fire water"}}]}}"#;
        assert!(marked(query).starts_with("<2>red fire water</> stone"));
    }

    #[test]
    fn every_value_gets_its_own_fragments_and_html_is_escaped() {
        let values = ["<b>red</b> & 'fire' a/b", "", "second red <i>value</i>"];
        assert_eq!(
            run(&values, r#"{"term":{"t":"red"}}"#, r#""encoder":"html","#).expect("highlight"),
            [
                "&lt;b&gt;<1>red</>&lt;&#x2F;b&gt; &amp; &#x27;fire&#x27; a&#x2F;b",
                "second <1>red</> &lt;i&gt;value&lt;&#x2F;i&gt;"
            ]
        );
    }

    #[test]
    fn fvh_table_phrase_offset_and_matched_fields() {
        let registry = AnalyzerRegistry::default();
        let sec = SecurityContext::unrestricted();
        let mut ctx = HighlightContext::without_segment(&registry, &sec);
        ctx.offset_term_vectors = Some(&|_| true);

        let cases = [
            (
                "phrase as one mark",
                r#"{"match_phrase":{"t":"fire water"}}"#,
                r#""fields":{"t":{}}"#,
                "t",
                vec!["red <1>fire water</> stone. Blue fires red water"],
            ),
            (
                "fragment_offset",
                r#"{"term":{"t":"water"}}"#,
                r#""fields":{"t":{"fragment_size":20,"fragment_offset":4}}"#,
                "t",
                vec!["red fire <1>water</> stone. Blue", "fires red <1>water</>"],
            ),
            (
                "matched_fields",
                r#"{"term":{"t.sub":"fire"}}"#,
                r#""fields":{"t":{"matched_fields":["t","t.sub"]}}"#,
                "t",
                vec!["red <1>fire</> water stone. Blue fires red water"],
            ),
        ];

        for (name, query_json, opts, field, expected) in cases {
            let req = parse_highlight_request(&format!(
                r#"{{"pre_tags":["<1>"],"post_tags":["</>"],"type":"fvh",{opts}}}"#
            ))
            .expect(name);
            let query = parse_query_dsl(query_json).expect(name);
            let result =
                highlight_document_values(|_| Some(vec![TEXT]), &query, &req, &ctx).expect(name);
            assert_eq!(
                result
                    .get(field)
                    .map(<[String]>::to_vec)
                    .unwrap_or_default(),
                expected,
                "{name}"
            );
        }
    }
}
