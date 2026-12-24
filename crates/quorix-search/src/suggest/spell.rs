//! Term statistics of one index and the direct spell checker behind the term suggester and the
//! candidate generators of the phrase suggester.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{InternalSystemPrivilege, QuorixResult, SecurityContext};
use quorix_index::{ScopedTermDict, SegmentReader, TermMeta};
use serde::{Deserialize, Serialize};

/// Document and total term frequency of one term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TermStat {
    pub doc_freq: i64,
    pub total_term_freq: i64,
}

fn count(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The terms of one field in the segments of one index. Nothing is copied: a term is looked up
/// when somebody asks for it.
pub(crate) struct FieldTerms<'a> {
    dicts: Vec<ScopedTermDict<'a>>,
    known: RefCell<HashMap<String, Option<TermStat>>>,
    /// Number of terms, added over the segments. Only exact for an index with one segment.
    pub term_count: i64,
    /// Sum of the total term frequencies. A field without frequencies counts each document once.
    pub sum_total_term_freq: i64,
}

impl<'a> FieldTerms<'a> {
    fn new(dicts: Vec<ScopedTermDict<'a>>) -> QuorixResult<Option<Self>> {
        let (mut term_count, mut sum, mut any) = (0_i64, 0_i64, false);
        for dict in &dicts {
            let mut iter = dict.iter_all();
            let Some((_, first)) = iter.next_ref()? else {
                continue;
            };
            any = true;
            if let Some(stats) = dict.stats() {
                term_count += count(stats.term_count);
                sum += count(if first.has_freqs() {
                    stats.sum_total_term_freq
                } else {
                    stats.sum_doc_freq
                });
            } else {
                // The recorded totals would count the terms of documents the user may not see.
                let mut next = Some(first);
                while let Some(meta) = next {
                    term_count += 1;
                    sum += total_term_freq(&meta);
                    next = iter.next_ref()?.map(|(_, meta)| meta);
                }
            }
        }
        Ok(any.then(|| Self {
            dicts,
            known: RefCell::new(HashMap::new()),
            term_count,
            sum_total_term_freq: sum,
        }))
    }

    pub(crate) fn get(&self, term: &str) -> QuorixResult<Option<TermStat>> {
        if let Some(found) = self.known.borrow().get(term) {
            return Ok(*found);
        }
        let mut found: Option<TermStat> = None;
        for dict in &self.dicts {
            if let Some(meta) = dict.seek_exact(term.as_bytes())? {
                let stat = found.get_or_insert(TermStat {
                    doc_freq: 0,
                    total_term_freq: 0,
                });
                stat.doc_freq += doc_freq(dict, &meta)?;
                stat.total_term_freq += total_term_freq(&meta);
            }
        }
        self.known.borrow_mut().insert(term.to_owned(), found);
        Ok(found)
    }

    /// The terms that share the first `prefix_len` characters with `query` and are at most
    /// `max_edits` edits away, in byte order.
    fn similar(
        &self,
        query: &[char],
        prefix_len: usize,
        max_edits: usize,
    ) -> QuorixResult<Vec<Similar>> {
        let prefix_len = prefix_len.min(query.len());
        let prefix: String = query[..prefix_len].iter().collect();
        let mut found: BTreeMap<String, Similar> = BTreeMap::new();
        for dict in &self.dicts {
            let mut rows = EditRows::new(&query[prefix_len..], max_edits);
            let mut iter = dict.prefix_iter(prefix.as_bytes());
            while let Some((term, meta)) = iter.next_ref()? {
                let Some((edits, chars)) = rows.distance(&term[prefix.len()..]) else {
                    continue;
                };
                let Ok(term) = std::str::from_utf8(term) else {
                    continue;
                };
                let freq = doc_freq(dict, &meta)?;
                match found.get_mut(term) {
                    Some(known) => known.doc_freq += freq,
                    None => {
                        found.insert(
                            term.to_owned(),
                            Similar {
                                term: term.to_owned(),
                                chars: prefix_len + chars,
                                edits,
                                doc_freq: freq,
                            },
                        );
                    }
                }
            }
        }
        Ok(found.into_values().collect())
    }
}

/// Document frequency of a term; a user with document rules only learns about visible documents.
fn doc_freq(dict: &ScopedTermDict<'_>, meta: &TermMeta) -> QuorixResult<i64> {
    if dict.stats().is_some() {
        Ok(i64::from(meta.doc_freq))
    } else {
        dict.live_doc_freq(meta).map(i64::from)
    }
}

fn total_term_freq(meta: &TermMeta) -> i64 {
    if meta.has_freqs() {
        count(meta.total_term_freq)
    } else {
        i64::from(meta.doc_freq)
    }
}

struct Similar {
    term: String,
    chars: usize,
    edits: usize,
    doc_freq: i64,
}

/// Edit distances from one text to the terms of a sorted walk. Neighbours share most of their
/// characters, so the rows of the shared part are kept, and terms that begin with a part that is
/// already too far away are passed over.
struct EditRows<'q> {
    query: &'q [char],
    max_edits: usize,
    /// Term the rows belong to.
    term: Vec<u8>,
    chars: Vec<char>,
    /// Byte length of the term after each row.
    ends: Vec<usize>,
    /// One row per character of the term, after a first row for the empty term.
    rows: Vec<usize>,
    dead: bool,
}

impl<'q> EditRows<'q> {
    fn new(query: &'q [char], max_edits: usize) -> Self {
        Self {
            query,
            max_edits,
            term: Vec::new(),
            chars: Vec::new(),
            ends: vec![0],
            rows: (0..=query.len()).collect(),
            dead: false,
        }
    }

    /// Edits and number of characters of `term`, `None` when it is too far away.
    fn distance(&mut self, term: &[u8]) -> Option<(usize, usize)> {
        let shared = self
            .term
            .iter()
            .zip(term)
            .take_while(|(a, b)| a == b)
            .count();
        if self.dead && self.ends.last().is_some_and(|end| *end <= shared) {
            return None;
        }
        let text = std::str::from_utf8(term).ok()?;
        while self.ends.last().is_some_and(|end| *end > shared) {
            self.ends.pop();
        }
        let width = self.query.len() + 1;
        self.chars.truncate(self.ends.len() - 1);
        self.rows.truncate(self.ends.len() * width);
        self.term.clear();
        self.term.extend_from_slice(term);
        self.dead = false;
        let mut end = self.ends.last().copied().unwrap_or(0);
        for c in text[end..].chars() {
            end += c.len_utf8();
            if self.push(c, end) > self.max_edits {
                self.dead = true;
                return None;
            }
        }
        let edits = *self.rows.last()?;
        (edits <= self.max_edits).then_some((edits, self.chars.len()))
    }

    /// Adds the row of one more character and returns its smallest distance.
    fn push(&mut self, c: char, end: usize) -> usize {
        let width = self.query.len() + 1;
        let i = self.chars.len() + 1;
        let (last, before) = ((i - 1) * width, i.saturating_sub(2) * width);
        self.rows.push(i);
        let mut smallest = i;
        for j in 1..width {
            let cost = usize::from(self.query[j - 1] != c);
            let mut best = (self.rows[last + j] + 1)
                .min(self.rows[i * width + j - 1] + 1)
                .min(self.rows[last + j - 1] + cost);
            if i > 1 && j > 1 && self.query[j - 2] == c && self.query[j - 1] == self.chars[i - 2] {
                best = best.min(self.rows[before + j - 2] + 1);
            }
            smallest = smallest.min(best);
            self.rows.push(best);
        }
        self.chars.push(c);
        self.ends.push(end);
        smallest
    }
}

/// Segments of one index with the term statistics of their fields, built on first use.
pub(crate) struct ShardTerms<'a> {
    segments: &'a [Arc<dyn SegmentReader>],
    sec: &'a SecurityContext,
    pub max_doc: i64,
    /// The index has one segment, so Lucene reports the exact term count of a field.
    pub single_leaf: bool,
    cache: RefCell<HashMap<String, Option<Rc<FieldTerms<'a>>>>>,
}

impl<'a> ShardTerms<'a> {
    pub(crate) fn new(segments: &'a [Arc<dyn SegmentReader>], sec: &'a SecurityContext) -> Self {
        let token = InternalSystemPrivilege::acquire_audited_internal("quorix-search::suggest");
        let counts: Vec<u32> = segments
            .iter()
            .map(|s| s.doc_count_internal(&token))
            .collect();
        Self {
            segments,
            sec,
            max_doc: counts.iter().map(|c| i64::from(*c)).sum(),
            single_leaf: counts.iter().filter(|c| **c > 0).count() == 1,
            cache: RefCell::new(HashMap::new()),
        }
    }

    /// The terms of `field`, `None` when no segment has an indexed term for it.
    pub(crate) fn field(&self, field: &str) -> QuorixResult<Option<Rc<FieldTerms<'a>>>> {
        if let Some(found) = self.cache.borrow().get(field) {
            return Ok(found.clone());
        }
        let mut dicts = Vec::new();
        for seg in self.segments {
            if let Some(field_id) = seg.field_id_by_name(field, self.sec)
                && let Some(dict) = seg.term_dict(field_id, self.sec)
            {
                dicts.push(dict);
            }
        }
        let built = FieldTerms::new(dicts)?.map(Rc::new);
        self.cache
            .borrow_mut()
            .insert(field.to_owned(), built.clone());
        Ok(built)
    }
}

/// When the spell checker suggests for an input term.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpellMode {
    /// Only for terms that are not in the index.
    #[default]
    Missing,
    /// Only terms that are more frequent than the input.
    Popular,
    /// Always.
    Always,
}

/// How suggestions of the spell checker are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpellSort {
    /// By score, frequency, term.
    #[default]
    Score,
    /// By frequency, score, term.
    Frequency,
}

/// String distance measuring how close a candidate is to the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpellDistance {
    /// The similarity of the fuzzy enumeration (`1 - edits / length`).
    #[default]
    Internal,
    /// Damerau-Levenshtein over code points.
    DamerauLevenshtein,
    /// Plain Levenshtein over UTF-16 units.
    Levenshtein,
    /// Jaro-Winkler.
    JaroWinkler,
    /// Bigram distance.
    NGram,
}

/// Settings of one direct spell checker.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpellSettings {
    pub accuracy: f32,
    pub sort: SpellSort,
    pub distance: SpellDistance,
    pub max_edits: i32,
    pub max_inspections: i32,
    pub max_term_freq: f32,
    pub prefix_length: i32,
    pub min_word_length: i32,
    /// Minimum document frequency; at least `1` is an absolute count, below a fraction.
    pub threshold_frequency: f32,
}

/// One suggestion of the spell checker.
#[derive(Debug, Clone)]
pub(crate) struct SpellWord {
    pub string: String,
    pub score: f32,
    pub freq: i64,
}

struct Scored {
    term: String,
    boost: f32,
    freq: i64,
    score: f32,
}

/// Which of two queue entries is the worse one (the smaller in Lucene's queue order).
fn worse(a: &Scored, b: &Scored) -> std::cmp::Ordering {
    if a.term == b.term {
        return std::cmp::Ordering::Equal;
    }
    if a.boost == b.boost {
        return b.term.as_bytes().cmp(a.term.as_bytes());
    }
    a.boost
        .partial_cmp(&b.boost)
        .unwrap_or(std::cmp::Ordering::Equal)
}

fn java_ceil_int(x: f64) -> i64 {
    x.ceil() as i64
}

/// Suggestions for `query` out of `terms`, the port of Lucene's `DirectSpellChecker`.
pub(crate) fn suggest_similar(
    terms: &FieldTerms<'_>,
    max_doc: i64,
    query: &str,
    num_sug: usize,
    mode: SpellMode,
    settings: &SpellSettings,
) -> QuorixResult<Vec<SpellWord>> {
    let chars: Vec<char> = query.chars().collect();
    if (chars.len() as i64) < i64::from(settings.min_word_length) {
        return Ok(Vec::new());
    }
    let mut doc_freq = terms.get(query)?.map_or(0, |s| s.doc_freq);
    if mode == SpellMode::Missing && doc_freq > 0 {
        return Ok(Vec::new());
    }
    let mqf = settings.max_term_freq;
    if (mqf >= 1.0 && (doc_freq as f32) > mqf)
        || doc_freq > java_ceil_int(f64::from(mqf * (max_doc as f32)))
    {
        return Ok(Vec::new());
    }
    if mode != SpellMode::Popular {
        doc_freq = 0;
    }
    let thr = settings.threshold_frequency;
    if thr >= 1.0 {
        doc_freq = doc_freq.max(thr as i64);
    } else if thr > 0.0 {
        doc_freq = doc_freq.max(((thr * max_doc as f32) as i64) - 1);
    }
    let inspections = num_sug * usize::try_from(settings.max_inspections).unwrap_or(0);
    let near_prefix = settings.prefix_length.max(0) as usize;
    let far_prefix = settings.prefix_length.max(settings.max_edits - 1).max(0) as usize;
    let max_edits = settings.max_edits.max(1) as usize;
    // Both passes read the same terms when they share the prefix.
    let one_walk = near_prefix == far_prefix;
    let mut near = terms.similar(&chars, near_prefix, if one_walk { max_edits } else { 1 })?;
    let mut found = similar_pass(
        near.iter().filter(|t| t.edits <= 1),
        query,
        chars.len(),
        inspections,
        doc_freq,
        settings,
    );
    if max_edits > 1 && found.len() < inspections {
        if !one_walk {
            near = terms.similar(&chars, far_prefix, max_edits)?;
        }
        let more = similar_pass(
            near.iter(),
            query,
            chars.len(),
            inspections,
            doc_freq,
            settings,
        );
        for extra in more {
            if !found.iter().any(|f| f.term == extra.term) {
                found.push(extra);
            }
        }
    }
    let mut words: Vec<SpellWord> = found
        .into_iter()
        .map(|s| SpellWord {
            string: s.term,
            score: s.score,
            freq: s.freq,
        })
        .collect();
    words.sort_by(|a, b| {
        let by_score = b
            .score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal);
        let by_freq = b.freq.cmp(&a.freq);
        let by_term = a.string.as_bytes().cmp(b.string.as_bytes());
        match settings.sort {
            SpellSort::Score => by_score.then(by_freq).then(by_term),
            SpellSort::Frequency => by_freq.then(by_score).then(by_term),
        }
    });
    words.truncate(num_sug);
    Ok(words)
}

fn similar_pass<'t>(
    terms: impl Iterator<Item = &'t Similar>,
    query: &str,
    query_chars: usize,
    num_sug: usize,
    doc_freq: i64,
    settings: &SpellSettings,
) -> Vec<Scored> {
    let mut queue: Vec<Scored> = Vec::new();
    let worst = |queue: &[Scored]| -> usize {
        let mut at = 0;
        for i in 1..queue.len() {
            if worse(&queue[i], &queue[at]) == std::cmp::Ordering::Less {
                at = i;
            }
        }
        at
    };
    for cand in terms {
        if cand.term == query {
            continue;
        }
        let mut score = if cand.edits == 0 {
            1.0_f32
        } else {
            1.0_f32 - (cand.edits as f32) / (cand.chars.min(query_chars) as f32)
        };
        if num_sug > 0 && queue.len() >= num_sug && score <= queue[worst(&queue)].boost {
            continue;
        }
        if cand.doc_freq <= doc_freq {
            continue;
        }
        if settings.distance != SpellDistance::Internal {
            score = string_distance(settings.distance, query, &cand.term);
        }
        if score < settings.accuracy {
            continue;
        }
        queue.push(Scored {
            term: cand.term.clone(),
            boost: score,
            freq: cand.doc_freq,
            score,
        });
        if queue.len() > num_sug {
            let at = worst(&queue);
            queue.swap_remove(at);
        }
    }
    queue
}

/// The distance function behind `string_distance`.
pub(crate) fn string_distance(kind: SpellDistance, a: &str, b: &str) -> f32 {
    match kind {
        SpellDistance::Internal | SpellDistance::DamerauLevenshtein => damerau(a, b),
        SpellDistance::Levenshtein => levenshtein(a, b),
        SpellDistance::JaroWinkler => jaro_winkler(a, b),
        SpellDistance::NGram => ngram(a, b),
    }
}

fn damerau(target: &str, other: &str) -> f32 {
    let t: Vec<char> = target.chars().collect();
    let o: Vec<char> = other.chars().collect();
    let (n, m) = (t.len(), o.len());
    if n == 0 || m == 0 {
        return if n == m { 0.0 } else { n.max(m) as f32 };
    }
    let mut d = vec![vec![0_usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, slot) in d[0].iter_mut().enumerate() {
        *slot = j;
    }
    for j in 1..=m {
        for i in 1..=n {
            let cost = usize::from(t[i - 1] != o[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && t[i - 1] == o[j - 2] && t[i - 2] == o[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + cost);
            }
        }
    }
    1.0 - (d[n][m] as f32) / (m.min(n) as f32)
}

fn levenshtein(target: &str, other: &str) -> f32 {
    let s: Vec<u16> = target.encode_utf16().collect();
    let t: Vec<u16> = other.encode_utf16().collect();
    let (n, m) = (s.len(), t.len());
    if n == 0 || m == 0 {
        return if n == m { 1.0 } else { 0.0 };
    }
    let mut p: Vec<usize> = (0..=n).collect();
    let mut d = vec![0_usize; n + 1];
    for j in 1..=m {
        d[0] = j;
        for i in 1..=n {
            let cost = usize::from(s[i - 1] != t[j - 1]);
            d[i] = (d[i - 1] + 1).min(p[i] + 1).min(p[i - 1] + cost);
        }
        std::mem::swap(&mut p, &mut d);
    }
    1.0 - (p[n] as f32) / (m.max(n) as f32)
}

fn jaro_winkler(s1: &str, s2: &str) -> f32 {
    let a: Vec<u16> = s1.encode_utf16().collect();
    let b: Vec<u16> = s2.encode_utf16().collect();
    let (max, min) = if a.len() > b.len() {
        (&a, &b)
    } else {
        (&b, &a)
    };
    let range = (max.len() / 2).saturating_sub(1);
    let mut match_index = vec![-1_i64; min.len()];
    let mut flags = vec![false; max.len()];
    let mut matches = 0_usize;
    for mi in 0..min.len() {
        let lo = mi.saturating_sub(range);
        let hi = (mi + range + 1).min(max.len());
        for xi in lo..hi {
            if !flags[xi] && min[mi] == max[xi] {
                match_index[mi] = xi as i64;
                flags[xi] = true;
                matches += 1;
                break;
            }
        }
    }
    let ms1: Vec<u16> = (0..min.len())
        .filter(|i| match_index[*i] != -1)
        .map(|i| min[i])
        .collect();
    let ms2: Vec<u16> = (0..max.len())
        .filter(|i| flags[*i])
        .map(|i| max[i])
        .collect();
    let transpositions = ms1.iter().zip(&ms2).filter(|(x, y)| x != y).count() / 2;
    let prefix = (0..min.len()).take_while(|i| a[*i] == b[*i]).count();
    let m = matches as f32;
    if m == 0.0 {
        return 0.0;
    }
    let j = (m / a.len() as f32 + m / b.len() as f32 + (m - transpositions as f32) / m) / 3.0;
    if j < 0.7 {
        j
    } else {
        j + (0.1_f32).min(1.0 / max.len() as f32) * prefix as f32 * (1.0 - j)
    }
}

fn ngram(source: &str, target: &str) -> f32 {
    const N: usize = 2;
    let s: Vec<u16> = source.encode_utf16().collect();
    let t: Vec<u16> = target.encode_utf16().collect();
    let (sl, tl) = (s.len(), t.len());
    if sl == 0 || tl == 0 {
        return if sl == tl { 1.0 } else { 0.0 };
    }
    if sl < N || tl < N {
        let cost = (0..sl.min(tl)).filter(|i| s[*i] == t[*i]).count();
        return cost as f32 / sl.max(tl) as f32;
    }
    let mut sa = vec![0_u16; sl + N - 1];
    sa[N - 1..].copy_from_slice(&s);
    let mut p: Vec<f32> = (0..=sl).map(|i| i as f32).collect();
    let mut d = vec![0_f32; sl + 1];
    for j in 1..=tl {
        let mut tj = [0_u16; N];
        if j < N {
            for (ti, slot) in tj.iter_mut().enumerate().skip(N - j) {
                *slot = t[ti - (N - j)];
            }
        } else {
            tj.copy_from_slice(&t[j - N..j]);
        }
        d[0] = j as f32;
        for i in 1..=sl {
            let mut cost = 0_usize;
            let mut tn = N;
            for ni in 0..N {
                if sa[i - 1 + ni] != tj[ni] {
                    cost += 1;
                } else if sa[i - 1 + ni] == 0 {
                    tn -= 1;
                }
            }
            let ec = cost as f32 / tn as f32;
            d[i] = (d[i - 1] + 1.0).min(p[i] + 1.0).min(p[i - 1] + ec);
        }
        std::mem::swap(&mut p, &mut d);
    }
    1.0 - p[sl] / tl.max(sl) as f32
}

#[cfg(test)]
mod tests {
    use super::EditRows;
    use quorix_query::bounded_edit_distance;

    #[test]
    fn kept_rows_give_the_distance_of_each_term_alone() {
        let mut terms: Vec<String> = Vec::new();
        for a in ["", "a", "ab", "ba", "é", "𝒳a", "abc"] {
            for b in ["", "b", "ca", "éa", "abab", "c"] {
                terms.push(format!("{a}{b}"));
            }
        }
        terms.sort();
        for query in ["", "a", "abca", "ab𝒳", "éab", "baab"] {
            let query: Vec<char> = query.chars().collect();
            for max_edits in [1, 2] {
                let mut rows = EditRows::new(&query, max_edits);
                for term in &terms {
                    let chars: Vec<char> = term.chars().collect();
                    let alone = bounded_edit_distance(&query, &chars, max_edits, true);
                    assert_eq!(
                        rows.distance(term.as_bytes()),
                        alone.map(|edits| (edits, chars.len())),
                        "{query:?} {term} {max_edits}"
                    );
                }
            }
        }
    }
}
