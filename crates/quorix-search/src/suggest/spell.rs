//! Term statistics of one index and the direct spell checker behind the phrase suggester's
//! candidate generators.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{InternalSystemPrivilege, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::bounded_edit_distance;
use serde::{Deserialize, Serialize};

/// Document and total term frequency of one term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TermStat {
    pub doc_freq: i64,
    pub total_term_freq: i64,
}

/// All terms of one field in one index, ordered by their UTF-8 bytes.
#[derive(Debug)]
pub(crate) struct FieldTerms {
    terms: Vec<(String, TermStat)>,
    /// Sum of the total term frequencies, `None` when the field records no frequencies.
    pub sum_total_term_freq: Option<i64>,
}

impl FieldTerms {
    pub(crate) fn get(&self, term: &str) -> Option<TermStat> {
        self.terms
            .binary_search_by(|(t, _)| t.as_str().cmp(term))
            .ok()
            .map(|i| self.terms[i].1)
    }

    pub(crate) fn len(&self) -> usize {
        self.terms.len()
    }

    /// The terms that start with `prefix`, in order.
    pub(crate) fn with_prefix(&self, prefix: &str) -> &[(String, TermStat)] {
        let lo = self.terms.partition_point(|(t, _)| t.as_str() < prefix);
        let hi = lo
            + self.terms[lo..]
                .iter()
                .take_while(|(t, _)| t.starts_with(prefix))
                .count();
        &self.terms[lo..hi]
    }
}

/// Segments of one index with the term statistics of their fields, built on first use.
pub(crate) struct ShardTerms<'a> {
    segments: &'a [Arc<dyn SegmentReader>],
    sec: &'a SecurityContext,
    pub max_doc: i64,
    /// The index has one segment, so Lucene reports the exact term count of a field.
    pub single_leaf: bool,
    cache: RefCell<HashMap<String, Option<Rc<FieldTerms>>>>,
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
    pub(crate) fn field(&self, field: &str) -> QuorixResult<Option<Rc<FieldTerms>>> {
        if let Some(found) = self.cache.borrow().get(field) {
            return Ok(found.clone());
        }
        let mut merged: BTreeMap<String, (i64, i64)> = BTreeMap::new();
        let mut frequencies = true;
        for seg in self.segments {
            let Some(field_id) = seg.field_id_by_name(field, self.sec) else {
                continue;
            };
            let Some(dict) = seg.term_dict(field_id, self.sec) else {
                continue;
            };
            let mut iter = dict.iter_all();
            while let Some((bytes, meta)) = iter.next_ref()? {
                let Ok(term) = std::str::from_utf8(bytes) else {
                    continue;
                };
                frequencies &= meta.has_freqs();
                let entry = merged.entry(term.to_owned()).or_insert((0, 0));
                entry.0 += i64::from(meta.doc_freq);
                entry.1 += i64::try_from(meta.total_term_freq).unwrap_or(i64::MAX);
            }
        }
        let built = if merged.is_empty() {
            None
        } else {
            let sum = merged.values().map(|(_, ttf)| *ttf).sum::<i64>();
            Some(Rc::new(FieldTerms {
                terms: merged
                    .into_iter()
                    .map(|(t, (df, ttf))| {
                        (
                            t,
                            TermStat {
                                doc_freq: df,
                                total_term_freq: ttf,
                            },
                        )
                    })
                    .collect(),
                sum_total_term_freq: frequencies.then_some(sum),
            }))
        };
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
    terms: &FieldTerms,
    max_doc: i64,
    query: &str,
    num_sug: usize,
    mode: SpellMode,
    settings: &SpellSettings,
) -> Vec<SpellWord> {
    let text_len = query.chars().count() as i64;
    if text_len < i64::from(settings.min_word_length) {
        return Vec::new();
    }
    let mut doc_freq = terms.get(query).map_or(0, |s| s.doc_freq);
    if mode == SpellMode::Missing && doc_freq > 0 {
        return Vec::new();
    }
    let mqf = settings.max_term_freq;
    if (mqf >= 1.0 && (doc_freq as f32) > mqf)
        || doc_freq > java_ceil_int(f64::from(mqf * (max_doc as f32)))
    {
        return Vec::new();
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
    let mut found = similar_pass(
        terms,
        query,
        inspections,
        doc_freq,
        1,
        i64::from(settings.prefix_length).max(0) as usize,
        settings,
    );
    if settings.max_edits > 1 && found.len() < inspections {
        let more = similar_pass(
            terms,
            query,
            inspections,
            doc_freq,
            settings.max_edits as usize,
            i64::from(settings.prefix_length)
                .max(i64::from(settings.max_edits) - 1)
                .max(0) as usize,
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
    words
}

fn similar_pass(
    terms: &FieldTerms,
    query: &str,
    num_sug: usize,
    doc_freq: i64,
    edit_distance: usize,
    prefix_length: usize,
    settings: &SpellSettings,
) -> Vec<Scored> {
    let q: Vec<char> = query.chars().collect();
    let term_length = q.len();
    let prefix_len = prefix_length.min(q.len());
    let prefix: String = q[..prefix_len].iter().collect();
    let suffix = &q[prefix_len..];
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
    for (cand, stat) in terms.with_prefix(&prefix) {
        let cand_chars: Vec<char> = cand.chars().collect();
        let Some(edits) = bounded_edit_distance(
            suffix,
            &cand_chars[prefix_len.min(cand_chars.len())..],
            edit_distance,
            true,
        ) else {
            continue;
        };
        if cand == query {
            continue;
        }
        let mut score = if edits == 0 {
            1.0_f32
        } else {
            let min_len = cand_chars.len().min(term_length);
            1.0_f32 - (edits as f32) / (min_len as f32)
        };
        if num_sug > 0 && queue.len() >= num_sug && score <= queue[worst(&queue)].boost {
            continue;
        }
        if stat.doc_freq <= doc_freq {
            continue;
        }
        if settings.distance != SpellDistance::Internal {
            score = string_distance(settings.distance, query, cand);
        }
        if score < settings.accuracy {
            continue;
        }
        queue.push(Scored {
            term: cand.clone(),
            boost: score,
            freq: stat.doc_freq,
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
