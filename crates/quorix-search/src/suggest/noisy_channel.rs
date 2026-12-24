//! Noisy channel model of the phrase suggester: candidate generators, word scorers and the search
//! for the best corrections.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{AnalyzerRegistry, analyze_suggest_tokens};
use serde::{Deserialize, Serialize};

use crate::suggest::phrase::DirectGeneratorSpec;
use crate::suggest::spell::{
    FieldTerms, ShardTerms, SpellMode, SpellSettings, TermStat, suggest_similar,
};

/// Smoothing model of the word scorer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmoothingModel {
    /// Stupid backoff with the discount of lower order grams.
    StupidBackoff {
        /// Discount applied when a gram is missing.
        discount: f64,
    },
    /// Laplace smoothing.
    Laplace {
        /// Additive constant.
        alpha: f64,
    },
    /// Linear interpolation of the uni-, bi- and trigram probabilities.
    LinearInterpolation {
        /// Weight of trigrams.
        trigram_lambda: f64,
        /// Weight of bigrams.
        bigram_lambda: f64,
        /// Weight of unigrams.
        unigram_lambda: f64,
    },
}

impl Default for SmoothingModel {
    fn default() -> Self {
        // The default scorer takes a float constant.
        Self::StupidBackoff {
            discount: f64::from(0.4_f32),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub term: String,
    pub stat: TermStat,
    pub string_distance: f64,
    pub score: f64,
    pub user_input: bool,
}

pub(crate) struct CandidateSet {
    pub candidates: Vec<Candidate>,
    pub original: Candidate,
}

impl CandidateSet {
    fn add_candidates(&mut self, added: Vec<Candidate>) {
        let mut merged: Vec<Candidate> = Vec::new();
        for c in added {
            if !merged.iter().any(|m| m.term == c.term) {
                merged.push(c);
            }
        }
        for c in std::mem::take(&mut self.candidates) {
            if !merged.iter().any(|m| m.term == c.term) {
                merged.push(c);
            }
        }
        merged.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.term.as_bytes().cmp(b.term.as_bytes()))
        });
        self.candidates = merged;
    }
}

/// One direct candidate generator.
pub(crate) struct DirectGenerator<'a> {
    pub terms: Rc<FieldTerms<'a>>,
    pub mode: SpellMode,
    pub settings: SpellSettings,
    pub size: usize,
    pub pre_filter: Option<String>,
    pub post_filter: Option<String>,
    sum_total_term_freq: i64,
    frequency_plateau: i64,
    non_error_likelihood: f64,
}

impl<'a> DirectGenerator<'a> {
    pub(crate) fn new(
        terms: Rc<FieldTerms<'a>>,
        spec: &DirectGeneratorSpec,
        max_doc: i64,
        non_error_likelihood: f64,
    ) -> Self {
        let thr = spec.min_doc_freq;
        let plateau = if thr >= 1.0 {
            thr as i64
        } else {
            (max_doc as f32 * thr) as i64
        };
        Self {
            sum_total_term_freq: terms.sum_total_term_freq,
            terms,
            mode: spec.suggest_mode,
            settings: SpellSettings {
                accuracy: spec.accuracy,
                sort: spec.sort,
                distance: spec.string_distance,
                max_edits: spec.max_edits,
                max_inspections: spec.max_inspections,
                max_term_freq: spec.max_term_freq,
                prefix_length: spec.prefix_length,
                min_word_length: spec.min_word_length,
                threshold_frequency: spec.min_doc_freq,
            },
            size: spec.size,
            pre_filter: spec.pre_filter.clone(),
            post_filter: spec.post_filter.clone(),
            frequency_plateau: plateau,
            non_error_likelihood,
        }
    }

    fn score(&self, stat: TermStat, error_score: f64) -> f64 {
        error_score
            * ((stat.total_term_freq as f64 + 1.0) / (self.sum_total_term_freq as f64 + 1.0))
    }

    fn stat_of(&self, term: &str) -> QuorixResult<TermStat> {
        Ok(self.terms.get(term)?.unwrap_or(TermStat {
            doc_freq: 0,
            total_term_freq: 0,
        }))
    }

    fn term_stats(&self, term: &str, analyzers: &AnalyzerRegistry) -> QuorixResult<TermStat> {
        let filtered = self.pre_filtered(term, analyzers)?;
        self.stat_of(&filtered)
    }

    fn pre_filtered(&self, term: &str, analyzers: &AnalyzerRegistry) -> QuorixResult<String> {
        let Some(name) = &self.pre_filter else {
            return Ok(term.to_owned());
        };
        let tokens = analyze_suggest_tokens(analyzers, name, term)?;
        Ok(tokens.last().map(|t| t.term.clone()).unwrap_or_default())
    }

    fn create_candidate(
        &self,
        term: String,
        stat: TermStat,
        channel_score: f64,
        user_input: bool,
    ) -> Candidate {
        Candidate {
            score: self.score(stat, channel_score),
            term,
            stat,
            string_distance: channel_score,
            user_input,
        }
    }

    fn threshold_term_frequency(&self, doc_freq: i64) -> i64 {
        if doc_freq > 0 {
            let log_base = 5.0_f64.log10();
            let x = doc_freq as f64
                * (((doc_freq - self.frequency_plateau) as f64).log10() * (1.0 / log_base))
                + 1.0;
            java_round(x).clamp(0, i64::from(i32::MAX))
        } else {
            0
        }
    }

    fn draw_candidates(
        &self,
        set: &mut CandidateSet,
        max_doc: i64,
        analyzers: &AnalyzerRegistry,
    ) -> QuorixResult<()> {
        let term = self.pre_filtered(&set.original.term, analyzers)?;
        let mut settings = self.settings;
        if self.mode != SpellMode::Always {
            let threshold = self.threshold_term_frequency(set.original.stat.doc_freq);
            if threshold == i64::from(i32::MAX) {
                return Ok(());
            }
            if (settings.threshold_frequency as f64) < threshold as f64 {
                settings.threshold_frequency = threshold as f32;
            }
        }
        let words = suggest_similar(&self.terms, max_doc, &term, self.size, self.mode, &settings)?;
        let mut out = Vec::with_capacity(words.len());
        for word in words {
            let stat = self.stat_of(&word.string)?;
            let distance = f64::from(word.score);
            let candidate = Candidate {
                score: self.score(stat, distance),
                term: word.string,
                stat,
                string_distance: distance,
                user_input: false,
            };
            self.post_filter(candidate, analyzers, &mut out)?;
        }
        set.add_candidates(out);
        Ok(())
    }

    fn post_filter(
        &self,
        candidate: Candidate,
        analyzers: &AnalyzerRegistry,
        out: &mut Vec<Candidate>,
    ) -> QuorixResult<()> {
        let Some(name) = &self.post_filter else {
            out.push(candidate);
            return Ok(());
        };
        for token in analyze_suggest_tokens(analyzers, name, &candidate.term)? {
            if token.pos_inc > 0 && token.term == candidate.term {
                let stat = self.stat_of(&token.term)?;
                out.push(Candidate {
                    score: self.score(candidate.stat, candidate.string_distance),
                    term: token.term,
                    stat,
                    string_distance: candidate.string_distance,
                    user_input: false,
                });
            } else {
                out.push(Candidate {
                    score: self.score(candidate.stat, candidate.string_distance),
                    term: token.term,
                    stat: candidate.stat,
                    string_distance: self.non_error_likelihood,
                    user_input: false,
                });
            }
        }
        Ok(())
    }
}

fn java_round(x: f64) -> i64 {
    if x.is_nan() {
        0
    } else {
        (x + 0.5).floor().clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }
}

/// Scores one word of a path given the words before it.
pub(crate) struct WordScorer<'a> {
    terms: &'a FieldTerms<'a>,
    /// First term that could not be read. The search for corrections goes on and its caller
    /// asks for it at the end.
    failed: RefCell<Option<QuorixError>>,
    vocabulary: i64,
    num_terms: i64,
    real_word_likelihood: f64,
    separator: &'a str,
    model: SmoothingModel,
}

impl<'a> WordScorer<'a> {
    pub(crate) fn new(
        terms: &'a FieldTerms<'a>,
        shard: &ShardTerms<'_>,
        real_word_likelihood: f64,
        separator: &'a str,
        model: SmoothingModel,
    ) -> Self {
        let model = match model {
            SmoothingModel::LinearInterpolation {
                trigram_lambda,
                bigram_lambda,
                unigram_lambda,
            } => {
                let sum = unigram_lambda + bigram_lambda + trigram_lambda;
                SmoothingModel::LinearInterpolation {
                    trigram_lambda: trigram_lambda / sum,
                    bigram_lambda: bigram_lambda / sum,
                    unigram_lambda: unigram_lambda / sum,
                }
            }
            other => other,
        };
        Self {
            vocabulary: terms.sum_total_term_freq,
            // Lucene reports the term count of a field only when the index has one segment.
            num_terms: if shard.single_leaf {
                terms.term_count
            } else {
                shard.max_doc
            },
            terms,
            failed: RefCell::new(None),
            real_word_likelihood,
            separator,
            model,
        }
    }

    fn frequency(&self, term: &str) -> i64 {
        match self.terms.get(term) {
            Ok(stat) => stat.map_or(0, |s| s.total_term_freq),
            Err(error) => {
                self.failed.borrow_mut().get_or_insert(error);
                0
            }
        }
    }

    fn join(&self, parts: &[&str]) -> String {
        parts.join(self.separator)
    }

    fn channel_score(&self, c: &Candidate) -> f64 {
        if c.string_distance == 1.0 {
            self.real_word_likelihood
        } else {
            c.string_distance
        }
    }

    fn unigram(&self, word: &Candidate) -> f64 {
        let freq = self.frequency(&word.term) as f64;
        match self.model {
            SmoothingModel::Laplace { alpha } => {
                (alpha + freq) / (self.vocabulary as f64 + alpha * self.num_terms as f64)
            }
            _ => (1.0 + freq) / ((self.vocabulary + self.num_terms) as f64),
        }
    }

    fn bigram(&self, word: &Candidate, w1: &Candidate) -> f64 {
        match self.model {
            SmoothingModel::StupidBackoff { discount } => {
                let count = self.frequency(&self.join(&[&w1.term, &word.term]));
                if count < 1 {
                    return discount * self.unigram(word);
                }
                count as f64 / (w1.stat.total_term_freq as f64 + 0.000_000_000_01)
            }
            SmoothingModel::Laplace { alpha } => {
                let count = self.frequency(&self.join(&[&w1.term, &word.term]));
                (alpha + count as f64)
                    / (w1.stat.total_term_freq as f64 + alpha * self.num_terms as f64)
            }
            SmoothingModel::LinearInterpolation {
                bigram_lambda,
                unigram_lambda,
                ..
            } => {
                let count = self.frequency(&self.join(&[&w1.term, &word.term]));
                if count < 1 {
                    return unigram_lambda * self.unigram(word);
                }
                bigram_lambda * (count as f64 / (0.5 + w1.stat.total_term_freq as f64))
                    + unigram_lambda * self.unigram(word)
            }
        }
    }

    fn trigram(&self, w: &Candidate, w1: &Candidate, w2: &Candidate) -> f64 {
        match self.model {
            SmoothingModel::StupidBackoff { discount } => {
                let bigram = self.frequency(&self.join(&[&w1.term, &w.term]));
                if bigram < 1 {
                    return discount * self.unigram(w);
                }
                let trigram = self.frequency(&self.join(&[&w2.term, &w1.term, &w.term]));
                if trigram < 1 {
                    return discount
                        * (bigram as f64 / (w1.stat.total_term_freq as f64 + 0.000_000_000_01));
                }
                trigram as f64 / (bigram as f64 + 0.000_000_000_01)
            }
            SmoothingModel::Laplace { alpha } => {
                let trigram = self.frequency(&self.join(&[&w2.term, &w1.term, &w.term]));
                let bigram = self.frequency(&self.join(&[&w1.term, &w.term]));
                (alpha + trigram as f64) / (bigram as f64 + alpha * self.num_terms as f64)
            }
            SmoothingModel::LinearInterpolation { trigram_lambda, .. } => {
                // The words are looked up in reverse order, like OpenSearch does.
                let count = self.frequency(&self.join(&[&w.term, &w1.term, &w2.term]));
                if count < 1 {
                    return self.bigram(w, w1);
                }
                let bigram = self.frequency(&self.join(&[&w.term, &w1.term]));
                trigram_lambda * (count as f64 / (1.0 + bigram as f64)) + self.bigram(w, w1)
            }
        }
    }

    fn score(&self, path: &[&Candidate], at: usize, gram_size: usize) -> f64 {
        let channel = self.channel_score(path[at]);
        if at == 0 || gram_size == 1 {
            (channel * self.unigram(path[at])).log10()
        } else if at == 1 || gram_size == 2 {
            (channel * self.bigram(path[at], path[at - 1])).log10()
        } else {
            (channel * self.trigram(path[at], path[at - 1], path[at - 2])).log10()
        }
    }
}

/// A corrected phrase with its score.
#[derive(Debug, Clone)]
pub(crate) struct Correction {
    pub score: f64,
    /// Each term with the flag that it is the user's own term.
    pub terms: Vec<(String, bool)>,
}

impl Correction {
    /// Joins the terms with a single space; with tags the corrected runs are wrapped.
    pub(crate) fn join(&self, tags: Option<(&str, &str)>) -> String {
        let mut out = String::new();
        for (i, (term, user)) in self.terms.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            match tags {
                Some((pre, post)) if !user => {
                    if i == 0 || self.terms[i - 1].1 {
                        out.push_str(pre);
                    }
                    out.push_str(term);
                    if i + 1 == self.terms.len() || self.terms[i + 1].1 {
                        out.push_str(post);
                    }
                }
                _ => out.push_str(term),
            }
        }
        out
    }
}

fn compare_scored(a_score: f64, a: &[&str], b_score: f64, b: &[&str]) -> Ordering {
    if a_score == b_score {
        for (x, y) in a.iter().zip(b) {
            let cmp = x.as_bytes().cmp(y.as_bytes());
            if cmp != Ordering::Equal {
                return cmp.reverse();
            }
        }
        a.len().cmp(&b.len())
    } else {
        a_score.partial_cmp(&b_score).unwrap_or(Ordering::Equal)
    }
}

fn cmp_corrections(a: &Correction, b: &Correction) -> Ordering {
    let at: Vec<&str> = a.terms.iter().map(|(t, _)| t.as_str()).collect();
    let bt: Vec<&str> = b.terms.iter().map(|(t, _)| t.as_str()).collect();
    compare_scored(a.score, &at, b.score, &bt)
}

/// Outcome of the noisy channel search.
pub(crate) struct CheckResult {
    pub corrections: Vec<Correction>,
    pub cutoff_score: f64,
}

impl CheckResult {
    fn empty() -> Self {
        Self {
            corrections: Vec::new(),
            cutoff_score: f64::from_bits(1),
        }
    }
}

struct Search<'a> {
    scorer: &'a WordScorer<'a>,
    gram_size: usize,
    max_corrections: usize,
    cutoff: f64,
    top: Vec<Correction>,
}

impl Search<'_> {
    fn update_top(&mut self, path: &[&Candidate], path_score: f64) {
        let score = path_score.exp();
        if score <= self.cutoff {
            return;
        }
        let terms: Vec<&str> = path.iter().map(|c| c.term.as_str()).collect();
        if self.top.len() < self.max_corrections {
            self.push(score, path);
            return;
        }
        let mut at = 0;
        for i in 1..self.top.len() {
            if cmp_corrections(&self.top[i], &self.top[at]) == Ordering::Less {
                at = i;
            }
        }
        let worst = &self.top[at];
        let worst_terms: Vec<&str> = worst.terms.iter().map(|(t, _)| t.as_str()).collect();
        if compare_scored(worst.score, &worst_terms, score, &terms) == Ordering::Less {
            self.top.swap_remove(at);
            self.push(score, path);
        }
    }

    fn push(&mut self, score: f64, path: &[&Candidate]) {
        self.top.push(Correction {
            score,
            terms: path
                .iter()
                .map(|c| (c.term.clone(), c.user_input))
                .collect(),
        });
    }

    fn find<'s>(
        &mut self,
        sets: &'s [CandidateSet],
        path: &mut Vec<&'s Candidate>,
        ord: usize,
        misspellings_left: i64,
        path_score: f64,
    ) {
        let current = &sets[ord];
        if ord == sets.len() - 1 {
            path[ord] = &current.original;
            let s = path_score + self.scorer.score(path, ord, self.gram_size);
            self.update_top(path, s);
            if misspellings_left > 0 {
                for c in &current.candidates {
                    path[ord] = c;
                    let s = path_score + self.scorer.score(path, ord, self.gram_size);
                    self.update_top(path, s);
                }
            }
        } else if misspellings_left > 0 {
            path[ord] = &current.original;
            let s = path_score + self.scorer.score(path, ord, self.gram_size);
            self.find(sets, path, ord + 1, misspellings_left, s);
            for c in &current.candidates {
                path[ord] = c;
                let s = path_score + self.scorer.score(path, ord, self.gram_size);
                self.find(sets, path, ord + 1, misspellings_left - 1, s);
            }
        } else {
            path[ord] = &current.original;
            let s = path_score + self.scorer.score(path, ord, self.gram_size);
            self.find(sets, path, ord + 1, 0, s);
        }
    }
}

/// Inputs of [`get_corrections`] that do not change between tokens.
pub(crate) struct CheckerParams {
    pub real_word_likelihood: f64,
    pub require_unigram: bool,
    pub token_limit: usize,
    pub max_errors: f32,
    pub num_corrections: usize,
    pub confidence: f32,
    pub gram_size: usize,
}

/// Finds the best corrections of `tokens`.
pub(crate) fn get_corrections(
    tokens: &[quorix_query::SuggestToken],
    gens: &[DirectGenerator<'_>],
    analyzers: &AnalyzerRegistry,
    shard: &ShardTerms<'_>,
    scorer: &WordScorer<'_>,
    params: &CheckerParams,
) -> QuorixResult<CheckResult> {
    let first = &gens[0];
    let mut sets: Vec<CandidateSet> = Vec::new();
    let mut current: Option<CandidateSet> = None;
    let mut any_tokens = false;
    let mut any_unigram = false;
    for token in tokens {
        any_tokens = true;
        if params.require_unigram && token.shingle {
            continue;
        }
        any_unigram = true;
        let stat = first.term_stats(&token.term, analyzers)?;
        if token.pos_inc == 0 && token.synonym {
            if stat.doc_freq > 0
                && let Some(set) = current.as_mut()
            {
                set.candidates.push(first.create_candidate(
                    token.term.clone(),
                    stat,
                    params.real_word_likelihood,
                    false,
                ));
            }
        } else {
            if let Some(set) = current.take() {
                sets.push(set);
            }
            current = Some(CandidateSet {
                candidates: Vec::new(),
                original: first.create_candidate(token.term.clone(), stat, 1.0, true),
            });
        }
    }
    if let Some(set) = current.take() {
        sets.push(set);
    }
    if params.require_unigram && !any_unigram && any_tokens {
        return Err(QuorixError::IllegalState {
            reason: "At least one unigram is required but all tokens were ngrams".to_owned(),
        });
    }
    if sets.is_empty() || sets.len() >= params.token_limit {
        return Ok(CheckResult::empty());
    }
    for set in &mut sets {
        for gen_ in gens {
            gen_.draw_candidates(set, shard.max_doc, analyzers)?;
        }
        if set.candidates.len() > params.num_corrections {
            set.candidates
                .sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            set.candidates.truncate(params.num_corrections);
        }
    }
    let originals: Vec<&Candidate> = sets.iter().map(|s| &s.original).collect();
    let mut cutoff = f64::from_bits(1);
    if params.confidence > 0.0 {
        let mut input = 0.0_f64;
        for i in 0..sets.len() {
            input += scorer.score(&originals, i, params.gram_size);
        }
        cutoff = input.exp() * f64::from(params.confidence);
    }
    let mut search = Search {
        scorer,
        gram_size: params.gram_size,
        max_corrections: params.num_corrections,
        cutoff,
        top: Vec::new(),
    };
    let num_misspellings = if params.max_errors >= 1.0 {
        i64::from(params.max_errors as i32)
    } else {
        ((f64::from(params.max_errors * sets.len() as f32)) + 0.5).floor() as i64
    };
    let mut path: Vec<&Candidate> = sets.iter().map(|s| &s.original).collect();
    search.find(&sets, &mut path, 0, num_misspellings.max(1), 0.0);
    if let Some(error) = scorer.failed.take() {
        return Err(error);
    }
    let mut corrections = search.top;
    corrections.sort_by(|a, b| cmp_corrections(b, a));
    Ok(CheckResult {
        corrections,
        cutoff_score: cutoff,
    })
}
