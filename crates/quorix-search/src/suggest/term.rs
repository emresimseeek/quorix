//! The `term` suggester: corrections for each token of a text, out of the terms of one field.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{AnalyzerRegistry, analyze_suggest_tokens};
use serde::{Deserialize, Serialize};

use crate::suggest::spell::{
    ShardTerms, SpellDistance, SpellMode, SpellSettings, SpellSort, suggest_similar,
};
use crate::suggest::{SuggestOption, SuggestResultEntry};

/// Default maximum suggestions per token.
pub const DEFAULT_TERM_SIZE: usize = 5;

/// Controls when suggestions are emitted for an input term.
pub type SuggestMode = SpellMode;

/// Ranking order for `term` suggester options.
pub type SuggestSort = SpellSort;

/// Request specification for an OpenSearch `term` suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TermSuggestSpec {
    /// Target indexed field.
    pub field: String,
    /// Analyzer of the text; the search analyzer of the field when absent.
    pub analyzer: Option<String>,
    /// Maximum suggestions returned per token (default `5`).
    pub size: usize,
    /// Suggestions each index hands in (default: `size`, at least `5`).
    pub shard_size: Option<usize>,
    /// Controls when suggestions are generated (`missing`, `popular`, `always`).
    pub suggest_mode: SuggestMode,
    /// Ranking order (`score` or `frequency`).
    pub sort: SuggestSort,
    /// How the score of a suggestion is measured.
    pub string_distance: SpellDistance,
    /// Lowest score of a suggestion (default `0.5`).
    pub accuracy: f32,
    /// Maximum edit distance, `1` or `2` (default `2`).
    pub max_edits: i32,
    /// How many candidates are looked at for each suggestion (default `5`).
    pub max_inspections: i32,
    /// Leading characters that have to be equal (default `1`).
    pub prefix_length: i32,
    /// Shortest token that gets suggestions (default `4`).
    pub min_word_length: i32,
    /// Lowest document frequency of a suggestion, absolute or a fraction of the documents.
    pub min_doc_freq: f32,
    /// Tokens more frequent than this get no suggestions, absolute or a fraction.
    pub max_term_freq: f32,
}

impl Default for TermSuggestSpec {
    fn default() -> Self {
        Self {
            field: String::new(),
            analyzer: None,
            size: DEFAULT_TERM_SIZE,
            shard_size: None,
            suggest_mode: SuggestMode::Missing,
            sort: SuggestSort::Score,
            string_distance: SpellDistance::Internal,
            accuracy: 0.5,
            max_edits: 2,
            max_inspections: 5,
            prefix_length: 1,
            min_word_length: 4,
            min_doc_freq: 0.0,
            max_term_freq: 0.01,
        }
    }
}

impl TermSuggestSpec {
    /// Creates a [`TermSuggestSpec`] with OpenSearch-compatible defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            ..Self::default()
        }
    }

    /// Sets `suggest_mode`.
    #[must_use]
    pub const fn with_suggest_mode(mut self, mode: SuggestMode) -> Self {
        self.suggest_mode = mode;
        self
    }

    /// Sets `sort`.
    #[must_use]
    pub const fn with_sort(mut self, sort: SuggestSort) -> Self {
        self.sort = sort;
        self
    }

    /// Sets `size`.
    #[must_use]
    pub const fn with_size(mut self, size: usize) -> Self {
        self.size = size;
        self
    }

    /// Sets `max_edits`.
    #[must_use]
    pub const fn with_max_edits(mut self, max_edits: i32) -> Self {
        self.max_edits = max_edits;
        self
    }

    /// Sets `prefix_length`.
    #[must_use]
    pub const fn with_prefix_length(mut self, prefix_length: i32) -> Self {
        self.prefix_length = prefix_length;
        self
    }

    /// Sets `min_word_length`.
    #[must_use]
    pub const fn with_min_word_length(mut self, min_word_length: i32) -> Self {
        self.min_word_length = min_word_length;
        self
    }

    /// Sets `min_doc_freq`.
    #[must_use]
    pub const fn with_min_doc_freq(mut self, min_doc_freq: f32) -> Self {
        self.min_doc_freq = min_doc_freq;
        self
    }

    /// Sets `max_term_freq`.
    #[must_use]
    pub const fn with_max_term_freq(mut self, max_term_freq: f32) -> Self {
        self.max_term_freq = max_term_freq;
        self
    }
}

/// Runs the term suggester over the segments of one index. `default_analyzer` names the search
/// analyzer of a field.
pub(crate) fn run_term_index(
    text: &str,
    spec: &TermSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    default_analyzer: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<Vec<SuggestResultEntry>> {
    if !sec.can_access_field_unmasked(&spec.field) {
        return Err(QuorixError::Forbidden {
            reason: format!("FLS denied access to suggest field [{}]", spec.field),
        });
    }
    let analyzer = spec
        .analyzer
        .clone()
        .or_else(|| default_analyzer(&spec.field))
        .unwrap_or_else(|| "standard".to_owned());
    let settings = SpellSettings {
        accuracy: spec.accuracy,
        sort: spec.sort,
        distance: spec.string_distance,
        max_edits: spec.max_edits.clamp(1, 2),
        max_inspections: spec.max_inspections,
        max_term_freq: spec.max_term_freq,
        prefix_length: spec.prefix_length,
        min_word_length: spec.min_word_length,
        threshold_frequency: spec.min_doc_freq,
    };
    let shard_size = spec.shard_size.unwrap_or_else(|| spec.size.max(5));
    let shard = ShardTerms::new(segments, sec);
    let terms = shard.field(&spec.field)?;
    let mut entries = Vec::new();
    for token in analyze_suggest_tokens(analyzers, &analyzer, text)? {
        let words = match &terms {
            Some(terms) => suggest_similar(
                terms,
                shard.max_doc,
                &token.term,
                shard_size,
                spec.suggest_mode,
                &settings,
            )?,
            None => Vec::new(),
        };
        entries.push(SuggestResultEntry {
            text: token.term,
            offset: token.start_offset,
            length: token.end_offset.saturating_sub(token.start_offset),
            options: words
                .into_iter()
                .map(|word| SuggestOption {
                    text: word.string,
                    score: word.score,
                    freq: Some(u64::try_from(word.freq).unwrap_or(0)),
                    collate_match: None,
                    highlighted: None,
                    id: None,
                    index: None,
                    payload: None,
                    contexts: None,
                })
                .collect(),
        });
    }
    Ok(entries)
}

/// Merges the answers of several indexes: the same suggestion adds its frequencies.
pub(crate) fn reduce_term(
    outcomes: Vec<Vec<SuggestResultEntry>>,
    spec: &TermSuggestSpec,
) -> Vec<SuggestResultEntry> {
    let several = outcomes.len() > 1;
    let mut outcomes = outcomes.into_iter();
    let mut merged = outcomes.next().unwrap_or_default();
    for outcome in outcomes {
        for (entry, other) in merged.iter_mut().zip(outcome) {
            for option in other.options {
                match entry.options.iter_mut().find(|o| o.text == option.text) {
                    Some(known) => {
                        known.score = known.score.max(option.score);
                        known.freq = Some(known.freq.unwrap_or(0) + option.freq.unwrap_or(0));
                    }
                    None => entry.options.push(option),
                }
            }
        }
    }
    for entry in &mut merged {
        if several {
            entry.options.sort_by(|a, b| {
                let by_score = b.score.total_cmp(&a.score);
                let by_freq = b.freq.cmp(&a.freq);
                let by_text = a.text.as_bytes().cmp(b.text.as_bytes());
                match spec.sort {
                    SuggestSort::Score => by_score.then(by_freq).then(by_text),
                    SuggestSort::Frequency => by_freq.then(by_score).then(by_text),
                }
            });
        }
        entry.options.truncate(spec.size);
    }
    merged
}

/// Executes a `term` suggester across `segments` of one index for `text`.
pub fn execute_term_suggest(
    text: &str,
    spec: &TermSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SuggestResultEntry>> {
    let outcome = run_term_index(text, spec, segments, analyzers, sec, &|_| None)?;
    Ok(reduce_term(vec![outcome], spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(options: &[(&str, f32, u64)]) -> Vec<SuggestResultEntry> {
        let options = options
            .iter()
            .map(|&(text, score, freq)| SuggestOption {
                text: text.to_owned(),
                score,
                freq: Some(freq),
                collate_match: None,
                highlighted: None,
                id: None,
                index: None,
                payload: None,
                contexts: None,
            })
            .collect();
        vec![SuggestResultEntry {
            text: "serach".to_owned(),
            offset: 0,
            length: 6,
            options,
        }]
    }

    #[test]
    fn indexes_add_the_frequencies_of_a_suggestion() {
        let outcomes = || {
            vec![
                entry(&[("search", 0.75, 2), ("sera", 0.5, 4)]),
                entry(&[("search", 0.75, 3), ("seraph", 0.75, 1)]),
            ]
        };
        let texts = |spec: &TermSuggestSpec| -> Vec<(String, Option<u64>)> {
            let merged = reduce_term(outcomes(), spec);
            let options = merged[0].options.iter();
            options.map(|o| (o.text.clone(), o.freq)).collect()
        };
        let spec = TermSuggestSpec::new("body").with_size(2);
        assert_eq!(
            texts(&spec),
            [
                ("search".to_owned(), Some(5)),
                ("seraph".to_owned(), Some(1))
            ]
        );
        assert_eq!(
            texts(&spec.with_sort(SuggestSort::Frequency)),
            [("search".to_owned(), Some(5)), ("sera".to_owned(), Some(4))]
        );
    }
}
