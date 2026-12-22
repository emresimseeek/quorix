//! Direct `term` suggester over segment `TERM_DICT_FST` (`ScopedTermDict`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{InternalSystemPrivilege, QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{AnalyzerRegistry, analyze_phrase_tokens, bounded_edit_distance};
use serde::{Deserialize, Serialize};

use crate::suggest::{SuggestOption, SuggestResultEntry};

/// Default maximum suggestions per token.
pub const DEFAULT_TERM_SIZE: usize = 5;

/// Controls when suggestions are emitted for an input term.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuggestMode {
    /// Only suggest corrections for terms not present in the index (`doc_freq == 0`).
    #[default]
    Missing,
    /// Only suggest terms whose document frequency strictly exceeds the input term's.
    Popular,
    /// Always suggest candidate corrections regardless of input frequency.
    Always,
}

/// Ranking order for `term` suggester options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuggestSort {
    /// Rank by string similarity score DESC, frequency DESC, text ASC.
    #[default]
    Score,
    /// Rank by frequency DESC, string similarity score DESC, text ASC.
    Frequency,
}

/// Request specification for an OpenSearch `term` suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermSuggestSpec {
    /// Target indexed field.
    pub field: String,
    /// Analyzer used to tokenize input text (default `"standard"`).
    #[serde(default = "default_analyzer")]
    pub analyzer: String,
    /// Maximum suggestions returned per token (default `5`).
    #[serde(default = "default_term_size")]
    pub size: usize,
    /// Controls when suggestions are generated (`missing`, `popular`, `always`).
    #[serde(default)]
    pub suggest_mode: SuggestMode,
    /// Ranking order (`score` or `frequency`).
    #[serde(default)]
    pub sort: SuggestSort,
    /// Maximum Levenshtein / Damerau-Levenshtein edit distance (`0..=2`, default `2`).
    #[serde(default = "default_max_edits")]
    pub max_edits: usize,
    /// Leading exact prefix length required (default `1`).
    #[serde(default = "default_prefix_length")]
    pub prefix_length: usize,
    /// Minimum input token length eligible for suggestion (default `4`).
    #[serde(default = "default_min_word_length")]
    pub min_word_length: usize,
    /// Minimum document frequency threshold (`>= 1.0` absolute, `< 1.0` fraction of total docs).
    #[serde(default = "default_min_doc_freq")]
    pub min_doc_freq: f64,
    /// Maximum term frequency threshold (`>= 1.0` absolute, `< 1.0` fraction of total docs).
    #[serde(default = "default_max_term_freq")]
    pub max_term_freq: f64,
    /// Lowercase input terms before matching (default `true`).
    #[serde(default = "default_true")]
    pub lowercase_terms: bool,
    /// Treat adjacent character swaps as 1 edit (default `true`).
    #[serde(default = "default_true")]
    pub transpositions: bool,
}

fn default_analyzer() -> String {
    "standard".to_owned()
}
const fn default_term_size() -> usize {
    DEFAULT_TERM_SIZE
}
const fn default_max_edits() -> usize {
    2
}
const fn default_prefix_length() -> usize {
    1
}
const fn default_min_word_length() -> usize {
    4
}
const fn default_min_doc_freq() -> f64 {
    0.0
}
const fn default_max_term_freq() -> f64 {
    0.01
}
const fn default_true() -> bool {
    true
}

impl TermSuggestSpec {
    /// Creates a [`TermSuggestSpec`] with OpenSearch-compatible defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            analyzer: default_analyzer(),
            size: DEFAULT_TERM_SIZE,
            suggest_mode: SuggestMode::Missing,
            sort: SuggestSort::Score,
            max_edits: 2,
            prefix_length: 1,
            min_word_length: 4,
            min_doc_freq: 0.0,
            max_term_freq: 0.01,
            lowercase_terms: true,
            transpositions: true,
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
    pub const fn with_max_edits(mut self, max_edits: usize) -> Self {
        self.max_edits = max_edits;
        self
    }

    /// Sets `prefix_length`.
    #[must_use]
    pub const fn with_prefix_length(mut self, prefix_length: usize) -> Self {
        self.prefix_length = prefix_length;
        self
    }

    /// Sets `min_word_length`.
    #[must_use]
    pub const fn with_min_word_length(mut self, min_word_length: usize) -> Self {
        self.min_word_length = min_word_length;
        self
    }

    /// Sets `min_doc_freq`.
    #[must_use]
    pub const fn with_min_doc_freq(mut self, min_doc_freq: f64) -> Self {
        self.min_doc_freq = min_doc_freq;
        self
    }

    /// Sets `max_term_freq`.
    #[must_use]
    pub const fn with_max_term_freq(mut self, max_term_freq: f64) -> Self {
        self.max_term_freq = max_term_freq;
        self
    }
}

/// Collects live, DLS/FLS-scoped `(term -> total_doc_freq)` across `segments` for `field`.
pub(crate) fn collect_field_term_freqs(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<(HashMap<String, u64>, u64)> {
    let priv_token = InternalSystemPrivilege::acquire_audited_internal("quorix-search::suggest");
    let mut freqs: HashMap<String, u64> = HashMap::new();
    let mut total_docs = 0_u64;

    for seg in segments {
        total_docs = total_docs.saturating_add(u64::from(seg.doc_count_internal(&priv_token)));
        let Some(field_id) = seg.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dict) = seg.term_dict(field_id, sec) else {
            continue;
        };
        let mut iter = dict.iter_all();
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            let Ok(term_str) = std::str::from_utf8(term_bytes) else {
                continue;
            };
            let df = dict.live_doc_freq(&meta)?;
            if df > 0 {
                *freqs.entry(term_str.to_owned()).or_insert(0) += u64::from(df);
            }
        }
    }
    Ok((freqs, total_docs))
}

/// Executes a direct `term` suggester across `segments` for `text`.
pub fn execute_term_suggest(
    text: &str,
    spec: &TermSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SuggestResultEntry>> {
    if !sec.can_access_field_unmasked(&spec.field) {
        return Err(QuorixError::Forbidden {
            reason: format!("FLS denied access to suggest field [{}]", spec.field),
        });
    }

    let (term_freqs, total_docs) = collect_field_term_freqs(segments, &spec.field, sec)?;
    let tokens = analyze_phrase_tokens(analyzers, &spec.analyzer, text)?;
    let mut results = Vec::with_capacity(tokens.len());

    let min_df = resolve_threshold(spec.min_doc_freq, total_docs);
    let max_tf = if spec.max_term_freq <= 0.0 {
        u64::MAX
    } else if spec.max_term_freq >= 1.0 {
        spec.max_term_freq.floor() as u64
    } else {
        // Fractional threshold: apply against total_docs, floored to at least 1 for small shards.
        ((spec.max_term_freq * total_docs as f64).floor() as u64).max(1)
    };

    let mut search_from = 0usize;
    for tok in tokens {
        let term = if spec.lowercase_terms {
            tok.term.to_lowercase()
        } else {
            tok.term.clone()
        };
        let (offset_utf16, length_utf16) = find_token_utf16_span(text, &term, &mut search_from);

        let options = suggest_single_term(&term, spec, &term_freqs, min_df, max_tf);
        results.push(SuggestResultEntry {
            text: tok.term,
            offset: offset_utf16,
            length: length_utf16,
            options,
        });
    }

    Ok(results)
}

/// Generates ranked candidate corrections for a single analyzed `term` using pre-collected freqs.
pub(crate) fn suggest_single_term(
    term: &str,
    spec: &TermSuggestSpec,
    term_freqs: &HashMap<String, u64>,
    min_df: u64,
    max_tf: u64,
) -> Vec<SuggestOption> {
    let char_len = term.chars().count();
    if spec.size == 0 || char_len < spec.min_word_length {
        return Vec::new();
    }

    let input_df = term_freqs.get(term).copied().unwrap_or(0);
    if input_df > max_tf {
        return Vec::new();
    }
    if spec.suggest_mode == SuggestMode::Missing && input_df > 0 {
        return Vec::new();
    }

    let max_edits = spec.max_edits.min(2);
    let q_chars: Vec<char> = term.chars().collect();
    let pfx_len = spec.prefix_length.min(q_chars.len());
    let prefix: String = q_chars[..pfx_len].iter().collect();

    let mut candidates: Vec<(String, f32, u64)> = Vec::new();
    for (cand, &df) in term_freqs {
        if df < min_df || cand == term {
            continue;
        }
        if spec.suggest_mode == SuggestMode::Popular && df <= input_df {
            continue;
        }
        if !cand.starts_with(&prefix) {
            continue;
        }
        let c_chars: Vec<char> = cand.chars().collect();
        if let Some(dist) =
            bounded_edit_distance(&q_chars, &c_chars, max_edits, spec.transpositions)
            && dist > 0
        {
            let max_len = q_chars.len().max(c_chars.len()).max(1) as f32;
            let score = (1.0 - (dist as f32 / max_len)).max(0.0);
            candidates.push((cand.clone(), score, df));
        }
    }

    match spec.sort {
        SuggestSort::Score => candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        }),
        SuggestSort::Frequency => candidates.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        }),
    }

    candidates
        .into_iter()
        .take(spec.size)
        .map(|(text, score, freq)| SuggestOption {
            text,
            score,
            freq: Some(freq),
            collate_match: None,
            highlighted: None,
            id: None,
            index: None,
            payload: None,
            contexts: None,
        })
        .collect()
}

fn resolve_threshold(val: f64, total_docs: u64) -> u64 {
    if val <= 0.0 {
        0
    } else if val >= 1.0 {
        val.floor() as u64
    } else {
        (val * total_docs as f64).ceil() as u64
    }
}

fn find_token_utf16_span(text: &str, token: &str, search_from: &mut usize) -> (usize, usize) {
    let lower = text.to_lowercase();
    let start_byte = lower
        .get(*search_from..)
        .and_then(|slice| slice.find(token).map(|rel| *search_from + rel));
    if let Some(b) = start_byte {
        let offset = text[..b].encode_utf16().count();
        let len = token.encode_utf16().count();
        *search_from = b + token.len();
        (offset, len)
    } else {
        (0, token.encode_utf16().count())
    }
}
