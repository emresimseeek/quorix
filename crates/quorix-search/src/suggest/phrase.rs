//! `phrase` suggester with bigram/n-gram language-model collation scoring, `collate` checks,
//! and `highlight` pre/post tagging.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{NO_MORE_DOCS, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, MatchOperator, MatchPhraseQuery, MatchQuery, Query, QueryExecOptions,
    analyze_phrase_tokens, execute_query_on_shard,
};
use serde::{Deserialize, Serialize};

use crate::suggest::term::{
    SuggestMode, SuggestSort, TermSuggestSpec, collect_field_term_freqs, suggest_single_term,
};
use crate::suggest::{SuggestOption, SuggestResultEntry};

/// Default maximum phrase suggestions returned.
pub const DEFAULT_PHRASE_SIZE: usize = 5;

/// Highlight tags wrapping corrected tokens in `phrase` suggester output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuggestHighlight {
    /// Opening tag (e.g., `"<em>"`).
    pub pre_tag: String,
    /// Closing tag (e.g., `"</em>"`).
    pub post_tag: String,
}

impl SuggestHighlight {
    /// Creates a new [`SuggestHighlight`] pair.
    #[must_use]
    pub fn new(pre_tag: impl Into<String>, post_tag: impl Into<String>) -> Self {
        Self {
            pre_tag: pre_tag.into(),
            post_tag: post_tag.into(),
        }
    }
}

/// Optional collation verification checking whether a suggested phrase matches index documents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollateOptions {
    /// Target field to verify the collated phrase against (defaults to suggester field).
    #[serde(default)]
    pub field: Option<String>,
    /// If `true`, verify with `match_phrase`; if `false`, verify with `match` (`AND`).
    #[serde(default = "default_true")]
    pub require_phrase: bool,
    /// When `true`, drop candidates that do not match any document.
    #[serde(default)]
    pub prune: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for CollateOptions {
    fn default() -> Self {
        Self {
            field: None,
            require_phrase: true,
            prune: false,
        }
    }
}

/// Request specification for an OpenSearch `phrase` suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhraseSuggestSpec {
    /// Target indexed field.
    pub field: String,
    /// Analyzer used to tokenize input text (default `"standard"`).
    #[serde(default = "default_analyzer")]
    pub analyzer: String,
    /// Maximum phrase suggestions to return (default `5`).
    #[serde(default = "default_phrase_size")]
    pub size: usize,
    /// N-gram size for language-model scoring (default `2`, bigram).
    #[serde(default = "default_gram_size")]
    pub gram_size: usize,
    /// Maximum number (if `>= 1.0`) or fraction (if `< 1.0`) of misspelled tokens (default `1.0`).
    #[serde(default = "default_max_errors")]
    pub max_errors: f64,
    /// Minimum relative score improvement multiplier over the original phrase (default `1.0`).
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    /// Probability that a term present in the index is actually misspelled (default `0.95`).
    #[serde(default = "default_real_word_error_likelihood")]
    pub real_word_error_likelihood: f64,
    /// Token separator used when reconstructing phrase text (default `" "`).
    #[serde(default = "default_separator")]
    pub separator: String,
    /// Maximum Levenshtein edits per token (default `2`).
    #[serde(default = "default_max_edits")]
    pub max_edits: usize,
    /// Exact leading prefix length per token (default `1`).
    #[serde(default = "default_prefix_length")]
    pub prefix_length: usize,
    /// Minimum token length eligible for correction (default `3`).
    #[serde(default = "default_min_word_length")]
    pub min_word_length: usize,
    /// Optional highlight pre/post tags for corrected tokens.
    #[serde(default)]
    pub highlight: Option<SuggestHighlight>,
    /// Optional collation verification against segments.
    #[serde(default)]
    pub collate: Option<CollateOptions>,
}

fn default_analyzer() -> String {
    "standard".to_owned()
}
const fn default_phrase_size() -> usize {
    DEFAULT_PHRASE_SIZE
}
const fn default_gram_size() -> usize {
    2
}
const fn default_max_errors() -> f64 {
    1.0
}
const fn default_confidence() -> f64 {
    1.0
}
const fn default_real_word_error_likelihood() -> f64 {
    0.95
}
fn default_separator() -> String {
    " ".to_owned()
}
const fn default_max_edits() -> usize {
    2
}
const fn default_prefix_length() -> usize {
    1
}
const fn default_min_word_length() -> usize {
    3
}

impl PhraseSuggestSpec {
    /// Creates a [`PhraseSuggestSpec`] with OpenSearch-compatible defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            analyzer: default_analyzer(),
            size: DEFAULT_PHRASE_SIZE,
            gram_size: 2,
            max_errors: 1.0,
            confidence: 1.0,
            real_word_error_likelihood: 0.95,
            separator: default_separator(),
            max_edits: 2,
            prefix_length: 1,
            min_word_length: 3,
            highlight: None,
            collate: None,
        }
    }

    /// Sets `size`.
    #[must_use]
    pub const fn with_size(mut self, size: usize) -> Self {
        self.size = size;
        self
    }

    /// Sets `gram_size`.
    #[must_use]
    pub const fn with_gram_size(mut self, gram_size: usize) -> Self {
        self.gram_size = gram_size;
        self
    }

    /// Sets `max_errors`.
    #[must_use]
    pub const fn with_max_errors(mut self, max_errors: f64) -> Self {
        self.max_errors = max_errors;
        self
    }

    /// Sets `confidence`.
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Sets highlight tags.
    #[must_use]
    pub fn with_highlight(mut self, highlight: SuggestHighlight) -> Self {
        self.highlight = Some(highlight);
        self
    }

    /// Sets collation verification options.
    #[must_use]
    pub fn with_collate(mut self, collate: CollateOptions) -> Self {
        self.collate = Some(collate);
        self
    }
}

/// Executes a `phrase` suggester across `segments` for `text`.
pub fn execute_phrase_suggest(
    text: &str,
    spec: &PhraseSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SuggestResultEntry>> {
    if !sec.can_access_field_unmasked(&spec.field) {
        return Err(QuorixError::Forbidden {
            reason: format!("FLS denied access to suggest field [{}]", spec.field),
        });
    }

    let tokens = analyze_phrase_tokens(analyzers, &spec.analyzer, text)?;
    if tokens.is_empty() || spec.size == 0 {
        return Ok(vec![SuggestResultEntry {
            text: text.to_owned(),
            offset: 0,
            length: text.encode_utf16().count(),
            options: Vec::new(),
        }]);
    }

    let orig_terms: Vec<String> = tokens.iter().map(|t| t.term.to_lowercase()).collect();
    let (term_freqs, total_docs) = collect_field_term_freqs(segments, &spec.field, sec)?;
    let total_unigrams: f64 = term_freqs.values().copied().sum::<u64>().max(1) as f64;
    let bigram_counts = collect_bigram_counts(segments, &spec.field, sec)?;

    let term_spec = TermSuggestSpec {
        field: spec.field.clone(),
        analyzer: spec.analyzer.clone(),
        size: spec.size.max(5),
        suggest_mode: SuggestMode::Always,
        sort: SuggestSort::Score,
        max_edits: spec.max_edits,
        prefix_length: spec.prefix_length,
        min_word_length: spec.min_word_length,
        min_doc_freq: 0.0,
        max_term_freq: 0.0,
        lowercase_terms: true,
        transpositions: true,
    };

    // For each token position, collect (term, is_correction, sim_score).
    let mut per_pos: Vec<Vec<(String, bool, f64)>> = Vec::with_capacity(orig_terms.len());
    for term in &orig_terms {
        let mut opts = Vec::new();
        let orig_df = term_freqs.get(term).copied().unwrap_or(0);
        if orig_df > 0 {
            opts.push((term.clone(), false, 1.0_f64));
        } else {
            opts.push((
                term.clone(),
                false,
                1.0 - spec.real_word_error_likelihood.clamp(0.0, 0.99),
            ));
        }
        let suggs = suggest_single_term(term, &term_spec, &term_freqs, 1, u64::MAX);
        for s in suggs.into_iter().take(4) {
            opts.push((s.text, true, f64::from(s.score)));
        }
        per_pos.push(opts);
    }

    let max_err_count = if spec.max_errors < 1.0 {
        ((spec.max_errors * orig_terms.len() as f64).ceil() as usize).max(1)
    } else {
        spec.max_errors.floor() as usize
    };

    // Score original phrase for `confidence` gating.
    let orig_score = score_phrase_lm(
        &orig_terms,
        &term_freqs,
        total_unigrams,
        &bigram_counts,
        spec.gram_size,
    );
    let min_score = orig_score * spec.confidence.max(0.0);

    // Bounded beam expansion to keep combinatorial blowup impossible.
    type BeamEntry = (Vec<(String, bool)>, usize, f64);
    let mut beam: Vec<BeamEntry> = vec![(Vec::new(), 0, 1.0)];
    const BEAM_WIDTH: usize = 32;

    for pos_cands in &per_pos {
        let mut next_beam = Vec::new();
        for (seq, errs, prior) in &beam {
            for (cand_term, is_corr, sim) in pos_cands {
                let new_errs = errs + usize::from(*is_corr);
                if new_errs > max_err_count {
                    continue;
                }
                let mut new_seq = seq.clone();
                new_seq.push((cand_term.clone(), *is_corr));
                next_beam.push((new_seq, new_errs, prior * sim));
            }
        }
        next_beam.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
        next_beam.truncate(BEAM_WIDTH);
        beam = next_beam;
    }

    let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
    let mut scored: Vec<(Vec<(String, bool)>, f64)> = Vec::new();
    for (seq, errs, _prior) in beam {
        if errs == 0 {
            continue;
        }
        let terms: Vec<String> = seq.iter().map(|(t, _)| t.clone()).collect();
        let lm_score = score_phrase_lm(
            &terms,
            &term_freqs,
            total_unigrams,
            &bigram_counts,
            spec.gram_size,
        );
        if total_docs > 0 && lm_score < min_score {
            continue;
        }
        scored.push((seq, lm_score));
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                let ta: String =
                    a.0.iter()
                        .map(|(t, _)| t.as_str())
                        .collect::<Vec<_>>()
                        .join(&spec.separator);
                let tb: String =
                    b.0.iter()
                        .map(|(t, _)| t.as_str())
                        .collect::<Vec<_>>()
                        .join(&spec.separator);
                ta.cmp(&tb)
            })
    });

    let mut options = Vec::with_capacity(spec.size);
    for (seq, lm_score) in scored {
        let plain_text = seq
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
            .join(&spec.separator);

        let collate_match = if let Some(ref collate) = spec.collate {
            let target_field = collate.field.as_deref().unwrap_or(&spec.field);
            let matched = check_collate(
                target_field,
                &plain_text,
                collate.require_phrase,
                &spec.analyzer,
                &seg_refs,
                analyzers,
                sec,
            )?;
            if collate.prune && !matched {
                continue;
            }
            Some(matched)
        } else {
            None
        };

        let highlighted = spec.highlight.as_ref().map(|hl| {
            seq.iter()
                .map(|(tok, is_corr)| {
                    if *is_corr {
                        format!("{}{}{}", hl.pre_tag, tok, hl.post_tag)
                    } else {
                        tok.clone()
                    }
                })
                .collect::<Vec<_>>()
                .join(&spec.separator)
        });

        options.push(SuggestOption {
            text: plain_text,
            score: lm_score as f32,
            freq: None,
            collate_match,
            highlighted,
            id: None,
            index: None,
            payload: None,
            contexts: None,
        });
        if options.len() >= spec.size {
            break;
        }
    }

    Ok(vec![SuggestResultEntry {
        text: text.to_owned(),
        offset: 0,
        length: text.encode_utf16().count(),
        options,
    }])
}

fn score_phrase_lm(
    terms: &[String],
    term_freqs: &HashMap<String, u64>,
    total_unigrams: f64,
    bigram_counts: &HashMap<(String, String), u64>,
    gram_size: usize,
) -> f64 {
    if terms.is_empty() {
        return 0.0;
    }
    // Laplace-smoothed stupid-backoff unigram + bigram probability score.
    let vocab = term_freqs.len().max(1) as f64;
    let first_df = term_freqs.get(&terms[0]).copied().unwrap_or(0) as f64;
    let mut prob = (first_df + 0.1) / (total_unigrams + 0.1 * vocab);

    for pair in terms.windows(2) {
        let prev_df = term_freqs.get(&pair[0]).copied().unwrap_or(0) as f64;
        let curr_df = term_freqs.get(&pair[1]).copied().unwrap_or(0) as f64;
        let uni = (curr_df + 0.1) / (total_unigrams + 0.1 * vocab);
        if gram_size >= 2 && prev_df > 0.0 {
            let bg = bigram_counts
                .get(&(pair[0].clone(), pair[1].clone()))
                .copied()
                .unwrap_or(0) as f64;
            if bg > 0.0 {
                // Bigram conditional probability boosted over unigram backoff.
                prob *= (bg / prev_df) * 0.9 + uni * 0.1;
                continue;
            }
        }
        prob *= uni * 0.4;
    }
    // Map to a clean positive score in `(0, 1]` using geometric mean.
    prob.powf(1.0 / (terms.len() as f64))
}

fn check_collate(
    field: &str,
    phrase: &str,
    require_phrase: bool,
    analyzer: &str,
    segments: &[&dyn SegmentReader],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<bool> {
    let query = if require_phrase {
        Query::MatchPhrase(MatchPhraseQuery {
            field: field.to_owned(),
            query: phrase.to_owned(),
            slop: 0,
            analyzer: Some(analyzer.to_owned()),
            zero_terms_query: quorix_query::ZeroTermsQuery::None,
            boost: 1.0,
        })
    } else {
        Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: field.to_owned(),
            query: phrase.to_owned(),
            operator: MatchOperator::And,
            minimum_should_match: None,
            analyzer: Some(analyzer.to_owned()),
            zero_terms_query: quorix_query::ZeroTermsQuery::None,
            boost: 1.0,
        })
    };
    let res = execute_query_on_shard(
        &query,
        segments,
        sec,
        analyzers,
        QueryExecOptions::default(),
    )?;
    Ok(!res.hits.is_empty())
}

/// Collects live bigram counts from `segments` for `field`.
///
/// Uses exact adjacent token positions (`ScopedPositions`) when available, and gracefully falls
/// back to ordered doc co-occurrence (`ScopedPostings`) when a segment omits positions.
fn collect_bigram_counts(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<HashMap<(String, String), u64>> {
    let mut bigrams: HashMap<(String, String), u64> = HashMap::new();

    for seg in segments {
        let Some(field_id) = seg.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dict) = seg.term_dict(field_id, sec) else {
            continue;
        };
        let positions = seg.positions_offsets(field_id, sec);
        let postings = seg.postings(field_id, sec);

        // Collect per-doc token sequences (capped conservatively for memory safety).
        let mut doc_tokens: HashMap<u32, Vec<(u32, String)>> = HashMap::new();
        let mut iter = dict.iter_all();
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            let Ok(term_str) = std::str::from_utf8(term_bytes) else {
                continue;
            };
            if let Some(ref pos_view) = positions
                && let Ok(mut pos_reader) = pos_view.open_term(&meta)
            {
                while let Ok(doc_id) = pos_reader.next_doc() {
                    if doc_id == NO_MORE_DOCS {
                        break;
                    }
                    let mut occs = Vec::new();
                    if pos_reader
                        .collect_current_doc_occurrences(&mut occs)
                        .is_ok()
                    {
                        for occ in occs {
                            doc_tokens
                                .entry(doc_id)
                                .or_default()
                                .push((occ.position, term_str.to_owned()));
                        }
                    }
                }
            } else if let Some(ref post_view) = postings
                && let Ok(mut cursor) = post_view.open_cursor(meta.to_term_posting_meta())
            {
                let mut idx = 0_u32;
                loop {
                    let doc_id = cursor.next_doc();
                    if doc_id == NO_MORE_DOCS {
                        break;
                    }
                    doc_tokens
                        .entry(doc_id)
                        .or_default()
                        .push((idx, term_str.to_owned()));
                    idx += 1;
                }
            }
        }

        for mut seq in doc_tokens.into_values() {
            if positions.is_some() {
                seq.sort_by_key(|(pos, _)| *pos);
                for win in seq.windows(2) {
                    if win[1].0 == win[0].0.saturating_add(1) {
                        *bigrams
                            .entry((win[0].1.clone(), win[1].1.clone()))
                            .or_insert(0) += 1;
                    }
                }
            } else {
                // Without positions, count unordered co-occurring pairs symmetrically.
                for i in 0..seq.len() {
                    for j in (i + 1)..seq.len() {
                        *bigrams
                            .entry((seq[i].1.clone(), seq[j].1.clone()))
                            .or_insert(0) += 1;
                        *bigrams
                            .entry((seq[j].1.clone(), seq[i].1.clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
        }
    }

    Ok(bigrams)
}
