//! `phrase` suggester: a noisy channel spell checker over the terms of one index (candidate
//! generators, a smoothed language model over shingles, `collate` checks and `highlight` tags).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{
    AnalyzerRegistry, QueryExecOptions, analyze_suggest_tokens, analyzer_shingle_shape,
    execute_query_on_shard, parse_query_dsl,
};
use serde::{Deserialize, Serialize};

pub use crate::suggest::noisy_channel::SmoothingModel;
use crate::suggest::noisy_channel::{CheckerParams, DirectGenerator, WordScorer, get_corrections};
use crate::suggest::spell::ShardTerms;
pub use crate::suggest::spell::{SpellDistance, SpellMode, SpellSort};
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

/// Collation of suggestions: a query template run against the index with every suggestion.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CollateOptions {
    /// Query template (JSON) with `{{suggestion}}` and parameter placeholders.
    #[serde(default)]
    pub query: String,
    /// Parameters of the template, rendered as text.
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    /// Keep suggestions without a match and flag them with `collate_match`.
    #[serde(default)]
    pub prune: bool,
}

impl CollateOptions {
    /// A collation that runs a `match` or `match_phrase` over `field`.
    #[must_use]
    pub fn matching(field: &str, require_phrase: bool, prune: bool) -> Self {
        let kind = if require_phrase {
            "match_phrase"
        } else {
            "match"
        };
        Self {
            query: format!("{{\"{kind}\":{{\"{field}\":\"{{{{suggestion}}}}\"}}}}"),
            params: BTreeMap::new(),
            prune,
        }
    }
}

/// One direct candidate generator of the phrase suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DirectGeneratorSpec {
    /// Field the candidates are taken from.
    pub field: String,
    /// Analyzer applied to the input term before looking up candidates.
    pub pre_filter: Option<String>,
    /// Analyzer applied to every candidate.
    pub post_filter: Option<String>,
    /// When candidates are generated.
    pub suggest_mode: SpellMode,
    /// Minimum document frequency of a candidate.
    pub min_doc_freq: f32,
    /// Minimum similarity of a candidate.
    pub accuracy: f32,
    /// Candidates per input term.
    pub size: usize,
    /// Order of the candidates.
    pub sort: SpellSort,
    /// How the similarity is measured.
    pub string_distance: SpellDistance,
    /// Maximum edit distance.
    pub max_edits: i32,
    /// How many terms are inspected per candidate wanted.
    pub max_inspections: i32,
    /// Terms more frequent than this are not corrected.
    pub max_term_freq: f32,
    /// Leading characters that must match.
    pub prefix_length: i32,
    /// Shortest term that is corrected.
    pub min_word_length: i32,
}

impl Default for DirectGeneratorSpec {
    fn default() -> Self {
        Self {
            field: String::new(),
            pre_filter: None,
            post_filter: None,
            suggest_mode: SpellMode::Missing,
            min_doc_freq: 0.0,
            accuracy: 0.5,
            size: 5,
            sort: SpellSort::Score,
            string_distance: SpellDistance::Internal,
            max_edits: 2,
            max_inspections: 5,
            max_term_freq: 0.01,
            prefix_length: 1,
            min_word_length: 4,
        }
    }
}

/// Request specification for an OpenSearch `phrase` suggester.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhraseSuggestSpec {
    /// Field of the language model.
    pub field: String,
    /// Analyzer of the input text; the search analyzer of the field when absent.
    pub analyzer: Option<String>,
    /// Suggestions returned.
    pub size: usize,
    /// Suggestions per index; `max(size, 5)` when absent.
    pub shard_size: Option<usize>,
    /// Longest n-gram of the language model; the shingle size of the analyzer or `1` when absent.
    pub gram_size: Option<usize>,
    /// Number (`>= 1`) or fraction of misspelled terms.
    pub max_errors: f32,
    /// Required score of a suggestion relative to the input.
    pub confidence: f32,
    /// Probability that an indexed term is misspelled.
    pub real_word_error_likelihood: f32,
    /// Separator of the grams of the language model.
    pub separator: String,
    /// Skip shingles of the input.
    pub force_unigrams: bool,
    /// Inputs with this many terms or more get no suggestion.
    pub token_limit: usize,
    /// Smoothing of the language model.
    pub smoothing: SmoothingModel,
    /// Candidate generators; one over the field when empty.
    pub direct_generator: Vec<DirectGeneratorSpec>,
    /// Tags wrapped around corrected terms.
    pub highlight: Option<SuggestHighlight>,
    /// Query that every suggestion is checked with.
    pub collate: Option<CollateOptions>,
}

impl Default for PhraseSuggestSpec {
    fn default() -> Self {
        Self {
            field: String::new(),
            analyzer: None,
            size: DEFAULT_PHRASE_SIZE,
            shard_size: None,
            gram_size: None,
            max_errors: 0.5,
            confidence: 1.0,
            real_word_error_likelihood: 0.95,
            separator: " ".to_owned(),
            force_unigrams: true,
            token_limit: 10,
            smoothing: SmoothingModel::default(),
            direct_generator: Vec::new(),
            highlight: None,
            collate: None,
        }
    }
}

impl PhraseSuggestSpec {
    /// Creates a [`PhraseSuggestSpec`] with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            ..Self::default()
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
        self.gram_size = Some(gram_size);
        self
    }

    /// Sets `max_errors`.
    #[must_use]
    pub const fn with_max_errors(mut self, max_errors: f32) -> Self {
        self.max_errors = max_errors;
        self
    }

    /// Sets `confidence`.
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f32) -> Self {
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

/// The answer of one index: its entry and the lowest score an option needs.
pub(crate) struct PhraseOutcome {
    pub entry: SuggestResultEntry,
    pub cutoff: f64,
}

fn empty_entry(text: &str, cutoff: f64) -> PhraseOutcome {
    PhraseOutcome {
        entry: SuggestResultEntry {
            text: text.to_owned(),
            offset: 0,
            length: text.encode_utf16().count(),
            options: Vec::new(),
        },
        cutoff,
    }
}

fn unknown_analyzer(name: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("analyzer [{name}] doesn't exists"),
    }
}

/// Runs the phrase suggester over the segments of one index. `default_analyzer` names the search
/// analyzer of a field.
pub(crate) fn run_phrase_index(
    text: &str,
    spec: &PhraseSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    default_analyzer: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<PhraseOutcome> {
    if !sec.can_access_field_unmasked(&spec.field) {
        return Err(QuorixError::Forbidden {
            reason: format!("FLS denied access to suggest field [{}]", spec.field),
        });
    }
    let analyzer = match &spec.analyzer {
        Some(name) => {
            if !analyzers.contains_analyzer(name) {
                return Err(unknown_analyzer(name));
            }
            name.clone()
        }
        None => default_analyzer(&spec.field).unwrap_or_else(|| "standard".to_owned()),
    };
    for generator in &spec.direct_generator {
        for filter in [&generator.pre_filter, &generator.post_filter]
            .into_iter()
            .flatten()
        {
            if !analyzers.contains_analyzer(filter) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Analyzer [{filter}] doesn't exists"),
                });
            }
        }
        if generator.max_edits < 1 || generator.max_edits > 2 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("Illegal max_edits value {}", generator.max_edits),
            });
        }
    }
    let mut gram_size = spec.gram_size.unwrap_or(1);
    let shape = if spec.gram_size.is_none() || spec.direct_generator.is_empty() {
        analyzer_shingle_shape(analyzers, &analyzer)?
    } else {
        None
    };
    if spec.gram_size.is_none()
        && let Some(shape) = shape
    {
        gram_size = shape.max_size;
    }
    let default_generator;
    let generator_specs: &[DirectGeneratorSpec] = if spec.direct_generator.is_empty() {
        if let Some(shape) = shape
            && shape.min_size > 1
            && !shape.output_unigrams
            && spec.force_unigrams
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "The default candidate generator for phrase suggest can't operate on field: [{}] since it doesn't emit unigrams. If this is intentional try to set the candidate generator field explicitly",
                    spec.field
                ),
            });
        }
        default_generator = [DirectGeneratorSpec {
            field: spec.field.clone(),
            ..DirectGeneratorSpec::default()
        }];
        &default_generator
    } else {
        &spec.direct_generator
    };
    let size = spec.size;
    let shard_size = spec.shard_size.unwrap_or_else(|| size.max(5));
    let rwel = f64::from(spec.real_word_error_likelihood);

    let shard = ShardTerms::new(segments, sec);
    let mut gens = Vec::new();
    for g in generator_specs {
        if let Some(terms) = shard.field(&g.field)? {
            gens.push(DirectGenerator::new(terms, g, shard.max_doc, rwel));
        }
    }
    let Some(suggest_terms) = shard.field(&spec.field)? else {
        return Ok(empty_entry(text, f64::from_bits(1)));
    };
    if gens.is_empty() {
        return Ok(empty_entry(text, f64::from_bits(1)));
    }
    let scorer = WordScorer::new(
        &suggest_terms,
        &shard,
        rwel,
        &spec.separator,
        spec.smoothing,
    );
    let tokens = analyze_suggest_tokens(analyzers, &analyzer, text)?;
    let result = get_corrections(
        &tokens,
        &gens,
        analyzers,
        &shard,
        &scorer,
        &CheckerParams {
            real_word_likelihood: rwel,
            require_unigram: spec.force_unigrams,
            token_limit: spec.token_limit,
            max_errors: spec.max_errors,
            num_corrections: shard_size,
            confidence: spec.confidence,
            gram_size,
        },
    )?;
    let mut outcome = empty_entry(text, result.cutoff_score);
    let seg_refs: Vec<&dyn SegmentReader> = segments.iter().map(Arc::as_ref).collect();
    for correction in &result.corrections {
        let phrase = correction.join(None);
        let mut matched = true;
        if let Some(collate) = &spec.collate {
            let mut vars = collate.params.clone();
            vars.insert("suggestion".to_owned(), phrase.clone());
            let query = parse_query_dsl(&render_template(&collate.query, &vars))?;
            let res = execute_query_on_shard(
                &query,
                &seg_refs,
                sec,
                analyzers,
                QueryExecOptions::default(),
            )?;
            matched = !res.hits.is_empty();
        }
        let prune = spec.collate.as_ref().is_some_and(|c| c.prune);
        if !matched && !prune {
            continue;
        }
        let score = correction.score as f32;
        if f64::from(score) <= result.cutoff_score {
            continue;
        }
        outcome.entry.options.push(SuggestOption {
            highlighted: spec
                .highlight
                .as_ref()
                .map(|h| correction.join(Some((&h.pre_tag, &h.post_tag)))),
            text: phrase,
            score,
            freq: None,
            collate_match: prune.then_some(matched),
            id: None,
            index: None,
            payload: None,
            contexts: None,
        });
    }
    Ok(outcome)
}

/// Fills the `{{name}}` placeholders of a JSON template; `{{{name}}}` is not escaped.
fn render_template(template: &str, vars: &BTreeMap<String, String>) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let (raw, name_end, skip) = if let Some(inner) = after.strip_prefix('{') {
            (true, inner.find("}}}"), 3)
        } else {
            (false, after.find("}}"), 2)
        };
        let Some(end) = name_end else {
            out.push_str(&rest[start..]);
            return out;
        };
        let inner = if raw { &after[1..] } else { after };
        let name = inner[..end].trim().trim_start_matches('&').trim();
        if let Some(value) = vars.get(name) {
            if raw {
                out.push_str(value);
            } else {
                push_json_escaped(&mut out, value);
            }
        }
        let consumed = start + 2 + usize::from(raw) + end + skip;
        rest = &rest[consumed..];
    }
    out.push_str(rest);
    out
}

fn push_json_escaped(out: &mut String, value: &str) {
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

/// Merges the answers of several indices into one entry of at most `size` options.
pub(crate) fn reduce_phrase(mut outcomes: Vec<PhraseOutcome>, size: usize) -> SuggestResultEntry {
    if outcomes.len() == 1 {
        let mut entry = outcomes.remove(0).entry;
        entry.options.truncate(size);
        return entry;
    }
    let cutoff = outcomes
        .iter()
        .map(|o| o.cutoff)
        .fold(f64::from_bits(1), f64::max);
    let mut leader = outcomes.remove(0).entry;
    let mut merged: Vec<SuggestOption> = Vec::new();
    let rest = std::iter::once(std::mem::take(&mut leader.options))
        .chain(outcomes.into_iter().map(|o| o.entry.options));
    for options in rest {
        for option in options {
            if let Some(known) = merged.iter_mut().find(|m| m.text == option.text) {
                known.score = known.score.max(option.score);
                known.collate_match = match (known.collate_match, option.collate_match) {
                    (Some(a), Some(b)) => Some(a || b),
                    (None, other) => other,
                    (kept, None) => kept,
                };
            } else {
                merged.push(option);
            }
        }
    }
    merged.retain(|o| f64::from(o.score) > cutoff);
    merged.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.text.as_bytes().cmp(b.text.as_bytes()))
    });
    merged.truncate(size);
    leader.options = merged;
    leader
}

/// Executes a `phrase` suggester across `segments` of one index for `text`.
pub fn execute_phrase_suggest(
    text: &str,
    spec: &PhraseSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<SuggestResultEntry>> {
    let outcome = run_phrase_index(text, spec, segments, analyzers, sec, &|_| None)?;
    Ok(vec![reduce_phrase(vec![outcome], spec.size)])
}
