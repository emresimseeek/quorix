//! OpenSearch 3.10.1 Suggesters (`completion`, `context`, `term`, `phrase`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) and zero DOM JSON
//! parsing (`sonic_rs::from_slice` / `serde::Deserialize` directly into typed structs).

pub mod completion;
pub mod completion_lookup;
mod noisy_channel;
pub mod phrase;
mod spell;
pub mod term;

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::AnalyzerRegistry;
use serde::{Deserialize, Serialize};

pub use completion::{
    CategoryContextFilter, CompletionEntry, CompletionFuzzy, CompletionIndex, CompletionRegistry,
    CompletionSuggestSpec, ContextFilterValue, ContextQueryItem, ContextQueryValue,
    DEFAULT_COMPLETION_SIZE, DEFAULT_GEO_PRECISION_KM, FUZZINESS_AUTO, GeoContextFilter, GeoPoint,
};
pub use completion_lookup::{
    CompletionFieldInfo, CompletionFieldLookup, CompletionLookupParams, LookupHit, RawContext,
};
pub use phrase::{
    CollateOptions, DEFAULT_PHRASE_SIZE, DirectGeneratorSpec, PhraseSuggestSpec, SmoothingModel,
    SpellDistance, SpellMode, SpellSort, SuggestHighlight, execute_phrase_suggest,
};
pub use term::{
    DEFAULT_TERM_SIZE, SuggestMode, SuggestSort, TermSuggestSpec, execute_term_suggest,
};

/// Single OpenSearch suggest option returned inside a [`SuggestResultEntry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestOption {
    /// Suggested text.
    pub text: String,
    /// Ranking score (weight/context boosted for completion, similarity for term, LM prob for phrase).
    pub score: f32,
    /// Optional document frequency (`term` suggester).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freq: Option<u64>,
    /// Optional collation match flag (`phrase` suggester with `collate`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collate_match: Option<bool>,
    /// Optional highlighted suggestion text (`phrase` suggester with `highlight`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub highlighted: Option<String>,
    /// Optional backing document `_id` (`completion` suggester).
    #[serde(rename = "_id", skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional owning index name (`completion` suggester over named indices).
    #[serde(rename = "_index", default, skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    /// Optional payload (`completion` suggester).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<String>,
    /// Contexts of the suggested input (`completion` suggester on a context-enabled field).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contexts: Option<Vec<(String, Vec<String>)>>,
}

/// Single entry inside a suggester response array (one per input token for `term`, one for
/// `completion`/`phrase`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestResultEntry {
    /// Original input text or token.
    pub text: String,
    /// UTF-16 start offset within the request text.
    pub offset: usize,
    /// UTF-16 length within the request text.
    pub length: usize,
    /// Ranked suggestion options.
    pub options: Vec<SuggestOption>,
}

/// Top-level OpenSearch `suggest` response map (`suggester_name -> Vec<SuggestResultEntry>`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SuggestResponse {
    /// Named suggestion entries mirroring the request keys.
    pub suggest: BTreeMap<String, Vec<SuggestResultEntry>>,
    /// Indices whose shard failed a suggester while others answered (`index`, cause).
    #[serde(skip)]
    pub shard_failures: Vec<(String, QuorixError)>,
}

/// A single named suggester clause in an OpenSearch `suggest` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestClause {
    /// Optional per-clause text (falls back to `SuggestRequest::text`).
    #[serde(default)]
    pub text: Option<String>,
    /// Optional per-clause prefix (`completion` shorthand matching OpenSearch 3.10.1).
    #[serde(default)]
    pub prefix: Option<String>,
    /// Optional per-clause regular expression (`completion` only), matched against the start of
    /// every completion input.
    #[serde(default)]
    pub regex: Option<String>,
    /// Completion suggester specification.
    #[serde(default)]
    pub completion: Option<CompletionSuggestSpec>,
    /// Term suggester specification.
    #[serde(default)]
    pub term: Option<TermSuggestSpec>,
    /// Phrase suggester specification.
    #[serde(default)]
    pub phrase: Option<PhraseSuggestSpec>,
}

/// OpenSearch 3.10.1 `suggest` request payload (typed, zero-DOM deserialization).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SuggestRequest {
    /// Optional global suggest text shared by clauses without local `text`/`prefix`.
    #[serde(default)]
    pub text: Option<String>,
    /// Named suggester clauses.
    #[serde(default)]
    pub suggest: BTreeMap<String, SuggestClause>,
}

impl SuggestRequest {
    /// Parses an OpenSearch `suggest` JSON request payload directly into typed structs without
    /// allocating a DOM (`sonic_rs::Value`).
    pub fn from_json_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        sonic_rs::from_slice(bytes).map_err(|e| QuorixError::Parsing {
            reason: format!("invalid suggest request JSON: {e}"),
            line: None,
            col: None,
            caused_by: None,
        })
    }
}

impl SuggestResponse {
    /// Serializes this [`SuggestResponse`] to UTF-8 JSON bytes using `sonic-rs`.
    pub fn to_json_bytes(&self) -> QuorixResult<Vec<u8>> {
        sonic_rs::to_vec(self).map_err(|e| QuorixError::Internal {
            reason: format!("failed to serialize suggest response: {e}"),
            caused_by: None,
        })
    }
}

/// Executes all clauses in a [`SuggestRequest`] against `segments` and optional `completions`.
pub fn execute_suggest(
    request: &SuggestRequest,
    segments: &[Arc<dyn SegmentReader>],
    completions: Option<&CompletionRegistry>,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<SuggestResponse> {
    let mut suggest = BTreeMap::new();
    for (name, clause) in &request.suggest {
        let input_text = clause
            .prefix
            .as_deref()
            .or(clause.text.as_deref())
            .or(request.text.as_deref())
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("suggester [{name}] requires [text] or [prefix]"),
            })?;

        let entries = if let Some(ref comp_spec) = clause.completion {
            let registry = completions.ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!(
                    "no completion index registry provided for suggester [{name}] on field [{}]",
                    comp_spec.field
                ),
            })?;
            let index =
                registry
                    .get(&comp_spec.field)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!(
                            "completion index not found for field [{}]",
                            comp_spec.field
                        ),
                    })?;
            vec![index.suggest(input_text, comp_spec, segments, sec)?]
        } else if let Some(ref term_spec) = clause.term {
            execute_term_suggest(input_text, term_spec, segments, analyzers, sec)?
        } else if let Some(ref phrase_spec) = clause.phrase {
            execute_phrase_suggest(input_text, phrase_spec, segments, analyzers, sec)?
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "suggester [{name}] must specify one of [completion], [term], or [phrase]"
                ),
            });
        };

        suggest.insert(name.clone(), entries);
    }

    Ok(SuggestResponse {
        suggest,
        shard_failures: Vec::new(),
    })
}

/// Which suggester a clause of a `_search` body `suggest` section runs.
#[must_use]
pub fn suggester_kind(clause: &SuggestClause) -> Option<&'static str> {
    if clause.term.is_some() {
        Some("term")
    } else if clause.phrase.is_some() {
        Some("phrase")
    } else if clause.completion.is_some() {
        Some("completion")
    } else {
        None
    }
}

/// Executes the `suggest` section of a `_search` body over `segments`.
///
/// Unlike [`execute_suggest`], completion lookups are built on demand from the indexed values of
/// the segments (see [`CompletionIndex::from_segments`]), so every suggester sees exactly the live,
/// DLS- and FLS-scoped documents. `segment_indices` names the index owning each segment and
/// `field_is_mapped` tells whether a field exists in the searched mappings and
/// `completion_contexts` returns the context definitions of a completion field. A field that is
/// unmapped or hidden from the caller is treated identically: the term suggester returns empty
/// options and the phrase and completion suggesters reject the request, so a suggester never
/// reveals whether a restricted field exists nor any of its terms.
#[allow(clippy::too_many_arguments)]
pub fn execute_search_suggest(
    request: &SuggestRequest,
    segments: &[Arc<dyn SegmentReader>],
    segment_indices: &[String],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    field_is_mapped: &dyn Fn(&str) -> bool,
    completion_field: &dyn Fn(&str, &str) -> CompletionFieldLookup,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<SuggestResponse> {
    let mut suggest = BTreeMap::new();
    let mut shard_failures: Vec<(String, QuorixError)> = Vec::new();
    for (name, clause) in &request.suggest {
        let input_text = clause
            .regex
            .as_deref()
            .or(clause.prefix.as_deref())
            .or(clause.text.as_deref())
            .or(request.text.as_deref())
            .ok_or_else(|| {
                shard_failure(
                    segment_indices.first().map_or("", String::as_str),
                    QuorixError::IllegalArgument {
                        reason: "The required text option is missing".to_owned(),
                    },
                )
            })?;
        let visible = |field: &str| field_is_mapped(field) && sec.can_access_field_unmasked(field);
        let no_mapping = |field: &str| QuorixError::IllegalArgument {
            reason: format!("no mapping found for field [{field}]"),
        };

        let entries = if let Some(ref spec) = clause.term {
            if visible(&spec.field) {
                let mut outcomes = Vec::new();
                for (label, group) in by_index(segments, segment_indices) {
                    outcomes.push(
                        term::run_term_index(
                            input_text,
                            spec,
                            &group,
                            analyzers,
                            sec,
                            field_analyzer,
                        )
                        .map_err(|e| shard_failure(label, e))?,
                    );
                }
                term::reduce_term(outcomes, spec)
            } else {
                // Same tokens and no options as for a field without any indexed term.
                execute_term_suggest(
                    input_text,
                    spec,
                    &[],
                    analyzers,
                    &SecurityContext::unrestricted(),
                )?
            }
        } else if let Some(ref spec) = clause.phrase {
            let text = clause
                .text
                .as_deref()
                .or(request.text.as_deref())
                .unwrap_or(input_text);
            if !visible(&spec.field) {
                return Err(shard_failure(
                    segment_indices.first().map_or("", String::as_str),
                    no_mapping(&spec.field),
                ));
            }
            vec![execute_phrase_clause(
                text,
                spec,
                segments,
                segment_indices,
                analyzers,
                sec,
                field_analyzer,
            )?]
        } else if let Some(ref spec) = clause.completion {
            let (entry, failed) = execute_completion_clause(
                clause,
                request.text.as_deref(),
                spec,
                segments,
                segment_indices,
                analyzers,
                sec,
                completion_field,
                &visible,
            )?;
            shard_failures.extend(failed);
            vec![entry]
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "suggester [{name}] must specify one of [completion], [term], or [phrase]"
                ),
            });
        };
        suggest.insert(name.clone(), entries);
    }
    shard_failures.dedup();
    Ok(SuggestResponse {
        suggest,
        shard_failures,
    })
}

/// A failure of the shard of `index` while it ran a suggester.
fn shard_failure(index: &str, cause: QuorixError) -> QuorixError {
    if matches!(cause, QuorixError::ShardFailed { .. }) {
        return cause;
    }
    QuorixError::ShardFailed {
        phase: "query".to_owned(),
        failure: Box::new(quorix_common::ShardSearchFailure {
            index: index.to_owned(),
            index_uuid: None,
            shard: 0,
            node: None,
            cause: Box::new(cause),
        }),
    }
}

/// The segments of each index; one group without segments when there are none.
fn by_index<'a>(
    segments: &[Arc<dyn SegmentReader>],
    segment_indices: &'a [String],
) -> Vec<(&'a str, Vec<Arc<dyn SegmentReader>>)> {
    let mut groups: Vec<(&str, Vec<Arc<dyn SegmentReader>>)> = Vec::new();
    for (segment, label) in segments.iter().zip(segment_indices) {
        match groups.iter_mut().find(|(name, _)| *name == label.as_str()) {
            Some((_, group)) => group.push(Arc::clone(segment)),
            None => groups.push((label.as_str(), vec![Arc::clone(segment)])),
        }
    }
    if groups.is_empty() {
        groups.push(("", Vec::new()));
    }
    groups
}

/// Runs a phrase suggester on every index of `segments` and merges the answers.
#[allow(clippy::too_many_arguments)]
fn execute_phrase_clause(
    text: &str,
    spec: &PhraseSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    segment_indices: &[String],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<SuggestResultEntry> {
    let groups = by_index(segments, segment_indices);
    let mut outcomes = Vec::with_capacity(groups.len());
    for (label, group) in &groups {
        outcomes.push(
            phrase::run_phrase_index(text, spec, group, analyzers, sec, field_analyzer)
                .map_err(|e| shard_failure(label, e))?,
        );
    }
    Ok(phrase::reduce_phrase(outcomes, spec.size))
}

/// Runs a completion suggester on every index of `segments` and merges the answers.
#[allow(clippy::too_many_arguments)]
fn execute_completion_clause(
    clause: &SuggestClause,
    request_text: Option<&str>,
    spec: &CompletionSuggestSpec,
    segments: &[Arc<dyn SegmentReader>],
    segment_indices: &[String],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    completion_field: &dyn Fn(&str, &str) -> CompletionFieldLookup,
    visible: &dyn Fn(&str) -> bool,
) -> QuorixResult<(SuggestResultEntry, Vec<(String, QuorixError)>)> {
    let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
    for (segment, label) in segment_indices.iter().enumerate().take(segments.len()) {
        match groups.iter_mut().find(|(name, _)| *name == label.as_str()) {
            Some((_, members)) => members.push(segment),
            None => groups.push((label.as_str(), vec![segment])),
        }
    }
    let first_index = groups.first().map_or("", |(label, _)| *label);
    let text = clause
        .text
        .as_deref()
        .or(clause.prefix.as_deref())
        .or(clause.regex.as_deref())
        .or(request_text)
        .unwrap_or_default();
    let no_mapping = || QuorixError::IllegalArgument {
        reason: format!("no mapping found for field [{}]", spec.field),
    };
    if !visible(&spec.field) {
        return Err(shard_failure(first_index, no_mapping()));
    }
    let params = CompletionLookupParams {
        prefix: clause.prefix.as_deref(),
        regex: clause.regex.as_deref(),
        text: clause.text.as_deref().or(request_text),
    };
    let mut lists = Vec::new();
    let mut labels = Vec::new();
    let mut failures: Vec<(String, QuorixError)> = Vec::new();
    for (label, members) in &groups {
        let outcome = match completion_field(label, &spec.field) {
            CompletionFieldLookup::Unmapped => Err(no_mapping()),
            CompletionFieldLookup::NotCompletion => Err(QuorixError::IllegalArgument {
                reason: format!("Field [{}] is not a completion suggest field", spec.field),
            }),
            CompletionFieldLookup::Completion(info) => completion_lookup::lookup_index(
                spec, &info, &params, segments, members, analyzers, sec,
            ),
        };
        match outcome {
            Ok(hits) => {
                lists.push(hits);
                labels.push((*label).to_owned());
            }
            Err(error) => failures.push(((*label).to_owned(), error)),
        }
    }
    if lists.is_empty()
        && let Some((label, error)) = failures.first()
    {
        if failures.len() > 1 {
            return Err(QuorixError::SearchPhase {
                phase: "query".to_owned(),
                reason: quorix_common::error::ALL_SHARDS_FAILED.to_owned(),
                failures: failures
                    .iter()
                    .map(|(index, cause)| quorix_common::ShardSearchFailure {
                        index: index.clone(),
                        index_uuid: None,
                        shard: 0,
                        node: None,
                        cause: Box::new(cause.clone()),
                    })
                    .collect(),
            });
        }
        return Err(shard_failure(label, error.clone()));
    }
    let merged: Vec<(usize, LookupHit)> = if lists.len() == 1 {
        lists
            .pop()
            .unwrap_or_default()
            .into_iter()
            .map(|hit| (0, hit))
            .collect()
    } else {
        completion_lookup::merge_lookups(lists, spec.size, spec.skip_duplicates)
    };
    let ids = completion_lookup::resolve_ids(&merged, segments, sec);
    let options = merged
        .into_iter()
        .map(|(list, hit)| SuggestOption {
            id: ids.get(&(hit.segment, hit.doc)).cloned(),
            index: labels.get(list).cloned(),
            text: hit.text,
            score: hit.score,
            freq: None,
            collate_match: None,
            highlighted: None,
            payload: None,
            contexts: (!hit.contexts.is_empty()).then_some(hit.contexts),
        })
        .collect();
    Ok((
        SuggestResultEntry {
            text: text.to_owned(),
            offset: 0,
            length: text.encode_utf16().count(),
            options,
        },
        failures,
    ))
}
