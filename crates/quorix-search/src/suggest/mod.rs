//! OpenSearch 3.10.1 Suggesters (`completion`, `context`, `term`, `phrase`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) and zero DOM JSON
//! parsing (`sonic_rs::from_slice` / `serde::Deserialize` directly into typed structs).

pub mod completion;
mod completion_fast;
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
    /// Phrase suggester cutoffs keyed by suggester name, used when merging across nodes.
    #[serde(skip)]
    pub phrase_cutoffs: BTreeMap<String, f64>,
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
        phrase_cutoffs: BTreeMap::new(),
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
    let mut phrase_cutoffs = BTreeMap::new();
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
            let (entry, cutoff) = execute_phrase_clause(
                text,
                spec,
                segments,
                segment_indices,
                analyzers,
                sec,
                field_analyzer,
            )?;
            phrase_cutoffs.insert(name.clone(), cutoff);
            vec![entry]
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
        phrase_cutoffs,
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
) -> QuorixResult<(SuggestResultEntry, f64)> {
    let groups = by_index(segments, segment_indices);
    let mut outcomes = Vec::with_capacity(groups.len());
    for (label, group) in &groups {
        outcomes.push(
            phrase::run_phrase_index(text, spec, group, analyzers, sec, field_analyzer)
                .map_err(|e| shard_failure(label, e))?,
        );
    }
    let cutoff = outcomes
        .iter()
        .map(|o| o.cutoff)
        .fold(f64::from_bits(1), f64::max);
    Ok((phrase::reduce_phrase(outcomes, spec.size), cutoff))
}

/// Merges suggest responses produced by separate nodes in the same order each suggester uses
/// across indices.
#[must_use]
pub fn merge_suggest_responses(
    request: &SuggestRequest,
    responses: Vec<SuggestResponse>,
) -> SuggestResponse {
    type ClausePart = (Vec<SuggestResultEntry>, Option<f64>);
    let mut merged = SuggestResponse::default();
    let mut per_clause: BTreeMap<String, Vec<ClausePart>> = BTreeMap::new();
    for response in responses {
        merged.shard_failures.extend(response.shard_failures);
        for (name, entries) in response.suggest {
            let cutoff = response.phrase_cutoffs.get(&name).copied();
            per_clause.entry(name).or_default().push((entries, cutoff));
        }
    }
    merged.shard_failures.dedup();
    for (name, clause) in &request.suggest {
        let Some(parts) = per_clause.remove(name) else {
            continue;
        };
        let entries = if let Some(ref spec) = clause.term {
            let lists = parts.into_iter().map(|(entries, _)| entries).collect();
            term::reduce_term(lists, spec)
        } else if let Some(ref spec) = clause.phrase {
            let outcomes: Vec<phrase::PhraseOutcome> = parts
                .into_iter()
                .flat_map(|(entries, cutoff)| {
                    let cutoff = cutoff.unwrap_or(0.0);
                    entries
                        .into_iter()
                        .map(move |entry| phrase::PhraseOutcome { entry, cutoff })
                })
                .collect();
            if outcomes.is_empty() {
                Vec::new()
            } else {
                vec![phrase::reduce_phrase(outcomes, spec.size)]
            }
        } else if let Some(ref spec) = clause.completion {
            vec![merge_completion_entries(
                parts.into_iter().flat_map(|(entries, _)| entries).collect(),
                spec.size,
                spec.skip_duplicates,
            )]
        } else {
            parts
                .into_iter()
                .next()
                .map(|(entries, _)| entries)
                .unwrap_or_default()
        };
        merged.suggest.insert(name.clone(), entries);
    }
    merged
}

fn merge_completion_entries(
    mut entries: Vec<SuggestResultEntry>,
    size: usize,
    skip_duplicates: bool,
) -> SuggestResultEntry {
    if entries.is_empty() {
        return SuggestResultEntry {
            text: String::new(),
            offset: 0,
            length: 0,
            options: Vec::new(),
        };
    }
    let mut leader = entries.remove(0);
    let mut lists: Vec<std::vec::IntoIter<SuggestOption>> =
        std::iter::once(std::mem::take(&mut leader.options))
            .chain(entries.into_iter().map(|e| e.options))
            .map(Vec::into_iter)
            .collect();
    let mut current: Vec<Option<SuggestOption>> = lists.iter_mut().map(Iterator::next).collect();
    let mut options = Vec::new();
    let mut seen = std::collections::HashSet::new();
    loop {
        let mut best: Option<usize> = None;
        for (i, option) in current.iter().enumerate() {
            let Some(option) = option else { continue };
            let better = best.is_none_or(|b| {
                let other = current[b].as_ref().expect("best option exists");
                option
                    .score
                    .total_cmp(&other.score)
                    .reverse()
                    .then_with(|| option.text.as_bytes().cmp(other.text.as_bytes()))
                    == std::cmp::Ordering::Less
            });
            if better {
                best = Some(i);
            }
        }
        let Some(at) = best else { break };
        let option = current[at].take().expect("best option exists");
        current[at] = lists[at].next();
        if skip_duplicates && !seen.insert(option.text.clone()) {
            continue;
        }
        options.push(option);
        if options.len() >= size {
            break;
        }
    }
    leader.options = options;
    leader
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

#[cfg(test)]
mod tests {
    use super::*;

    fn option(
        text: &str,
        score: f32,
        freq: Option<u64>,
        collate_match: Option<bool>,
    ) -> SuggestOption {
        SuggestOption {
            text: text.to_owned(),
            score,
            freq,
            collate_match,
            highlighted: None,
            id: None,
            index: None,
            payload: None,
            contexts: None,
        }
    }

    #[test]
    fn merge_suggest_responses_combines_term_phrase_and_completion() {
        let mut comp_spec = CompletionSuggestSpec::new("title");
        comp_spec.size = 2;
        comp_spec.skip_duplicates = true;

        let mut phrase_spec = PhraseSuggestSpec::new("title");
        phrase_spec.size = 2;

        let mut term_spec = TermSuggestSpec::new("title");
        term_spec.size = 2;

        let mut suggest = BTreeMap::new();
        suggest.insert(
            "t".to_owned(),
            SuggestClause {
                text: Some("helo".to_owned()),
                prefix: None,
                regex: None,
                completion: None,
                term: Some(term_spec),
                phrase: None,
            },
        );
        suggest.insert(
            "p".to_owned(),
            SuggestClause {
                text: Some("helo world".to_owned()),
                prefix: None,
                regex: None,
                completion: None,
                term: None,
                phrase: Some(phrase_spec),
            },
        );
        suggest.insert(
            "c".to_owned(),
            SuggestClause {
                text: None,
                prefix: Some("ap".to_owned()),
                regex: None,
                completion: Some(comp_spec),
                term: None,
                phrase: None,
            },
        );
        let request = SuggestRequest {
            text: None,
            suggest,
        };

        let mut r1 = SuggestResponse::default();
        r1.suggest.insert(
            "t".to_owned(),
            vec![SuggestResultEntry {
                text: "helo".to_owned(),
                offset: 0,
                length: 4,
                options: vec![option("hello", 0.75, Some(2), None)],
            }],
        );
        r1.suggest.insert(
            "p".to_owned(),
            vec![SuggestResultEntry {
                text: "helo world".to_owned(),
                offset: 0,
                length: 10,
                options: vec![
                    option("hello world", 0.9, None, Some(false)),
                    option("below cutoff", 0.4, None, None),
                ],
            }],
        );
        r1.phrase_cutoffs.insert("p".to_owned(), 0.5);
        r1.suggest.insert(
            "c".to_owned(),
            vec![SuggestResultEntry {
                text: "ap".to_owned(),
                offset: 0,
                length: 2,
                options: vec![
                    option("apple", 5.0, None, None),
                    option("apricot", 3.0, None, None),
                ],
            }],
        );

        let mut r2 = SuggestResponse::default();
        r2.suggest.insert(
            "t".to_owned(),
            vec![SuggestResultEntry {
                text: "helo".to_owned(),
                offset: 0,
                length: 4,
                options: vec![
                    option("hello", 0.8, Some(3), None),
                    option("halo", 0.75, Some(1), None),
                ],
            }],
        );
        r2.suggest.insert(
            "p".to_owned(),
            vec![SuggestResultEntry {
                text: "helo world".to_owned(),
                offset: 0,
                length: 10,
                options: vec![option("hello world", 0.85, None, Some(true))],
            }],
        );
        r2.phrase_cutoffs.insert("p".to_owned(), 0.6);
        r2.suggest.insert(
            "c".to_owned(),
            vec![SuggestResultEntry {
                text: "ap".to_owned(),
                offset: 0,
                length: 2,
                options: vec![
                    option("app", 5.0, None, None),
                    option("apple", 4.0, None, None),
                ],
            }],
        );

        let merged = merge_suggest_responses(&request, vec![r1, r2]);
        let term = &merged.suggest["t"][0].options;
        assert_eq!(term[0].text, "hello");
        assert_eq!(term[0].freq, Some(5));
        assert_eq!(term[0].score, 0.8);

        let phrase = &merged.suggest["p"][0].options;
        assert_eq!(phrase.len(), 1);
        assert_eq!(phrase[0].text, "hello world");
        assert_eq!(phrase[0].score, 0.9);
        assert_eq!(phrase[0].collate_match, Some(true));

        let comp = &merged.suggest["c"][0].options;
        let texts: Vec<&str> = comp.iter().map(|o| o.text.as_str()).collect();
        assert_eq!(texts, ["app", "apple"]);
    }
}
