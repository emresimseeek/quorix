//! Multi-field full-text queries: `multi_match` (all 6 modes), `combined_fields` (Lucene 10
//! BM25F), and `common` terms queries.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones
//! (`.del`), DLS, and FLS are enforced fail-closed at the storage boundary.

use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{FieldId, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{SegmentReader, byte4_to_int, int_to_byte4};

use crate::batch::{Bm25NormLut, MICRO_BATCH_DOCS, ScoreBuffer, SelectionMask};
use crate::bm25::{Bm25Params, OMITTED_NORM_BYTE, ShardFieldStats, compute_avgdl, compute_idf};
use crate::dsl::{
    BoolQuery, CombinedFieldsQuery, CommonTermsQuery, DisMaxQuery, MatchBoolPrefixQuery,
    MatchOperator, MatchPhrasePrefixQuery, MatchPhraseQuery, MatchQuery, MinimumShouldMatch,
    MultiMatchQuery, MultiMatchType, Query, TermQuery, TermValue, ZeroTermsQuery,
    required_text_clauses,
};
use crate::exec::{QueryExecutionStats, ShardStatsView};
use crate::score_fold::TextClauses;

/// Default relative cutoff frequency for `common` terms queries (matches OpenSearch 3.10.1).
pub const DEFAULT_COMMON_CUTOFF_FREQUENCY: f64 = 0.001;

#[cfg(test)]
static TEST_CROSS_FIELDS_RESOLVES: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TEST_COMBINED_FIELDS_RESOLVES: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_multi_field_resolves() {
    TEST_CROSS_FIELDS_RESOLVES.store(0, Ordering::Relaxed);
    TEST_COMBINED_FIELDS_RESOLVES.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_cross_fields_resolves() -> usize {
    TEST_CROSS_FIELDS_RESOLVES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn test_combined_fields_resolves() -> usize {
    TEST_COMBINED_FIELDS_RESOLVES.load(Ordering::Relaxed)
}

pub(crate) struct ResolvedCrossFieldsGroup {
    zero_terms_all: bool,
    required_terms: usize,
    separate_duplicates: bool,
    fields: Vec<Option<FieldId>>,
    tokens: Vec<ResolvedCrossFieldToken>,
}

struct ResolvedCrossFieldToken {
    mult: u32,
    term_handles: Vec<ResolvedCrossFieldTermHandle>,
}

struct ResolvedCrossFieldTermHandle {
    fid: FieldId,
    meta: quorix_index::TermMeta,
    weight: f32,
    inverse_norms: Bm25NormLut,
}

pub(crate) struct ResolvedCrossFieldsPlan {
    groups: Vec<ResolvedCrossFieldsGroup>,
}

pub(crate) struct ResolvedCombinedFieldsPlan {
    no_match: bool,
    zero_terms_all: bool,
    required_terms: usize,
    avgdl: f32,
    field_handles: Vec<(Option<FieldId>, f32)>,
    tokens: Vec<ResolvedCombinedFieldToken>,
}

struct ResolvedCombinedFieldToken {
    weight: f32,
    postings: Vec<(FieldId, quorix_index::TermMeta, f32)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_cross_fields_plan(
    q: &MultiMatchQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    field_stat_cache: &HashMap<String, ShardFieldStats>,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<ResolvedCrossFieldsPlan> {
    #[cfg(test)]
    TEST_CROSS_FIELDS_RESOLVES.fetch_add(1, Ordering::Relaxed);

    let mut fields = expand_fields(&q.fields, &[segment], sec)?;
    if fields.is_empty() {
        return Ok(ResolvedCrossFieldsPlan { groups: Vec::new() });
    }
    for f in &mut fields {
        f.boost *= crate::mapping_boost::boost_of_field(&q.mapping_boosts, &f.name);
    }
    let groups = group_fields_by_analyzer(
        &fields,
        q.analyzer.as_deref(),
        &q.search_analyzers,
        &[segment],
        sec,
    );
    let mut resolved_groups = Vec::with_capacity(groups.len());

    for (analyzer_name, group_fields) in &groups {
        let token_counts = analyze_token_counts(analyzers, analyzer_name, &q.query)?;
        if token_counts.is_empty() {
            if q.zero_terms_query == ZeroTermsQuery::All {
                resolved_groups.push(ResolvedCrossFieldsGroup {
                    zero_terms_all: true,
                    required_terms: 0,
                    separate_duplicates: false,
                    fields: Vec::new(),
                    tokens: Vec::new(),
                });
            }
            continue;
        }
        let total_clauses: usize = token_counts.iter().map(|(_, c)| *c as usize).sum();
        let Some(required) =
            required_text_clauses(q.minimum_should_match.as_ref(), q.operator, total_clauses)
        else {
            continue;
        };
        let required_terms = match q.operator {
            MatchOperator::And => token_counts.len(),
            MatchOperator::Or => required,
        };
        let separate_duplicates = q.operator == MatchOperator::Or && required_terms > 1;
        let reachable = if separate_duplicates {
            total_clauses
        } else {
            token_counts.len()
        };
        if required_terms > reachable {
            continue;
        }
        let field_ids: Vec<Option<FieldId>> = group_fields
            .iter()
            .map(|f| segment.field_id_by_name(&f.name, sec))
            .collect();
        let field_stats_per_field: Vec<ShardFieldStats> = group_fields
            .iter()
            .map(|f| {
                lookup_field_stats(&f.name, segment, sec, field_stat_cache)
                    .unwrap_or_else(|| ShardFieldStats::new(1, 1))
            })
            .collect();
        let field_norm_luts: Vec<Bm25NormLut> = field_stats_per_field
            .iter()
            .map(|fs| {
                let avgdl = compute_avgdl(fs.sum_total_term_freq, fs.doc_count);
                Bm25NormLut::from_params(bm25, avgdl)
            })
            .collect();

        let mut tokens = Vec::with_capacity(token_counts.len());
        let mut group_possible = true;
        for (tok, mult) in &token_counts {
            let stats_pairs: Vec<(u64, ShardFieldStats)> = group_fields
                .iter()
                .zip(field_stats_per_field.iter())
                .map(|(f, fs)| {
                    (
                        lookup_term_df(&f.name, tok.as_bytes(), segment, sec, term_stat_cache),
                        *fs,
                    )
                })
                .collect();
            let blended_dfs = blend_doc_freqs(&stats_pairs);
            if blended_dfs.iter().all(|df| *df == 0) {
                if q.operator == MatchOperator::And {
                    group_possible = false;
                    break;
                }
                continue;
            }
            let mut term_handles = Vec::new();
            for (f_idx, f) in group_fields.iter().enumerate() {
                let Some(fid) = field_ids[f_idx] else {
                    continue;
                };
                let Some(dict) = segment.term_dict(fid, sec) else {
                    continue;
                };
                let Some(meta) = dict.seek_exact(tok.as_bytes())? else {
                    continue;
                };
                let fs = &field_stats_per_field[f_idx];
                let idf = compute_idf(fs.doc_count.max(1), blended_dfs[f_idx]) as f32;
                let weight = (f.boost * q.boost) * idf;
                term_handles.push(ResolvedCrossFieldTermHandle {
                    fid,
                    meta,
                    weight,
                    inverse_norms: field_norm_luts[f_idx],
                });
            }
            if term_handles.is_empty() && q.operator == MatchOperator::And {
                group_possible = false;
                break;
            }
            tokens.push(ResolvedCrossFieldToken {
                mult: *mult,
                term_handles,
            });
        }
        if group_possible {
            resolved_groups.push(ResolvedCrossFieldsGroup {
                zero_terms_all: false,
                required_terms,
                separate_duplicates,
                fields: field_ids,
                tokens,
            });
        }
    }
    Ok(ResolvedCrossFieldsPlan {
        groups: resolved_groups,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cross_fields_window_resolved(
    q: &MultiMatchQuery,
    plan: &ResolvedCrossFieldsPlan,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    out_mask.clear_all();
    if active_mask.is_empty() || plan.groups.is_empty() {
        return Ok(());
    }
    let mut group_max_scores = ScoreBuffer::new();
    let mut group_other_scores = ScoreBuffer::new();
    let mut matched_any_group = SelectionMask::new_empty();
    let use_tb = needs_score && q.tie_breaker != 0.0;
    let end_doc = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);

    for group in &plan.groups {
        if group.zero_terms_all {
            let group_mask = *active_mask;
            if needs_score {
                group_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    let s = 1.0_f32;
                    if !matched_any_group.is_set(idx) {
                        group_max_scores.0[idx] = s;
                    } else if s > group_max_scores.0[idx] {
                        if use_tb {
                            group_other_scores.0[idx] += group_max_scores.0[idx];
                        }
                        group_max_scores.0[idx] = s;
                    } else if use_tb {
                        group_other_scores.0[idx] += s;
                    }
                });
            }
            matched_any_group.or_assign(&group_mask);
            continue;
        }
        let _ = &group.fields;
        let mut term_match_counts = [0_u16; MICRO_BATCH_DOCS];
        let mut group_scores = [0.0_f64; MICRO_BATCH_DOCS];
        let mut group_possible = true;

        for tok in &group.tokens {
            let mult = tok.mult;
            let mut term_max = ScoreBuffer::new();
            let mut term_other = if use_tb {
                vec![0.0_f64; MICRO_BATCH_DOCS]
            } else {
                Vec::new()
            };
            let mut term_matched_any = SelectionMask::new_empty();

            for handle in &tok.term_handles {
                let Some(postings) = segment.postings(handle.fid, sec) else {
                    continue;
                };
                let mut cursor = postings.open_cursor(handle.meta.to_term_posting_meta())?;
                let norms = if needs_score {
                    segment.norms(handle.fid, sec)
                } else {
                    None
                };
                let mut doc = cursor.advance(base_doc);
                while doc < end_doc && doc != quorix_index::NO_MORE_DOCS {
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    let rel = (doc - base_doc) as usize;
                    if active_mask.is_set(rel) {
                        if needs_score {
                            let tf = cursor.freq().max(1) as f32;
                            let dl = norms
                                .and_then(|n| n.get(doc as usize).copied())
                                .unwrap_or(OMITTED_NORM_BYTE);
                            let s = handle.weight
                                - handle.weight / (1.0_f32 + tf * handle.inverse_norms.get(dl));
                            if !term_matched_any.is_set(rel) {
                                term_max.0[rel] = s;
                            } else if s > term_max.0[rel] {
                                if use_tb {
                                    term_other[rel] += f64::from(term_max.0[rel]);
                                }
                                term_max.0[rel] = s;
                            } else if use_tb {
                                term_other[rel] += f64::from(s);
                            }
                        }
                        term_matched_any.set(rel);
                    }
                    doc = cursor.advance(doc.saturating_add(1));
                }
            }

            if term_matched_any.is_empty() && q.operator == MatchOperator::And {
                group_possible = false;
                break;
            }
            let count_step = if group.separate_duplicates {
                u16::try_from(mult).unwrap_or(u16::MAX)
            } else {
                1
            };
            term_matched_any.for_each_active(|rel| {
                let idx = rel as usize;
                term_match_counts[idx] = term_match_counts[idx].saturating_add(count_step);
                if needs_score {
                    let s = if use_tb {
                        (f64::from(term_max.0[idx]) + f64::from(q.tie_breaker) * term_other[idx])
                            as f32
                    } else {
                        term_max.0[idx]
                    };
                    group_scores[idx] += f64::from(if mult > 1 { s * mult as f32 } else { s });
                }
            });
        }

        if !group_possible {
            continue;
        }
        let req_u16 = group.required_terms as u16;
        let mut group_mask = SelectionMask::new_empty();
        active_mask.for_each_active(|rel| {
            let idx = rel as usize;
            if term_match_counts[idx] >= req_u16 {
                group_mask.set(idx);
                if needs_score {
                    let s = group_scores[idx] as f32;
                    if !matched_any_group.is_set(idx) {
                        group_max_scores.0[idx] = s;
                    } else if s > group_max_scores.0[idx] {
                        if use_tb {
                            group_other_scores.0[idx] += group_max_scores.0[idx];
                        }
                        group_max_scores.0[idx] = s;
                    } else if use_tb {
                        group_other_scores.0[idx] += s;
                    }
                }
            }
        });
        matched_any_group.or_assign(&group_mask);
    }

    *out_mask = matched_any_group;
    if needs_score && !out_mask.is_empty() {
        let tb = q.tie_breaker;
        out_mask.for_each_active(|rel| {
            let idx = rel as usize;
            let combined = if use_tb {
                group_max_scores.0[idx] + tb * group_other_scores.0[idx]
            } else {
                group_max_scores.0[idx]
            };
            out_scores.0[idx] += combined;
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_combined_fields_plan(
    q: &CombinedFieldsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    field_stat_cache: &HashMap<String, ShardFieldStats>,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<ResolvedCombinedFieldsPlan> {
    #[cfg(test)]
    TEST_COMBINED_FIELDS_RESOLVES.fetch_add(1, Ordering::Relaxed);

    let fields = expand_fields(&q.fields, &[segment], sec)?;
    if fields.is_empty() {
        return Ok(ResolvedCombinedFieldsPlan {
            no_match: true,
            zero_terms_all: false,
            required_terms: 0,
            avgdl: 1.0,
            field_handles: Vec::new(),
            tokens: Vec::new(),
        });
    }
    let analyzer_name = resolve_field_analyzer(&fields[0].name, None, &[segment], sec);
    let tokens = analyze_unique_tokens(analyzers, &analyzer_name, &q.query)?;
    if tokens.is_empty() {
        return Ok(ResolvedCombinedFieldsPlan {
            no_match: q.zero_terms_query != ZeroTermsQuery::All,
            zero_terms_all: q.zero_terms_query == ZeroTermsQuery::All,
            required_terms: 0,
            avgdl: 1.0,
            field_handles: Vec::new(),
            tokens: Vec::new(),
        });
    }
    let Some(required_terms) =
        required_text_clauses(q.minimum_should_match.as_ref(), q.operator, tokens.len())
    else {
        return Ok(ResolvedCombinedFieldsPlan {
            no_match: true,
            zero_terms_all: false,
            required_terms: 0,
            avgdl: 1.0,
            field_handles: Vec::new(),
            tokens: Vec::new(),
        });
    };

    let mut pseudo_doc_count = 0_u64;
    let mut pseudo_sum_ttf = 0_i64;
    let mut field_handles = Vec::with_capacity(fields.len());
    for f in &fields {
        let weight_f = f.boost;
        if let Some(fs) = lookup_field_stats(&f.name, segment, sec, field_stat_cache)
            && fs.doc_count > 0
        {
            if fs.doc_count > pseudo_doc_count {
                pseudo_doc_count = fs.doc_count;
            }
            pseudo_sum_ttf = (pseudo_sum_ttf as f64
                + f64::from(weight_f) * (fs.sum_total_term_freq as f64))
                as i64;
        }
        let fid = segment.field_id_by_name(&f.name, sec);
        field_handles.push((fid, weight_f));
    }
    if pseudo_doc_count == 0 {
        pseudo_doc_count = 1;
    }
    let avgdl = compute_avgdl(pseudo_sum_ttf, pseudo_doc_count) as f32;

    let mut resolved_tokens = Vec::with_capacity(tokens.len());
    for tok in &tokens {
        let mut combined_df = 0_u64;
        for f in &fields {
            let df = lookup_term_df(&f.name, tok.as_bytes(), segment, sec, term_stat_cache);
            if df > combined_df {
                combined_df = df;
            }
        }
        if combined_df == 0 {
            if q.operator == MatchOperator::And {
                return Ok(ResolvedCombinedFieldsPlan {
                    no_match: true,
                    zero_terms_all: false,
                    required_terms: 0,
                    avgdl,
                    field_handles,
                    tokens: Vec::new(),
                });
            }
            continue;
        }
        let weight =
            q.boost * (compute_idf(pseudo_doc_count, combined_df.min(pseudo_doc_count)) as f32);
        let mut postings = Vec::new();
        for (f_idx, _f) in fields.iter().enumerate() {
            let (fid_opt, weight_f) = field_handles[f_idx];
            let Some(fid) = fid_opt else {
                continue;
            };
            let Some(dict) = segment.term_dict(fid, sec) else {
                continue;
            };
            let Some(meta) = dict.seek_exact(tok.as_bytes())? else {
                continue;
            };
            postings.push((fid, meta, weight_f));
        }
        if postings.is_empty() && q.operator == MatchOperator::And {
            return Ok(ResolvedCombinedFieldsPlan {
                no_match: true,
                zero_terms_all: false,
                required_terms: 0,
                avgdl,
                field_handles,
                tokens: Vec::new(),
            });
        }
        resolved_tokens.push(ResolvedCombinedFieldToken { weight, postings });
    }
    Ok(ResolvedCombinedFieldsPlan {
        no_match: false,
        zero_terms_all: false,
        required_terms,
        avgdl,
        field_handles,
        tokens: resolved_tokens,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_combined_fields_window_resolved(
    q: &CombinedFieldsQuery,
    plan: &ResolvedCombinedFieldsPlan,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    bm25: Bm25Params,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    out_mask.clear_all();
    if active_mask.is_empty() || plan.no_match {
        return Ok(());
    }
    if plan.zero_terms_all {
        *out_mask = *active_mask;
        if needs_score && q.boost != 0.0 {
            out_scores.add_assign_const_masked(out_mask, q.boost);
        }
        return Ok(());
    }

    let mut pseudo_dl = [0.0_f32; MICRO_BATCH_DOCS];
    if needs_score {
        let norms_per_field: Vec<_> = plan
            .field_handles
            .iter()
            .map(|&(fid, weight_f)| (fid.and_then(|id| segment.norms(id, sec)), weight_f))
            .collect();
        active_mask.for_each_active(|rel| {
            let doc = base_doc + u32::from(rel);
            let mut norm_value = 0.0_f32;
            for &(norms, weight_f) in &norms_per_field {
                if let Some(n) = norms
                    && let Some(&norm_byte) = n.get(doc as usize)
                {
                    norm_value += weight_f * (byte4_to_int(norm_byte) as f32);
                }
            }
            let combined_byte = if norm_value == 0.0 {
                OMITTED_NORM_BYTE
            } else {
                int_to_byte4((norm_value + 0.5_f32).floor().min(i32::MAX as f32) as u32)
            };
            pseudo_dl[rel as usize] = byte4_to_int(combined_byte) as f32;
        });
    }

    let k1 = bm25.k1;
    let b = bm25.b;
    let one_minus_b = 1.0_f32 - b;
    let avgdl = plan.avgdl;
    let mut term_match_counts = [0_u16; MICRO_BATCH_DOCS];
    let mut local_scores = [0.0_f64; MICRO_BATCH_DOCS];
    let end_doc = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);

    for tok in &plan.tokens {
        let mut pseudo_tf = [0.0_f32; MICRO_BATCH_DOCS];
        let mut term_matched = SelectionMask::new_empty();
        for &(fid, meta, weight_f) in &tok.postings {
            let Some(postings) = segment.postings(fid, sec) else {
                continue;
            };
            let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
            let mut doc = cursor.advance(base_doc);
            while doc < end_doc && doc != quorix_index::NO_MORE_DOCS {
                stats.visited_postings = stats.visited_postings.saturating_add(1);
                let rel = (doc - base_doc) as usize;
                if active_mask.is_set(rel) {
                    if needs_score {
                        let tf = cursor.freq().max(1) as f32;
                        pseudo_tf[rel] += tf * weight_f;
                    }
                    term_matched.set(rel);
                }
                doc = cursor.advance(doc.saturating_add(1));
            }
        }
        if term_matched.is_empty() && q.operator == MatchOperator::And {
            return Ok(());
        }
        term_matched.for_each_active(|rel| {
            let idx = rel as usize;
            term_match_counts[idx] = term_match_counts[idx].saturating_add(1);
            if needs_score {
                let freq = pseudo_tf[idx];
                let dl = pseudo_dl[idx];
                let inverse_norm = 1.0_f32 / (k1 * (one_minus_b + b * dl / avgdl));
                let s = tok.weight - tok.weight / (1.0_f32 + freq * inverse_norm);
                local_scores[idx] += f64::from(s);
            }
        });
    }

    let req_u16 = plan.required_terms as u16;
    active_mask.for_each_active(|rel| {
        let idx = rel as usize;
        if term_match_counts[idx] >= req_u16 {
            out_mask.set(idx);
            if needs_score {
                out_scores.0[idx] += local_scores[idx] as f32;
            }
        }
    });
    Ok(())
}

/// Maximum consecutive missing `FieldId` slots tolerated when probing `SegmentReader::field_info`
/// (ensures FLS-denied gaps do not terminate field enumeration prematurely).
const MAX_CONSECUTIVE_FIELD_MISSES: u32 = 128;

/// Hard upper bound on `FieldId` probing during wildcard/empty field expansion.
const MAX_FIELD_ID_SCAN: u32 = 4_096;

/// Parsed `"field_pattern^boost"` specification from `multi_match.fields` or
/// `combined_fields.fields`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedFieldSpec {
    /// Field name or `*`-wildcard pattern.
    pub pattern: String,
    /// Per-field boost multiplier (default `1.0`, finite and `>= 0.0`).
    pub boost: f32,
}

/// Concrete resolved field name and effective boost after wildcard expansion and FLS filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedField {
    /// Concrete field name present in at least one searched segment and permitted by FLS.
    pub name: String,
    /// Effective boost multiplier (max boost when a field matches multiple specs).
    pub boost: f32,
}

/// Parses `"field_pattern^boost"` into a [`ParsedFieldSpec`].
///
/// - No `'^'` defaults boost to `1.0`.
/// - Splits on the last `'^'`.
/// - Rejects empty patterns, empty boosts, negative boosts, `NaN`/`Infinity`, and unparseable
///   boosts with [`QuorixError::Parsing`].
pub fn parse_field_boost_spec(spec: &str) -> QuorixResult<ParsedFieldSpec> {
    if spec.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "field specification must not be empty".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let Some((pattern, boost_str)) = spec.rsplit_once('^') else {
        return Ok(ParsedFieldSpec {
            pattern: spec.to_owned(),
            boost: 1.0,
        });
    };
    if pattern.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!("field pattern in [{spec}] must not be empty"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if boost_str.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!("field boost in [{spec}] must not be empty"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let boost = boost_str.parse::<f32>().map_err(|_| QuorixError::Parsing {
        reason: format!("invalid field boost [{boost_str}] in [{spec}]"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    if !boost.is_finite() || boost < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid field boost [{boost}] in [{spec}]: must be a non-negative finite number"
            ),
        });
    }
    Ok(ParsedFieldSpec {
        pattern: pattern.to_owned(),
        boost,
    })
}

/// Matches a glob pattern where `*` matches zero or more bytes.
///
/// Mirrors `quorix_common::security::wildcard_match` (which is `pub(crate)`): because ASCII `*`
/// (`0x2A`) never appears inside multi-byte UTF-8 sequences, byte-wise matching is UTF-8 safe,
/// O(1)-space, zero-allocation, and immune to exponential ReDoS backtracking.
#[must_use]
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0_usize;

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }

    pi == pat.len()
}

/// Enumerates all FLS-permitted fields present across `segments` using
/// [`SegmentReader::field_info`], deduplicated by name in deterministic discovery order.
fn list_permitted_fields(
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Vec<(String, String, bool)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, String, bool)> = Vec::new();
    for seg in segments {
        let mut misses = 0_u32;
        for id in 0..MAX_FIELD_ID_SCAN {
            if let Some(info) = seg.field_info(FieldId::new(id), sec) {
                misses = 0;
                // Internal fields (routing, nested path, root marker) are never searched by name
                // patterns or by the default field list.
                if info.name.starts_with("_quorix_") {
                    continue;
                }
                if seen.insert(info.name.clone()) {
                    out.push((info.name.clone(), info.field_type.clone(), info.indexed));
                }
            } else {
                misses += 1;
                if misses >= MAX_CONSECUTIVE_FIELD_MISSES {
                    break;
                }
            }
        }
    }
    out
}

/// Returns `true` if a field type is eligible for default empty-`fields` expansion.
#[inline]
fn is_searchable_text_or_keyword(field_type: &str, indexed: bool) -> bool {
    indexed && matches!(field_type, "text" | "keyword" | "match_only_text" | "")
}

/// Expands field specifications (supporting `^boost`, `*` wildcards, and empty -> all searchable
/// text/keyword fields) against `segments`, strictly gated by `sec` (FLS).
///
/// Unmatched wildcards and FLS-denied fields are ignored gracefully. When a field matches multiple
/// specs (e.g. `["title^3", "tit*^1"]`), the maximum boost is retained.
pub fn expand_fields(
    specs: &[String],
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Vec<ResolvedField>> {
    let mut order: Vec<String> = Vec::new();
    let mut boosts: HashMap<String, f32> = HashMap::new();

    let mut insert_field = |name: String, boost: f32| {
        if let Some(existing) = boosts.get_mut(&name) {
            if boost > *existing {
                *existing = boost;
            }
        } else {
            boosts.insert(name.clone(), boost);
            order.push(name);
        }
    };

    if specs.is_empty() {
        for (name, field_type, indexed) in list_permitted_fields(segments, sec) {
            if is_searchable_text_or_keyword(&field_type, indexed) {
                insert_field(name, 1.0);
            }
        }
        return Ok(order
            .into_iter()
            .map(|name| ResolvedField {
                boost: boosts[&name],
                name,
            })
            .collect());
    }

    // Lazily enumerate permitted fields only if at least one spec contains `*`.
    let mut cached_fields: Option<Vec<String>> = None;

    for raw_spec in specs {
        let parsed = parse_field_boost_spec(raw_spec)?;
        if parsed.pattern.contains('*') {
            let names = cached_fields.get_or_insert_with(|| {
                list_permitted_fields(segments, sec)
                    .into_iter()
                    .map(|(n, _, _)| n)
                    .collect()
            });
            for name in names.iter() {
                if wildcard_match(&parsed.pattern, name) {
                    insert_field(name.clone(), parsed.boost);
                }
            }
        } else {
            // `_id` and `_index` are present on every document even without a field entry.
            let present = matches!(parsed.pattern.as_str(), "_id" | "_index")
                || segments
                    .iter()
                    .any(|seg| seg.field_id_by_name(&parsed.pattern, sec).is_some());
            if present {
                insert_field(parsed.pattern, parsed.boost);
            }
        }
    }

    Ok(order
        .into_iter()
        .map(|name| ResolvedField {
            boost: boosts[&name],
            name,
        })
        .collect())
}

/// Resolves the effective analyzer name for `field` across `segments` (with optional override).
#[must_use]
pub fn resolve_field_analyzer(
    field: &str,
    override_analyzer: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> String {
    if let Some(name) = override_analyzer {
        return name.to_owned();
    }
    for seg in segments {
        if let Some(fid) = seg.field_id_by_name(field, sec)
            && let Some(info) = seg.field_info(fid, sec)
        {
            if let Some(name) = &info.analyzer {
                return name.clone();
            }
            // A keyword field keeps its whole value as one term.
            if matches!(info.field_type.as_str(), "keyword" | "constant_keyword") {
                return "keyword".to_owned();
            }
        }
    }
    "standard".to_owned()
}

/// Analyzes `text` with `analyzer_name` and returns unique tokens preserving first-seen order.
pub fn analyze_unique_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<String>> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    while let Some(tok) = stream.next_token() {
        if seen.insert(tok.text.to_owned()) {
            out.push(tok.text.to_owned());
        }
    }
    Ok(out)
}

/// Like [`analyze_unique_tokens`], but also returns how often each distinct token occurs in
/// `text`. Repeated terms are clauses of their own in Lucene's `BooleanQuery`.
pub fn analyze_token_counts(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<(String, u32)>> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut out: Vec<(String, u32)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    while let Some(tok) = stream.next_token() {
        if let Some(&i) = index.get(tok.text) {
            out[i].1 = out[i].1.saturating_add(1);
        } else {
            index.insert(tok.text.to_owned(), out.len());
            out.push((tok.text.to_owned(), 1));
        }
    }
    Ok(out)
}

/// Rewrites the 5 rewriteable `multi_match` modes (`best_fields`, `most_fields`, `phrase`,
/// `phrase_prefix`, `bool_prefix`) into standard compound/leaf [`Query`] nodes.
///
/// For [`MultiMatchType::CrossFields`], returns `None` so execution dispatches directly to the
/// Lucene `BlendedTermQuery` evaluator.
/// Whether fields that cannot take the text are skipped: as requested, by default when all fields
/// are searched.
fn is_lenient(q: &MultiMatchQuery) -> bool {
    q.lenient
        .unwrap_or_else(|| q.fields.is_empty() || q.fields.iter().any(|field| field == "*"))
}

/// Rejects a `multi_match` whose text cannot be parsed as a number for a numeric field among
/// its explicit or pattern fields. The match-all pattern (and an empty field list) is lenient and
/// skips such fields, like OpenSearch.
pub fn check_numeric_fields_accept_text(
    q: &MultiMatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    // Fuzzy terms are rejected by every field that has no text, whatever the text is.
    if is_lenient(q) || q.fuzzy.is_some() {
        return Ok(());
    }
    let text = q.query.trim();
    if text.parse::<f64>().is_ok() {
        return Ok(());
    }
    for field in expand_fields(&q.fields, segments, sec)? {
        let numeric = segments.iter().find_map(|segment| {
            let fid = segment.field_id_by_name(&field.name, sec)?;
            segment.field_info(fid, sec).map(|info| {
                matches!(
                    info.field_type.as_str(),
                    "long"
                        | "integer"
                        | "short"
                        | "byte"
                        | "float"
                        | "double"
                        | "half_float"
                        | "scaled_float"
                        | "unsigned_long"
                        | "token_count"
                )
            })
        });
        if numeric == Some(true) {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: format!("For input string: \"{}\"", q.query),
                },
            ));
        }
    }
    Ok(())
}

pub fn rewrite_multi_match(
    q: &MultiMatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Option<Query>> {
    rewrite_multi_match_leaves(q, segments, sec)?
        .map(|rewritten| crate::mapping_boost::apply_mapping_boosts(rewritten, &q.mapping_boosts))
        .map(|rewritten| {
            crate::scaled::encode_scaled_leaves(rewritten, segments, sec, is_lenient(q))
        })
        .transpose()
}

/// Takes the fields without text out of a `cross_fields` query. OpenSearch groups the fields by
/// analyzer, and a field that is no text keeps the whole input as one term and scores it by
/// itself. `None` when every field is text, or when the request names one analyzer for all.
fn split_cross_fields(
    q: &MultiMatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Option<Query>> {
    if q.analyzer.is_some() {
        return Ok(None);
    }
    let (text, other): (Vec<_>, Vec<_>) = expand_fields(&q.fields, segments, sec)?
        .into_iter()
        .partition(|f| holds_text(&f.name, segments, sec));
    if other.is_empty() {
        return Ok(None);
    }
    let mut queries: Vec<Query> =
        group_fields_by_analyzer(&text, None, &q.search_analyzers, segments, sec)
            .into_iter()
            .map(|(_, group)| {
                Query::MultiMatch(MultiMatchQuery {
                    fields: group
                        .iter()
                        .map(|f| format!("{}^{}", f.name, f.boost))
                        .collect(),
                    boost: 1.0,
                    ..q.clone()
                })
            })
            .collect();
    // A normalizer is an analyzer of its own.
    for (_, group) in group_fields_by_analyzer(&other, None, &[], segments, sec) {
        let mut leaves: Vec<Query> = group
            .into_iter()
            .map(|f| {
                Query::Match(MatchQuery {
                    fuzzy: None,
                    lenient: is_lenient(q),
                    field: f.name,
                    query: q.query.clone(),
                    operator: q.operator,
                    minimum_should_match: None,
                    analyzer: None,
                    zero_terms_query: q.zero_terms_query,
                    boost: f.boost,
                    auto_generate_synonyms_phrase_query: true,
                })
            })
            .collect();
        queries.push(if leaves.len() == 1 {
            leaves.remove(0)
        } else {
            // The clauses that cannot be blended all add their score.
            Query::DisMax(DisMaxQuery {
                queries: leaves,
                tie_breaker: 1.0,
                boost: 1.0,
            })
        });
    }
    Ok(Some(Query::DisMax(DisMaxQuery {
        queries,
        tie_breaker: q.tie_breaker,
        boost: q.boost,
    })))
}

/// Whether `field` is analyzed text; a field that no segment knows counts as text.
fn holds_text(field: &str, segments: &[&dyn SegmentReader], sec: &SecurityContext) -> bool {
    if matches!(field, "_id" | "_index" | "_routing" | "_quorix_routing") {
        return false;
    }
    segments
        .iter()
        .find_map(|segment| segment.field_info(segment.field_id_by_name(field, sec)?, sec))
        .is_none_or(|info| {
            matches!(
                info.field_type.as_str(),
                "text" | "match_only_text" | "search_as_you_type"
            )
        })
}

fn search_analyzer_of<'a>(q: &'a MultiMatchQuery, field: &str) -> Option<&'a str> {
    q.search_analyzers
        .iter()
        .find(|(name, _)| name == field)
        .map(|(_, sa)| sa.as_str())
}

fn effective_field_analyzer(q: &MultiMatchQuery, field: &str) -> Option<String> {
    q.analyzer
        .clone()
        .or_else(|| search_analyzer_of(q, field).map(str::to_owned))
}

fn rewrite_multi_match_leaves(
    q: &MultiMatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Option<Query>> {
    if q.query_type == MultiMatchType::CrossFields {
        return split_cross_fields(q, segments, sec);
    }

    let fields = expand_fields(&q.fields, segments, sec)?;
    if fields.is_empty() {
        return Ok(Some(Query::match_none()));
    }

    let lenient = is_lenient(q);
    let rewritten = match q.query_type {
        MultiMatchType::BestFields => {
            let queries = fields
                .into_iter()
                .map(|f| {
                    let analyzer = effective_field_analyzer(q, &f.name);
                    Query::Match(MatchQuery {
                        fuzzy: q.fuzzy.clone(),
                        lenient,
                        field: f.name,
                        query: q.query.clone(),
                        operator: q.operator,
                        minimum_should_match: q.minimum_should_match.clone(),
                        analyzer,
                        zero_terms_query: q.zero_terms_query,
                        boost: f.boost,
                        auto_generate_synonyms_phrase_query: true,
                    })
                })
                .collect();
            Query::DisMax(DisMaxQuery {
                queries,
                tie_breaker: q.tie_breaker,
                boost: q.boost,
            })
        }
        MultiMatchType::MostFields => {
            let should = fields
                .into_iter()
                .map(|f| {
                    let analyzer = effective_field_analyzer(q, &f.name);
                    Query::Match(MatchQuery {
                        fuzzy: q.fuzzy.clone(),
                        lenient,
                        field: f.name,
                        query: q.query.clone(),
                        operator: q.operator,
                        minimum_should_match: q.minimum_should_match.clone(),
                        analyzer,
                        zero_terms_query: q.zero_terms_query,
                        boost: f.boost,
                        auto_generate_synonyms_phrase_query: true,
                    })
                })
                .collect();
            if (q.tie_breaker - 1.0).abs() > f32::EPSILON {
                Query::DisMax(DisMaxQuery {
                    queries: should,
                    tie_breaker: q.tie_breaker,
                    boost: q.boost,
                })
            } else {
                Query::Bool(BoolQuery {
                    should,
                    boost: q.boost,
                    ..BoolQuery::default()
                })
            }
        }
        MultiMatchType::Phrase => {
            let queries = fields
                .into_iter()
                .map(|f| {
                    let analyzer = effective_field_analyzer(q, &f.name);
                    Query::MatchPhrase(MatchPhraseQuery {
                        field: f.name,
                        query: q.query.clone(),
                        slop: q.slop,
                        analyzer,
                        zero_terms_query: q.zero_terms_query,
                        boost: f.boost,
                    })
                })
                .collect();
            Query::DisMax(DisMaxQuery {
                queries,
                tie_breaker: q.tie_breaker,
                boost: q.boost,
            })
        }
        MultiMatchType::PhrasePrefix => {
            let queries = fields
                .into_iter()
                .map(|f| {
                    let analyzer = effective_field_analyzer(q, &f.name);
                    Query::MatchPhrasePrefix(MatchPhrasePrefixQuery {
                        field: f.name,
                        query: q.query.clone(),
                        slop: q.slop,
                        max_expansions: q.max_expansions,
                        analyzer,
                        zero_terms_query: q.zero_terms_query,
                        boost: f.boost,
                    })
                })
                .collect();
            Query::DisMax(DisMaxQuery {
                queries,
                tie_breaker: q.tie_breaker,
                boost: q.boost,
            })
        }
        MultiMatchType::BoolPrefix => {
            let should = fields
                .into_iter()
                .map(|f| {
                    let analyzer = effective_field_analyzer(q, &f.name);
                    if f.name.ends_with(quorix_index::INDEX_PREFIX_SUFFIX) {
                        // OpenSearch runs bool_prefix on `._index_prefix` as plain BM25 term queries.
                        Query::Match(MatchQuery {
                            field: f.name,
                            query: q.query.clone(),
                            operator: q.operator,
                            minimum_should_match: q.minimum_should_match.clone(),
                            analyzer,
                            zero_terms_query: ZeroTermsQuery::None,
                            fuzzy: q.fuzzy.clone(),
                            lenient,
                            boost: f.boost,
                            auto_generate_synonyms_phrase_query: true,
                        })
                    } else {
                        Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                            lenient,
                            field: f.name,
                            query: q.query.clone(),
                            operator: q.operator,
                            minimum_should_match: q.minimum_should_match.clone(),
                            analyzer,
                            fuzzy: q.fuzzy.clone(),
                            boost: f.boost,
                            mapping_boost: 1.0,
                        })
                    }
                })
                .collect();
            if (q.tie_breaker - 1.0).abs() > f32::EPSILON {
                Query::DisMax(DisMaxQuery {
                    queries: should,
                    tie_breaker: q.tie_breaker,
                    boost: q.boost,
                })
            } else {
                Query::Bool(BoolQuery {
                    should,
                    minimum_should_match: Some(crate::dsl::MinimumShouldMatch::integer(1)),
                    boost: q.boost,
                    ..BoolQuery::default()
                })
            }
        }
        MultiMatchType::CrossFields => unreachable!("handled above"),
    };
    Ok(Some(rewritten))
}

/// Rewrites a `common` terms query into an exact [`BoolQuery`] / [`TermQuery`] plan after
/// partitioning analyzed tokens into low-frequency (`df <= cutoff`) and high-frequency
/// (`df > cutoff`) sets using shard-level statistics.
pub fn rewrite_common_terms(
    q: &CommonTermsQuery,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let field_present = segments
        .iter()
        .any(|seg| seg.field_id_by_name(&q.field, sec).is_some());
    if !field_present {
        return Ok(Query::match_none());
    }

    let analyzer_name = resolve_field_analyzer(&q.field, q.analyzer.as_deref(), segments, sec);
    if q.group_stacked && has_stacked_tokens(analyzers, &analyzer_name, &q.query)? {
        return Ok(Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: q.field.clone(),
            query: q.query.clone(),
            operator: q.low_freq_operator,
            minimum_should_match: q
                .minimum_should_match
                .as_ref()
                .and_then(|m| m.low_freq.clone()),
            analyzer: q.analyzer.clone(),
            zero_terms_query: ZeroTermsQuery::None,
            boost: q.boost,
            auto_generate_synonyms_phrase_query: true,
        }));
    }
    let counts = analyze_token_counts(analyzers, &analyzer_name, &q.query)?;
    if counts.is_empty() {
        return Ok(Query::match_none());
    }

    // Every analyzed token is a clause of its own, repeated ones included.
    if counts
        .iter()
        .map(|(_, times)| u64::from(*times))
        .sum::<u64>()
        > 1_024
    {
        return Err(QuorixError::IllegalArgument {
            reason: "too_many_clauses: maxClauseCount is set to 1024".to_owned(),
        });
    }
    if let [(tok, 1)] = counts.as_slice() {
        return Ok(Query::Term(TermQuery {
            doc_freq: None,
            field: q.field.clone(),
            value: TermValue::String(tok.clone()),
            boost: q.boost,
        }));
    }

    // A term is frequent when its document frequency exceeds the cutoff; a relative cutoff is a
    // share of all documents of the shard, deleted ones included. Absent terms count as rare.
    let field_stats = shard_stats.field_stats(&q.field);
    let max_doc = shard_stats.max_doc().max(field_stats.doc_count).max(1);
    let cutoff = q.cutoff_frequency as f32;
    let limit = if cutoff >= 1.0 {
        f64::from(cutoff)
    } else {
        f64::from((cutoff * max_doc as f32).ceil())
    };

    let mut low_freq: Vec<String> = Vec::new();
    let mut high_freq: Vec<String> = Vec::new();
    for (tok, times) in counts {
        let df = shard_stats.term_doc_freq_exact(&q.field, tok.as_bytes())?;
        let group = if df > 0 && df as f64 > limit {
            &mut high_freq
        } else {
            &mut low_freq
        };
        for _ in 0..times {
            group.push(tok.clone());
        }
    }

    let low_msm = q
        .minimum_should_match
        .as_ref()
        .and_then(|m| m.low_freq.clone());
    let high_msm = q
        .minimum_should_match
        .as_ref()
        .and_then(|m| m.high_freq.clone());

    match (low_freq.is_empty(), high_freq.is_empty()) {
        (true, true) => Ok(Query::match_none()),
        (false, true) => Ok(build_common_group(
            &q.field,
            low_freq,
            q.low_freq_operator,
            low_msm,
            q.boost,
        )),
        (true, false) => {
            // Without rare terms the frequent ones must all match, unless a minimum is given.
            let required = high_msm
                .as_ref()
                .is_some_and(|m| m.resolve(high_freq.len()) > 0);
            let operator = if required {
                q.high_freq_operator
            } else {
                MatchOperator::And
            };
            Ok(build_common_group(
                &q.field, high_freq, operator, high_msm, q.boost,
            ))
        }
        (false, false) => {
            let low_q = build_common_group(&q.field, low_freq, q.low_freq_operator, low_msm, 1.0);
            let high_q =
                build_common_group(&q.field, high_freq, q.high_freq_operator, high_msm, 1.0);
            Ok(Query::Bool(BoolQuery {
                must: vec![low_q],
                should: vec![high_q],
                boost: q.boost,
                ..BoolQuery::default()
            }))
        }
    }
}

/// Whether analyzing `text` stacks tokens on one position.
fn has_stacked_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<bool> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut first = true;
    while let Some(tok) = stream.next_token() {
        if !first && tok.pos_inc == 0 {
            return Ok(true);
        }
        first = false;
    }
    Ok(false)
}

fn build_common_group(
    field: &str,
    tokens: Vec<String>,
    operator: MatchOperator,
    msm: Option<MinimumShouldMatch>,
    boost: f32,
) -> Query {
    let clauses: Vec<Query> = tokens
        .into_iter()
        .map(|tok| {
            Query::Term(TermQuery {
                doc_freq: None,
                field: field.to_owned(),
                value: TermValue::String(tok),
                boost: 1.0,
            })
        })
        .collect();
    match operator {
        MatchOperator::And => Query::Bool(BoolQuery {
            must: clauses,
            boost,
            ..BoolQuery::default()
        }),
        MatchOperator::Or => Query::Bool(BoolQuery {
            should: clauses,
            minimum_should_match: msm,
            boost,
            ..BoolQuery::default()
        }),
    }
}

/// Collects shard-level field and term BM25 statistics required for `cross_fields` and
/// `combined_fields` queries into the shared caches.
#[allow(clippy::too_many_arguments)]
pub fn collect_multi_field_stats(
    fields: &[ResolvedField],
    query_text: &str,
    override_analyzer: Option<&str>,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    field_stat_cache: &mut HashMap<String, ShardFieldStats>,
    term_stat_cache: &mut HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<()> {
    for f in fields {
        let fs = shard_stats.field_stats(&f.name);
        field_stat_cache.entry(f.name.clone()).or_insert(fs);
        let analyzer_name = resolve_field_analyzer(&f.name, override_analyzer, segments, sec);
        let tokens = analyze_unique_tokens(analyzers, &analyzer_name, query_text)?;
        for tok in tokens {
            let key = (f.name.clone(), tok.as_bytes().to_vec());
            if let std::collections::hash_map::Entry::Vacant(e) = term_stat_cache.entry(key) {
                let df = shard_stats
                    .term_doc_freq_exact(&f.name, tok.as_bytes())?
                    .min(fs.doc_count);
                e.insert((fs, df));
            }
        }
    }
    Ok(())
}

/// Groups fields by their effective analyzer name while preserving first-seen group order.
pub(crate) fn group_fields_by_analyzer(
    fields: &[ResolvedField],
    override_analyzer: Option<&str>,
    search_analyzers: &[(String, String)],
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Vec<(String, Vec<ResolvedField>)> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<ResolvedField>> = HashMap::new();
    for f in fields {
        let field_override = override_analyzer.or_else(|| {
            search_analyzers
                .iter()
                .find(|(name, _)| name == &f.name)
                .map(|(_, sa)| sa.as_str())
        });
        let analyzer_name = resolve_field_analyzer(&f.name, field_override, segments, sec);
        if let Some(list) = groups.get_mut(&analyzer_name) {
            list.push(f.clone());
        } else {
            order.push(analyzer_name.clone());
            groups.insert(analyzer_name, vec![f.clone()]);
        }
    }
    order
        .into_iter()
        .map(|a| {
            let fs = groups.remove(&a).unwrap_or_default();
            (a, fs)
        })
        .collect()
}

/// The clauses of a `cross_fields` query, one blended query for each term, when all of its fields
/// share an analyzer.
pub(crate) fn cross_fields_clauses(
    q: &MultiMatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<TextClauses> {
    if q.query_type != MultiMatchType::CrossFields {
        return None;
    }
    let fields = expand_fields(&q.fields, segments, sec).ok()?;
    let groups = group_fields_by_analyzer(
        &fields,
        q.analyzer.as_deref(),
        &q.search_analyzers,
        segments,
        sec,
    );
    let [(analyzer, _)] = groups.as_slice() else {
        return None;
    };
    let tokens = analyze_token_counts(analyzers, analyzer, &q.query).ok()?;
    let total = tokens.iter().map(|(_, count)| *count as usize).sum();
    if total == 0 {
        return None;
    }
    let required = required_text_clauses(q.minimum_should_match.as_ref(), q.operator, total)?;
    let parts = tokens
        .into_iter()
        .map(|(token, count)| {
            let clause = MultiMatchQuery {
                query: token,
                // The text is a finished token.
                analyzer: Some("keyword".to_owned()),
                operator: MatchOperator::Or,
                minimum_should_match: None,
                boost: 1.0,
                ..q.clone()
            };
            (Query::MultiMatch(clause), count)
        })
        .collect();
    Some(TextClauses { parts, required })
}

/// Blended document frequencies of one term over the fields of a `cross_fields` group, like
/// Lucene's `BlendedTermQuery`.
///
/// Every field containing the term uses the highest document frequency of the group, plus one for
/// each step down in the ranking by real document frequency. The smallest token count among those
/// fields and the document count of the field itself bound the value. `0` marks a field without
/// the term.
pub(crate) fn blend_doc_freqs(fields: &[(u64, ShardFieldStats)]) -> Vec<u64> {
    let mut blended = vec![0; fields.len()];
    let mut ranked: Vec<usize> = (0..fields.len()).filter(|&i| fields[i].0 > 0).collect();
    ranked.sort_by_key(|&i| std::cmp::Reverse(fields[i].0));
    let bound = ranked
        .iter()
        .map(|&i| u64::try_from(fields[i].1.sum_total_term_freq).unwrap_or(u64::MAX))
        .min()
        .unwrap_or(0);
    let mut previous = ranked.first().map_or(0, |&i| fields[i].0);
    let mut shared = previous.min(bound);
    for i in ranked {
        let (df, stats) = &fields[i];
        shared += u64::from(previous > *df);
        previous = *df;
        blended[i] = shared.min(bound).min(stats.doc_count).max(1);
    }
    blended
}

/// Evaluates a `multi_match` query in `cross_fields` mode on a single 1024-doc micro-batch window
/// using Lucene `BlendedTermQuery` semantics:
/// - Fields are grouped by effective analyzer.
/// - For each term `t` in a group the document frequencies are blended across fields (see
///   [`blend_doc_freqs`]) so a field where the term is rare does not win by its IDF, while keeping
///   its own length normalization (`dl_{d,f}`, `avgdl_f`).
/// - Per-term score across fields: `max_f(score_{d,t,f}) + tie_breaker * sum_other(score_{d,t,f})`.
/// - Terms within a group are combined via `operator` / `minimum_should_match`.
/// - Multiple analyzer groups are combined via `dis_max` (`max + tie_breaker * sum_other`).
#[allow(clippy::too_many_arguments)]
pub fn eval_cross_fields_window(
    q: &MultiMatchQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    field_stat_cache: &HashMap<String, ShardFieldStats>,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    out_mask.clear_all();
    if active_mask.is_empty() {
        return Ok(());
    }

    let mut fields = expand_fields(&q.fields, &[segment], sec)?;
    if fields.is_empty() {
        return Ok(());
    }
    for f in &mut fields {
        f.boost *= crate::mapping_boost::boost_of_field(&q.mapping_boosts, &f.name);
    }

    let groups = group_fields_by_analyzer(
        &fields,
        q.analyzer.as_deref(),
        &q.search_analyzers,
        &[segment],
        sec,
    );
    let mut group_max_scores = ScoreBuffer::new();
    let mut group_other_scores = ScoreBuffer::new();
    let mut matched_any_group = SelectionMask::new_empty();
    let use_tb = needs_score && q.tie_breaker != 0.0;

    for (analyzer_name, group_fields) in &groups {
        let token_counts = analyze_token_counts(analyzers, analyzer_name, &q.query)?;
        let tokens: Vec<&String> = token_counts.iter().map(|(t, _)| t).collect();
        if tokens.is_empty() {
            if q.zero_terms_query == ZeroTermsQuery::All {
                let group_mask = *active_mask;
                if needs_score {
                    group_mask.for_each_active(|rel| {
                        let idx = rel as usize;
                        let s = 1.0_f32;
                        if !matched_any_group.is_set(idx) {
                            group_max_scores.0[idx] = s;
                        } else if s > group_max_scores.0[idx] {
                            if use_tb {
                                group_other_scores.0[idx] += group_max_scores.0[idx];
                            }
                            group_max_scores.0[idx] = s;
                        } else if use_tb {
                            group_other_scores.0[idx] += s;
                        }
                    });
                }
                matched_any_group.or_assign(&group_mask);
            }
            continue;
        }

        // Repeated terms are clauses too: `minimum_should_match` resolves against all of them.
        // At `required <= 1` (and for `operator: and`) Lucene merges them into one clause whose
        // boost is multiplied; above that they stay separate clauses, so each occurrence counts
        // towards the minimum and adds its own score.
        let total_clauses: usize = token_counts.iter().map(|(_, c)| *c as usize).sum();
        let Some(required) =
            required_text_clauses(q.minimum_should_match.as_ref(), q.operator, total_clauses)
        else {
            continue;
        };
        let required_terms = match q.operator {
            MatchOperator::And => tokens.len(),
            MatchOperator::Or => required,
        };
        let separate_duplicates = q.operator == MatchOperator::Or && required_terms > 1;
        let reachable = if separate_duplicates {
            total_clauses
        } else {
            tokens.len()
        };
        if required_terms > reachable {
            continue;
        }

        let mut term_match_counts = [0_u16; MICRO_BATCH_DOCS];
        // Lucene adds the term scores of a group in double and narrows once.
        let mut group_scores = [0.0_f64; MICRO_BATCH_DOCS];
        let mut group_possible = true;

        for (tok, mult) in &token_counts {
            let mult = *mult;
            let field_stats: Vec<(u64, ShardFieldStats)> = group_fields
                .iter()
                .map(|f| {
                    (
                        lookup_term_df(&f.name, tok.as_bytes(), segment, sec, term_stat_cache),
                        lookup_field_stats(&f.name, segment, sec, field_stat_cache)
                            .unwrap_or_else(|| ShardFieldStats::new(1, 1)),
                    )
                })
                .collect();
            let blended_dfs = blend_doc_freqs(&field_stats);
            if blended_dfs.iter().all(|df| *df == 0) {
                if q.operator == MatchOperator::And {
                    group_possible = false;
                    break;
                }
                continue;
            }

            let mut term_max = ScoreBuffer::new();
            // Lucene sums the non-maximal scores in a `double`.
            let mut term_other = if use_tb {
                vec![0.0_f64; MICRO_BATCH_DOCS]
            } else {
                Vec::new()
            };
            let mut term_matched_any = SelectionMask::new_empty();

            for (f_idx, f) in group_fields.iter().enumerate() {
                let Some(fid) = segment.field_id_by_name(&f.name, sec) else {
                    continue;
                };
                let (Some(dict), Some(postings)) =
                    (segment.term_dict(fid, sec), segment.postings(fid, sec))
                else {
                    continue;
                };
                let Some(meta) = dict.seek_exact(tok.as_bytes())? else {
                    continue;
                };
                let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
                let norms = if needs_score {
                    segment.norms(fid, sec)
                } else {
                    None
                };
                let fs = &field_stats[f_idx].1;
                let avgdl = compute_avgdl(fs.sum_total_term_freq, fs.doc_count);
                let inverse_norms = Bm25NormLut::from_params(bm25, avgdl);
                let idf = compute_idf(fs.doc_count.max(1), blended_dfs[f_idx]) as f32;
                let weight = (f.boost * q.boost) * idf;

                let end_doc = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
                let mut doc = cursor.advance(base_doc);
                while doc < end_doc && doc != quorix_index::NO_MORE_DOCS {
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    let rel = (doc - base_doc) as usize;
                    if active_mask.is_set(rel) {
                        if needs_score {
                            let tf = cursor.freq().max(1) as f32;
                            let dl = norms
                                .and_then(|n| n.get(doc as usize).copied())
                                .unwrap_or(OMITTED_NORM_BYTE);
                            let s = weight - weight / (1.0_f32 + tf * inverse_norms.get(dl));
                            if !term_matched_any.is_set(rel) {
                                term_max.0[rel] = s;
                            } else if s > term_max.0[rel] {
                                if use_tb {
                                    term_other[rel] += f64::from(term_max.0[rel]);
                                }
                                term_max.0[rel] = s;
                            } else if use_tb {
                                term_other[rel] += f64::from(s);
                            }
                        }
                        term_matched_any.set(rel);
                    }
                    doc = cursor.advance(doc.saturating_add(1));
                }
            }

            if term_matched_any.is_empty() && q.operator == MatchOperator::And {
                group_possible = false;
                break;
            }
            let count_step = if separate_duplicates {
                u16::try_from(mult).unwrap_or(u16::MAX)
            } else {
                1
            };
            term_matched_any.for_each_active(|rel| {
                let idx = rel as usize;
                term_match_counts[idx] = term_match_counts[idx].saturating_add(count_step);
                if needs_score {
                    let s = if use_tb {
                        (f64::from(term_max.0[idx]) + f64::from(q.tie_breaker) * term_other[idx])
                            as f32
                    } else {
                        term_max.0[idx]
                    };
                    group_scores[idx] += f64::from(if mult > 1 { s * mult as f32 } else { s });
                }
            });
        }

        if !group_possible {
            continue;
        }

        let req_u16 = required_terms as u16;
        let mut group_mask = SelectionMask::new_empty();
        active_mask.for_each_active(|rel| {
            let idx = rel as usize;
            if term_match_counts[idx] >= req_u16 {
                group_mask.set(idx);
                if needs_score {
                    let s = group_scores[idx] as f32;
                    if !matched_any_group.is_set(idx) {
                        group_max_scores.0[idx] = s;
                    } else if s > group_max_scores.0[idx] {
                        if use_tb {
                            group_other_scores.0[idx] += group_max_scores.0[idx];
                        }
                        group_max_scores.0[idx] = s;
                    } else if use_tb {
                        group_other_scores.0[idx] += s;
                    }
                }
            }
        });
        matched_any_group.or_assign(&group_mask);
    }

    *out_mask = matched_any_group;
    if needs_score && !out_mask.is_empty() {
        let tb = q.tie_breaker;
        out_mask.for_each_active(|rel| {
            let idx = rel as usize;
            let combined = if use_tb {
                group_max_scores.0[idx] + tb * group_other_scores.0[idx]
            } else {
                group_max_scores.0[idx]
            };
            out_scores.0[idx] += combined;
        });
    }
    Ok(())
}

/// Evaluates a `combined_fields` query on a single 1024-doc micro-batch window using exact
/// Lucene 10 BM25F (`CombinedFieldQuery` + `MultiNormsLeafSimScorer`):
/// - `doc_count = max_f(doc_count_f)`
/// - `sum_total_term_freq = sum_f(weight_f * sum_total_term_freq_f)` (accumulated as `i64`)
/// - `avgdl = sum_total_term_freq / doc_count`
/// - `pseudo_tf(d, t) = sum_f(weight_f * tf_{d,t,f})` in `f32`
/// - `pseudo_dl(d) = byte4_to_int(int_to_byte4(round(sum_f(weight_f * dl_{d,f}))))`
/// - `combined_df(t) = max_f(df_{t,f}).min(pseudo_doc_count)`
/// - `score = boost * idf * pseudo_tf / (pseudo_tf + k1 * (1 - b + b * pseudo_dl / pseudo_avgdl))`
#[allow(clippy::too_many_arguments)]
pub fn eval_combined_fields_window(
    q: &CombinedFieldsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    field_stat_cache: &HashMap<String, ShardFieldStats>,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    out_mask.clear_all();
    if active_mask.is_empty() {
        return Ok(());
    }

    let fields = expand_fields(&q.fields, &[segment], sec)?;
    if fields.is_empty() {
        return Ok(());
    }

    let analyzer_name = resolve_field_analyzer(&fields[0].name, None, &[segment], sec);
    let tokens = analyze_unique_tokens(analyzers, &analyzer_name, &q.query)?;
    if tokens.is_empty() {
        if q.zero_terms_query == ZeroTermsQuery::All {
            *out_mask = *active_mask;
            if needs_score && q.boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
        }
        return Ok(());
    }

    let Some(required_terms) =
        required_text_clauses(q.minimum_should_match.as_ref(), q.operator, tokens.len())
    else {
        return Ok(());
    };

    // Shard-level pseudo statistics matching Lucene CombinedFieldQuery.mergeCollectionStatistics.
    let mut pseudo_doc_count = 0_u64;
    let mut pseudo_sum_ttf = 0_i64;
    let mut field_handles = Vec::with_capacity(fields.len());

    for f in &fields {
        let weight_f = f.boost;
        if let Some(fs) = lookup_field_stats(&f.name, segment, sec, field_stat_cache)
            && fs.doc_count > 0
        {
            if fs.doc_count > pseudo_doc_count {
                pseudo_doc_count = fs.doc_count;
            }
            // Java `long += (double) weight * sumTotalTermFreq`.
            pseudo_sum_ttf = (pseudo_sum_ttf as f64
                + f64::from(weight_f) * (fs.sum_total_term_freq as f64))
                as i64;
        }
        let fid = segment.field_id_by_name(&f.name, sec);
        let norms = fid.and_then(|id| {
            if needs_score {
                segment.norms(id, sec)
            } else {
                None
            }
        });
        field_handles.push((f, fid, norms, weight_f));
    }
    if pseudo_doc_count == 0 {
        pseudo_doc_count = 1;
    }
    let pseudo_avgdl = compute_avgdl(pseudo_sum_ttf, pseudo_doc_count);

    // Precompute quantized combined norm per active doc matching MultiNormsLeafSimScorer:
    // missing fields contribute 0; summed length is rounded and encoded with SmallFloat byte4.
    let mut pseudo_dl = [0.0_f32; MICRO_BATCH_DOCS];
    if needs_score {
        active_mask.for_each_active(|rel| {
            let doc = base_doc + u32::from(rel);
            let mut norm_value = 0.0_f32;
            for &(_, fid, norms, weight_f) in &field_handles {
                if fid.is_some()
                    && let Some(n) = norms
                    && let Some(&norm_byte) = n.get(doc as usize)
                {
                    norm_value += weight_f * (byte4_to_int(norm_byte) as f32);
                }
            }
            let combined_byte = if norm_value == 0.0 {
                OMITTED_NORM_BYTE
            } else {
                int_to_byte4((norm_value + 0.5_f32).floor().min(i32::MAX as f32) as u32)
            };
            pseudo_dl[rel as usize] = byte4_to_int(combined_byte) as f32;
        });
    }

    let k1 = bm25.k1;
    let b = bm25.b;
    let one_minus_b = 1.0_f32 - b;
    let avgdl = pseudo_avgdl as f32;
    let mut term_match_counts = [0_u16; MICRO_BATCH_DOCS];
    let mut local_scores = [0.0_f64; MICRO_BATCH_DOCS];
    let end_doc = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);

    for tok in &tokens {
        let mut combined_df = 0_u64;
        for f in &fields {
            let df = lookup_term_df(&f.name, tok.as_bytes(), segment, sec, term_stat_cache);
            if df > combined_df {
                combined_df = df;
            }
        }
        if combined_df == 0 {
            if q.operator == MatchOperator::And {
                return Ok(());
            }
            continue;
        }
        let weight =
            q.boost * (compute_idf(pseudo_doc_count, combined_df.min(pseudo_doc_count)) as f32);

        let mut pseudo_tf = [0.0_f32; MICRO_BATCH_DOCS];
        let mut term_matched = SelectionMask::new_empty();

        for &(f, fid_opt, _, weight_f) in &field_handles {
            let Some(fid) = fid_opt else {
                continue;
            };
            let (Some(dict), Some(postings)) =
                (segment.term_dict(fid, sec), segment.postings(fid, sec))
            else {
                continue;
            };
            let Some(meta) = dict.seek_exact(tok.as_bytes())? else {
                continue;
            };
            let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
            let mut doc = cursor.advance(base_doc);
            while doc < end_doc && doc != quorix_index::NO_MORE_DOCS {
                stats.visited_postings = stats.visited_postings.saturating_add(1);
                let rel = (doc - base_doc) as usize;
                if active_mask.is_set(rel) {
                    if needs_score {
                        let tf = cursor.freq().max(1) as f32;
                        pseudo_tf[rel] += tf * weight_f;
                    }
                    term_matched.set(rel);
                }
                doc = cursor.advance(doc.saturating_add(1));
            }
            let _ = f;
        }

        if term_matched.is_empty() && q.operator == MatchOperator::And {
            return Ok(());
        }

        term_matched.for_each_active(|rel| {
            let idx = rel as usize;
            term_match_counts[idx] = term_match_counts[idx].saturating_add(1);
            if needs_score {
                let freq = pseudo_tf[idx];
                let dl = pseudo_dl[idx];
                let inverse_norm = 1.0_f32 / (k1 * (one_minus_b + b * dl / avgdl));
                let s = weight - weight / (1.0_f32 + freq * inverse_norm);
                local_scores[idx] += f64::from(s);
            }
        });
    }

    let req_u16 = required_terms as u16;
    active_mask.for_each_active(|rel| {
        let idx = rel as usize;
        if term_match_counts[idx] >= req_u16 {
            out_mask.set(idx);
            if needs_score {
                out_scores.0[idx] += local_scores[idx] as f32;
            }
        }
    });
    Ok(())
}

/// Reference f64 BM25F score formula for differential testing against
/// [`eval_combined_fields_window`].
#[must_use]
pub fn combined_fields_score_oracle_f64(
    bm25: Bm25Params,
    pseudo_doc_count: u64,
    combined_df: u64,
    pseudo_tf: f64,
    pseudo_dl: f64,
    pseudo_avgdl: f64,
    boost: f32,
) -> f64 {
    let idf = compute_idf(pseudo_doc_count, combined_df.min(pseudo_doc_count));
    let safe_avgdl = if pseudo_avgdl > 0.0 && pseudo_avgdl.is_finite() {
        pseudo_avgdl
    } else {
        1.0
    };
    let k1 = f64::from(bm25.k1);
    let b = f64::from(bm25.b);
    let norm = k1 * (1.0 - b + b * (pseudo_dl / safe_avgdl));
    f64::from(boost) * idf * pseudo_tf / (pseudo_tf + norm)
}

pub(crate) fn lookup_field_stats(
    field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field_stat_cache: &HashMap<String, ShardFieldStats>,
) -> Option<ShardFieldStats> {
    if let Some(&fs) = field_stat_cache.get(field) {
        return Some(fs);
    }
    segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.field_bm25_stats(fid, sec))
        .map(|s| {
            ShardFieldStats::new(
                s.doc_count,
                i64::try_from(s.sum_total_term_freq).unwrap_or(i64::MAX),
            )
        })
}

pub(crate) fn lookup_term_df(
    field: &str,
    term: &[u8],
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> u64 {
    if let Some(&(_, df)) = term_stat_cache.get(&(field.to_owned(), term.to_vec())) {
        return df;
    }
    segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.term_dict(fid, sec))
        .and_then(|dict| dict.seek_exact(term).ok().flatten())
        .map_or(0, |meta| u64::from(meta.doc_freq))
}

#[cfg(test)]
mod blend_tests {
    use super::*;

    #[test]
    fn blended_doc_freqs_step_up_for_rarer_fields() {
        let stats = |docs, tokens| ShardFieldStats::new(docs, tokens);
        // Rarer fields rank one above the most frequent one; absent terms stay 0.
        let fields = [(3, stats(5, 10)), (2, stats(5, 9)), (0, stats(1, 1))];
        assert_eq!(blend_doc_freqs(&fields), [3, 4, 0]);
        // The smallest token count and the field's own document count are upper bounds.
        let fields = [(5, stats(7, 14)), (1, stats(1, 1))];
        assert_eq!(blend_doc_freqs(&fields), [1, 1]);
        let fields = [(2, stats(5, 10)), (2, stats(5, 10))];
        assert_eq!(blend_doc_freqs(&fields), [2, 2]);
    }
}
