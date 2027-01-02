//! What the explanation of a score needs from the engine besides the score: statistics, per
//! document frequencies and the documents behind a joining query.
//!
//! Every function reads through the [`SecurityContext`] it is given.

use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::{SegmentReader, byte4_to_int, decode_feature_code, int_to_byte4};

use crate::batch::{MICRO_BATCH_DOCS, SelectionMask};
use crate::bm25::{OMITTED_NORM_BYTE, ShardFieldStats, compute_avgdl};
use crate::dsl::{
    CombinedFieldsQuery, IntervalsQuery, MultiMatchQuery, NestedQuery, Query, SpanMultiQuery,
    SpanOrQuery, SpanQuery, SpanTermQuery, TermQuery, TermValue,
};
use crate::exec::{PreparedShardPlan, QueryExecutionStats};
use crate::multi_field::{
    analyze_token_counts, analyze_unique_tokens, blend_doc_freqs, expand_fields,
    group_fields_by_analyzer, lookup_field_stats, lookup_term_df,
};
use crate::{AnalyzerRegistry, dsl::ast::required_text_clauses};

/// One term of a `cross_fields` query in all of its fields, with the blended frequencies.
#[derive(Debug, Clone)]
pub struct BlendedTerm {
    /// Term queries, one for each field that knows the term.
    pub fields: Vec<TermQuery>,
    /// How often the term occurs in the query text.
    pub count: u32,
}

/// The terms of a `cross_fields` query whose fields share one analyzer, and how many of them have
/// to match. `None` when the query has no such form.
pub fn cross_fields_terms(
    q: &MultiMatchQuery,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<(Vec<BlendedTerm>, usize)> {
    let mut fields = expand_fields(&q.fields, &[segment], sec).ok()?;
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
    let [(analyzer, group)] = groups.as_slice() else {
        return None;
    };
    let tokens = analyze_token_counts(analyzers, analyzer, &q.query).ok()?;
    let total = tokens.iter().map(|(_, count)| *count as usize).sum();
    let required = required_text_clauses(q.minimum_should_match.as_ref(), q.operator, total)?;
    let (field_stats, term_stats) = plan.statistics();
    let terms = tokens
        .into_iter()
        .map(|(token, count)| {
            let stats: Vec<_> = group
                .iter()
                .map(|f| {
                    (
                        lookup_term_df(&f.name, token.as_bytes(), segment, sec, term_stats),
                        lookup_field_stats(&f.name, segment, sec, field_stats)
                            .unwrap_or_else(|| ShardFieldStats::new(1, 1)),
                    )
                })
                .collect();
            BlendedTerm {
                fields: group
                    .iter()
                    .zip(blend_doc_freqs(&stats))
                    .map(|(f, doc_freq)| TermQuery {
                        field: f.name.clone(),
                        value: TermValue::String(token.clone()),
                        doc_freq: Some(doc_freq),
                        boost: f.boost,
                    })
                    .collect(),
                count,
            }
        })
        .collect();
    Some((terms, required))
}

/// One term of a `combined_fields` query in one document.
#[derive(Debug, Clone)]
pub struct CombinedTerm {
    /// The analyzed term.
    pub term: String,
    /// Weighted frequency over all fields, `None` when no field of the document has the term.
    pub freq: Option<f32>,
    /// Highest document frequency of the term in one field.
    pub doc_freq: u64,
}

/// A `combined_fields` query as seen from one document.
#[derive(Debug, Clone)]
pub struct CombinedParts {
    /// The fields with their boosts.
    pub fields: Vec<(String, f32)>,
    /// The terms of the query.
    pub terms: Vec<CombinedTerm>,
    /// How many terms have to match.
    pub required: usize,
    /// Highest number of documents that have one of the fields.
    pub doc_count: u64,
    /// Weighted length of the document.
    pub doc_len: f32,
    /// Weighted average length.
    pub avg_len: f32,
}

/// Splits a `combined_fields` query into the parts that its score comes from.
pub fn combined_fields_parts(
    q: &CombinedFieldsQuery,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<CombinedParts> {
    let fields = expand_fields(&q.fields, &[segment], sec).ok()?;
    let first = fields.first()?;
    let analyzer = crate::multi_field::resolve_field_analyzer(&first.name, None, &[segment], sec);
    let tokens = analyze_unique_tokens(analyzers, &analyzer, &q.query).ok()?;
    let required =
        required_text_clauses(q.minimum_should_match.as_ref(), q.operator, tokens.len())?;
    let (field_stats, term_stats) = plan.statistics();
    let (mut doc_count, mut sum_ttf) = (0_u64, 0_i64);
    let mut norm_value = 0.0_f32;
    for f in &fields {
        if let Some(stats) = lookup_field_stats(&f.name, segment, sec, field_stats)
            && stats.doc_count > 0
        {
            doc_count = doc_count.max(stats.doc_count);
            sum_ttf =
                (sum_ttf as f64 + f64::from(f.boost) * (stats.sum_total_term_freq as f64)) as i64;
        }
        if let Some(fid) = segment.field_id_by_name(&f.name, sec)
            && let Some(norms) = segment.norms(fid, sec)
            && let Some(&norm_byte) = norms.get(doc_id as usize)
        {
            norm_value += f.boost * (byte4_to_int(norm_byte) as f32);
        }
    }
    if doc_count == 0 {
        doc_count = 1;
    }
    let avg_len = compute_avgdl(sum_ttf, doc_count) as f32;
    let combined_byte = if norm_value == 0.0 {
        OMITTED_NORM_BYTE
    } else {
        int_to_byte4((norm_value + 0.5_f32).floor().min(i32::MAX as f32) as u32)
    };
    let doc_len = byte4_to_int(combined_byte) as f32;
    let terms = tokens
        .into_iter()
        .map(|term| {
            let mut freq = None;
            let mut doc_freq = 0;
            for f in &fields {
                doc_freq = doc_freq.max(lookup_term_df(
                    &f.name,
                    term.as_bytes(),
                    segment,
                    sec,
                    term_stats,
                ));
                if let Some(tf) = term_freq(segment, sec, &f.name, term.as_bytes(), doc_id) {
                    *freq.get_or_insert(0.0_f32) += (tf.max(1) as f32) * f.boost;
                }
            }
            CombinedTerm {
                term,
                freq,
                doc_freq,
            }
        })
        .collect();
    Some(CombinedParts {
        fields: fields.into_iter().map(|f| (f.name, f.boost)).collect(),
        terms,
        required,
        doc_count,
        doc_len,
        avg_len,
    })
}

/// Frequency of `term` in one document, `None` when the document does not have it.
pub fn term_freq(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    term: &[u8],
    doc_id: u32,
) -> Option<u32> {
    let fid = segment.field_id_by_name(field, sec)?;
    let meta = segment.term_dict(fid, sec)?.seek_exact(term).ok()??;
    let postings = segment.postings(fid, sec)?;
    let mut cursor = postings.open_cursor(meta.to_term_posting_meta()).ok()?;
    (cursor.advance(doc_id) == doc_id).then(|| cursor.freq())
}

/// Value of a feature of one document, as it is stored. `feature` is `None` when `field` names the
/// feature too.
pub fn feature_value(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    feature: Option<&str>,
    doc_id: u32,
) -> Option<f32> {
    let (fid, meta) =
        crate::specialized::find_feature_term(segment, sec, field, feature).ok()??;
    let mut cursor = segment
        .postings(fid, sec)?
        .open_cursor(meta.to_term_posting_meta())
        .ok()?;
    (cursor.advance(doc_id) == doc_id).then(|| decode_feature_code(cursor.freq()))
}

/// Reads the date texts of a leaf query on a date field in the unit of the field, as a search on
/// a segment does.
#[must_use]
pub fn lower_dates(query: Query, nanos: bool, format: Option<&str>) -> Query {
    crate::typed_lower::lower_dates(&query, nanos, format).unwrap_or(query)
}

/// The term under which a document id is indexed.
#[must_use]
pub fn id_term(id: &str) -> Vec<u8> {
    let mut out = Vec::new();
    crate::slice::encode_id_term(id, &mut out);
    out
}

/// `NumericUtils.floatToSortableInt`
#[must_use]
pub fn sortable_float(value: f64) -> i64 {
    crate::slice::float_to_sortable(value)
}

/// `HalfFloatPoint.halfFloatToSortableShort`
#[must_use]
pub fn sortable_half_float(value: f64) -> i64 {
    crate::slice::half_float_to_sortable(value)
}

/// The terms a `match_phrase_prefix` query expands its last position to, sorted.
pub fn prefix_expansions(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    prefix: &str,
    limit: usize,
) -> Vec<String> {
    segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.term_dict(fid, sec))
        .and_then(|dict| crate::phrase::expand_prefix_terms(&dict, prefix.as_bytes(), limit).ok())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(term, _)| String::from_utf8(term).ok())
        .collect()
}

/// Frequency of a span query in one document, `None` when it does not match.
pub fn span_freq(
    q: &SpanQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc_id: u32,
) -> QuorixResult<Option<f64>> {
    crate::span::freq_in_doc(q, segment, sec, doc_id)
}

/// The distinct terms that make up the weight of a span query. Patterns have to be expanded first.
#[must_use]
pub fn span_terms(q: &SpanQuery) -> Vec<(String, String)> {
    let mut terms: Vec<(String, String)> = Vec::new();
    q.for_each_weight_leaf(&mut |leaf| {
        if let SpanQuery::Term(t) = leaf {
            let term = (t.field.clone(), t.value.clone());
            if !terms.contains(&term) {
                terms.push(term);
            }
        }
    });
    terms
}

/// The terms of `segment` that a pattern in a span query stands for.
#[must_use]
pub fn span_expansion(
    q: &SpanMultiQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Option<SpanQuery> {
    let field = SpanQuery::Multi(q.clone()).field().to_owned();
    let fid = segment.field_id_by_name(&field, sec)?;
    let dict = segment.term_dict(fid, sec)?;
    let mut clauses: Vec<SpanQuery> = crate::span::expand_multi_terms(&q.inner, &dict)
        .ok()?
        .into_iter()
        .filter_map(|(term, _)| String::from_utf8(term).ok())
        .map(|value| {
            SpanQuery::Term(SpanTermQuery {
                field: field.clone(),
                value,
                boost: 1.0,
            })
        })
        .collect();
    Some(if clauses.len() == 1 {
        clauses.remove(0)
    } else {
        SpanQuery::Or(SpanOrQuery {
            clauses,
            boost: 1.0,
        })
    })
}

/// Frequency of an `intervals` query in one document, `None` when it does not match.
pub fn interval_freq(
    q: &IntervalsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    doc_id: u32,
) -> QuorixResult<Option<f32>> {
    let rel = doc_id as usize % MICRO_BATCH_DOCS;
    let mut active = SelectionMask::new_empty();
    active.set(rel);
    let mut found = None;
    crate::intervals::for_each_match(
        q,
        segment,
        sec,
        analyzers,
        doc_id - rel as u32,
        &active,
        &mut QueryExecutionStats::default(),
        |_, freq| found = Some(freq),
    )?;
    Ok(found)
}

/// The nested documents of `parent` that a `nested` query matches, with their scores.
pub fn nested_children(
    q: &NestedQuery,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    parent: u32,
) -> QuorixResult<Vec<(u32, f32)>> {
    crate::joining::children_of(q, segment, sec, analyzers, plan.bm25(), parent)
}

/// Join field of a document.
#[derive(Debug, Clone, Default)]
pub struct JoinParts {
    /// Name of the join field.
    pub field: String,
    /// Relation of the document.
    pub relation: Option<String>,
    /// Relation of its parent, for a child.
    pub parent_relation: Option<String>,
    /// Id of its parent, for a child.
    pub parent_id: Option<String>,
    /// Relation of the parents of the asked relation.
    pub parent_of_type: Option<String>,
}

/// Reads the join field of `doc_id` and looks for the parent relation of `child_type`.
pub fn join_parts(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc_id: u32,
    child_type: &str,
) -> QuorixResult<JoinParts> {
    crate::joining::parts_of(segment, sec, doc_id, child_type)
}

/// Evaluates a `function_score` `script_score` function for one document in `f64`.
pub fn script_score_f64(
    script: &crate::ScriptSpec,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc_id: u32,
    base_score: f32,
) -> Option<f64> {
    let mut compiled = crate::script_exec::CompiledSearchScript::compile(
        script,
        quorix_painless::ScriptContext::Score,
    )
    .ok()?;
    let mut bridge =
        crate::script_exec::SegmentDocValuesBridge::new(segment, sec, compiled.referenced_fields());
    if !bridge.load_doc(doc_id) {
        return None;
    }
    compiled
        .eval_score_on_bridge(&bridge, sec, base_score, false)
        .ok()
}
