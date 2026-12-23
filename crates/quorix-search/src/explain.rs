//! OpenSearch-compatible recursive [`ScoreExplanation`] builder.

use quorix_common::SecurityContext;
use quorix_index::{SegmentReader, byte4_to_int};
use quorix_painless::stdlib_math::java_float_to_string;
use quorix_query::{
    AnalyzerRegistry, Bm25Scorer, OMITTED_NORM_BYTE, PreparedShardPlan, Query, ShardFieldStats,
    TermBm25Stats,
};

use crate::response::ScoreExplanation;

/// Builds a recursive [`ScoreExplanation`] for a winning hit `(segment, doc_id, total_score)`.
///
/// Fails closed under active DLS/FLS/masking:
/// - If `doc_id` is not live or excluded by DLS, returns a zero-leak non-matching explanation.
/// - Any query clause targeting an FLS-excluded or masked field is suppressed so field values,
///   query terms, term frequencies, and norms never leak.
pub fn explain_hit(
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    total_score: f32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> ScoreExplanation {
    if !segment.effective_live_docs(sec).is_live(doc_id) {
        return ScoreExplanation {
            value: 0.0,
            description: "no matching document".to_owned(),
            details: Vec::new(),
        };
    }
    explain_query(
        plan.optimized_query(),
        plan,
        segment,
        doc_id,
        total_score,
        sec,
        analyzers,
    )
}

#[inline]
fn suppressed_field_explanation() -> ScoreExplanation {
    ScoreExplanation {
        value: 0.0,
        description: "restricted field (suppressed by security policy)".to_owned(),
        details: Vec::new(),
    }
}

#[inline]
fn field_visible(sec: &SecurityContext, field: &str) -> bool {
    sec.can_access_field_unmasked(field)
}

#[inline]
fn any_field_visible<'a>(sec: &SecurityContext, fields: impl IntoIterator<Item = &'a str>) -> bool {
    let mut saw_any = false;
    for f in fields {
        saw_any = true;
        if field_visible(sec, f) {
            return true;
        }
    }
    !saw_any
}

fn explain_query(
    query: &Query,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    fallback_score: f32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> ScoreExplanation {
    match query {
        Query::MatchAll(q) => ScoreExplanation {
            value: q.boost,
            description: "ConstantScore(FieldExistsQuery [field=_primary_term])".to_owned(),
            details: Vec::new(),
        },
        Query::MatchNone(_) => ScoreExplanation {
            value: 0.0,
            description: "match_none".to_owned(),
            details: Vec::new(),
        },
        Query::Term(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            let term = q.value.as_term_string();
            let constant = segment
                .field_id_by_name(&q.field, sec)
                .and_then(|fid| segment.field_info(fid, sec))
                .is_some_and(|info| is_constant_score_type(&info.field_type));
            if constant && q.doc_freq.is_none() {
                return ScoreExplanation {
                    value: q.boost,
                    description: constant_score_description(
                        &format!("{}:{}", q.field, term),
                        q.boost,
                    ),
                    details: Vec::new(),
                };
            }
            explain_term(&q.field, term.as_ref(), q.boost, plan, segment, doc_id, sec).unwrap_or(
                ScoreExplanation {
                    value: fallback_score,
                    description: format!("weight({}:{} boost={})", q.field, term, q.boost),
                    details: Vec::new(),
                },
            )
        }
        Query::Match(q) if q.fuzzy.is_some() => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!("match({}:{} fuzzy boost={})", q.field, q.query, q.boost),
                details: Vec::new(),
            }
        }
        Query::Match(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            let analyzer_name = q
                .analyzer
                .as_deref()
                .or_else(|| {
                    segment
                        .field_id_by_name(&q.field, sec)
                        .and_then(|fid| segment.field_info(fid, sec))
                        .and_then(|fi| fi.analyzer.as_deref())
                })
                .unwrap_or_else(|| analyzers.default_search_name());
            let mut details = Vec::new();
            // Lucene sums the scores of the clauses in a `double` and narrows once.
            let mut sum = 0.0_f64;
            let tokens: Vec<String> = if analyzer_name == "keyword" {
                vec![q.query.clone()]
            } else if analyzer_name == "whitespace" {
                q.query.split_whitespace().map(str::to_owned).collect()
            } else if let Ok(analyzed) =
                quorix_query::analyze_phrase_tokens(analyzers, analyzer_name, &q.query)
            {
                analyzed.into_iter().map(|t| t.term).collect()
            } else {
                q.query
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_lowercase())
                    .collect()
            };
            for tok in tokens {
                if let Some(exp) = explain_term(&q.field, &tok, q.boost, plan, segment, doc_id, sec)
                {
                    sum += f64::from(exp.value);
                    details.push(exp);
                }
            }
            if details.is_empty() {
                ScoreExplanation {
                    value: fallback_score,
                    description: format!("match({}:{} boost={})", q.field, q.query, q.boost),
                    details,
                }
            } else if details.len() == 1 {
                // A match with one term is that term's query.
                details.remove(0)
            } else {
                ScoreExplanation {
                    value: sum as f32,
                    description: "sum of:".to_owned(),
                    details,
                }
            }
        }
        Query::Bool(b) => {
            let mut details = Vec::new();
            // Each group sums its clause scores in a `double` and narrows once; the two group
            // scores are then added as floats (Lucene's required/optional scorer).
            let mut must_sum = 0.0_f64;
            let mut should_sum = 0.0_f64;
            for (is_must, clause) in b
                .must
                .iter()
                .map(|c| (true, c))
                .chain(b.should.iter().map(|c| (false, c)))
            {
                let child = explain_query(clause, plan, segment, doc_id, 0.0, sec, analyzers);
                if child.value > 0.0 {
                    if is_must {
                        must_sum += f64::from(child.value);
                    } else {
                        should_sum += f64::from(child.value);
                    }
                    details.push(child);
                }
            }
            let sum = must_sum as f32 + should_sum as f32;
            for _filter in &b.filter {
                details.push(ScoreExplanation {
                    value: 0.0,
                    description: "filter clause (non-scoring)".to_owned(),
                    details: Vec::new(),
                });
            }
            let value = if (b.boost - 1.0).abs() > f32::EPSILON {
                sum * b.boost
            } else if details.is_empty() {
                fallback_score
            } else {
                sum
            };
            ScoreExplanation {
                value,
                description: "sum of:".to_owned(),
                details,
            }
        }
        Query::Terms(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: q.boost,
                description: format!("constant_score(terms({})) boost={}", q.field, q.boost),
                details: Vec::new(),
            }
        }
        Query::Slice(q) => ScoreExplanation {
            value: 0.0,
            description: format!("slice(field={}, id={}, max={})", q.field, q.id, q.max),
            details: Vec::new(),
        },
        Query::Ids(q) => ScoreExplanation {
            value: q.boost,
            description: format!("constant_score(ids) boost={}", q.boost),
            details: Vec::new(),
        },
        Query::Exists(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: q.boost,
                description: format!("constant_score(exists({})) boost={}", q.field, q.boost),
                details: Vec::new(),
            }
        }
        Query::Prefix(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: q.boost,
                description: format!("{}:{}*", q.field, q.value),
                details: Vec::new(),
            }
        }
        Query::Range(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: q.boost,
                description: format!("constant_score(range({})) boost={}", q.field, q.boost),
                details: Vec::new(),
            }
        }
        Query::ConstantScore(q) => {
            let filter = match &*q.filter {
                Query::Term(t) => format!("{}:{}", t.field, t.value.as_term_string()),
                _ => "filter".to_owned(),
            };
            ScoreExplanation {
                value: q.boost,
                description: constant_score_description(&filter, q.boost),
                details: Vec::new(),
            }
        }
        Query::Boosting(q) => {
            let pos = explain_query(
                &q.positive,
                plan,
                segment,
                doc_id,
                fallback_score,
                sec,
                analyzers,
            );
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "boosting (negative_boost={}, boost={})",
                    q.negative_boost, q.boost
                ),
                details: vec![pos],
            }
        }
        Query::DisMax(q) => {
            let details: Vec<ScoreExplanation> = q
                .queries
                .iter()
                .map(|c| explain_query(c, plan, segment, doc_id, 0.0, sec, analyzers))
                .filter(|d| d.value > 0.0)
                .collect();
            let description = if q.tie_breaker == 0.0 {
                "max of:".to_owned()
            } else {
                format!(
                    "max plus {} times others of:",
                    java_float_to_string(q.tie_breaker)
                )
            };
            ScoreExplanation {
                value: fallback_score,
                description,
                details,
            }
        }
        Query::FunctionScore(q) => {
            let base = explain_query(
                &q.query,
                plan,
                segment,
                doc_id,
                fallback_score,
                sec,
                analyzers,
            );
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "function_score (score_mode={:?}, boost_mode={:?}, boost={})",
                    q.score_mode, q.boost_mode, q.boost
                ),
                details: vec![base],
            }
        }
        Query::MatchPhrase(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            explain_phrase(q, plan, segment, doc_id, sec, analyzers).unwrap_or(ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "phrase({}:\"{}\"~{} boost={})",
                    q.field, q.query, q.slop, q.boost
                ),
                details: Vec::new(),
            })
        }
        Query::MatchPhrasePrefix(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "phrase_prefix({}:\"{}*\"~{} max_expansions={} boost={})",
                    q.field, q.query, q.slop, q.max_expansions, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::MatchBoolPrefix(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "match_bool_prefix({}:{} boost={})",
                    q.field, q.query, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::MultiMatch(q) => {
            if !any_field_visible(sec, q.fields.iter().map(String::as_str)) {
                return suppressed_field_explanation();
            }
            let visible_fields: Vec<&str> = q
                .fields
                .iter()
                .map(String::as_str)
                .filter(|f| field_visible(sec, f))
                .collect();
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "multi_match(type={:?} fields={:?} tie_breaker={} boost={})",
                    q.query_type, visible_fields, q.tie_breaker, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::CombinedFields(q) => {
            if !any_field_visible(sec, q.fields.iter().map(String::as_str)) {
                return suppressed_field_explanation();
            }
            let visible_fields: Vec<&str> = q
                .fields
                .iter()
                .map(String::as_str)
                .filter(|f| field_visible(sec, f))
                .collect();
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "combined_fields(fields={:?} operator={:?} boost={})",
                    visible_fields, q.operator, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::CommonTerms(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "common({}:{} cutoff={} boost={})",
                    q.field, q.query, q.cutoff_frequency, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::TermsSet(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "terms_set({} terms={} msm_field={:?} boost={})",
                    q.field,
                    q.terms.len(),
                    q.minimum_should_match_field,
                    q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::Wildcard(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "wildcard({}:{} case_insensitive={} rewrite={:?} boost={})",
                    q.field, q.value, q.case_insensitive, q.rewrite, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::Regexp(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "regexp({}:/{}/ case_insensitive={} rewrite={:?} boost={})",
                    q.field, q.value, q.case_insensitive, q.rewrite, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::Fuzzy(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "fuzzy({}:{} fuzziness={:?} prefix_length={} transpositions={} rewrite={:?} boost={})",
                    q.field,
                    q.value,
                    q.fuzziness,
                    q.prefix_length,
                    q.transpositions,
                    q.rewrite,
                    q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::QueryString(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "query_string({:?} fields={:?} default_field={:?} boost={})",
                q.query, q.fields, q.default_field, q.boost
            ),
            details: Vec::new(),
        },
        Query::SimpleQueryString(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "simple_query_string({:?} fields={:?} flags={:#x} boost={})",
                q.query,
                q.fields,
                q.flags.bits(),
                q.boost
            ),
            details: Vec::new(),
        },
        Query::Span(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "{}({} boost={}, score=weight*freq/(freq+norm), freq=sum(1/(1+width)))",
                q.name(),
                q.field(),
                q.boost()
            ),
            details: Vec::new(),
        },
        Query::Intervals(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "intervals({} boost={}, score=boost*freq/(freq+1.2))",
                q.field, q.boost
            ),
            details: Vec::new(),
        },
        Query::GeoBoundingBox(q) => ScoreExplanation {
            value: q.boost,
            description: format!(
                "constant_score(geo_bounding_box({})) boost={}",
                q.field, q.boost
            ),
            details: Vec::new(),
        },
        Query::GeoDistance(q) => ScoreExplanation {
            value: q.boost,
            description: format!(
                "constant_score(geo_distance({} dist={}m type={:?})) boost={}",
                q.field, q.distance_meters, q.distance_type, q.boost
            ),
            details: Vec::new(),
        },
        Query::GeoPolygon(q) => ScoreExplanation {
            value: q.boost,
            description: format!(
                "constant_score(geo_polygon({} vertices={})) boost={}",
                q.field,
                q.points.len(),
                q.boost
            ),
            details: Vec::new(),
        },
        Query::GeoGrid(q) => ScoreExplanation {
            value: q.boost,
            description: format!("constant_score(geo_grid({})) boost={}", q.field, q.boost),
            details: Vec::new(),
        },
        Query::GeoShape(q) => ScoreExplanation {
            value: q.boost,
            description: format!(
                "constant_score(geo_shape({} relation={:?})) boost={}",
                q.field, q.relation, q.boost
            ),
            details: Vec::new(),
        },
        Query::XyShape(q) => ScoreExplanation {
            value: q.boost,
            description: format!(
                "constant_score(shape({} relation={:?})) boost={}",
                q.field, q.relation, q.boost
            ),
            details: Vec::new(),
        },
        Query::MoreLikeThis(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "more_like_this(fields={:?} like={} unlike={} max_query_terms={} boost={})",
                q.fields,
                q.like.len(),
                q.unlike.len(),
                q.max_query_terms,
                q.boost
            ),
            details: Vec::new(),
        },
        Query::Script(q) => ScoreExplanation {
            value: fallback_score,
            description: format!("script(source={:?} boost={})", q.script.source, q.boost),
            details: Vec::new(),
        },
        Query::ScriptScore(q) => {
            let inner = explain_query(
                &q.query,
                plan,
                segment,
                doc_id,
                fallback_score,
                sec,
                analyzers,
            );
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "script_score(source={:?} boost={})",
                    q.script.source, q.boost
                ),
                details: vec![inner],
            }
        }
        Query::Pinned(q) => {
            let organic = explain_query(
                &q.organic,
                plan,
                segment,
                doc_id,
                fallback_score,
                sec,
                analyzers,
            );
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "pinned(ids={} docs={} boost={})",
                    q.ids.len(),
                    q.docs.len(),
                    q.boost
                ),
                details: vec![organic],
            }
        }
        Query::DistanceFeature(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "distance_feature({} pivot={} boost={})",
                q.field, q.pivot, q.boost
            ),
            details: Vec::new(),
        },
        Query::RankFeature(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "rank_feature({} {:?} boost={})",
                q.field, q.function, q.boost
            ),
            details: Vec::new(),
        },
        Query::RankFeatures(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "rank_features({} feature={:?} {:?} boost={})",
                q.field, q.feature, q.function, q.boost
            ),
            details: Vec::new(),
        },
        Query::Nested(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "nested(path={}, score_mode={}, boost={})",
                q.path,
                q.score_mode.as_str(),
                q.boost
            ),
            details: vec![explain_query(
                &q.query, plan, segment, doc_id, 0.0, sec, analyzers,
            )],
        },
        Query::HasChild(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "has_child(type={}, score_mode={}, min_children={}, max_children={:?}, boost={})",
                q.type_name,
                q.score_mode.as_str(),
                q.min_children,
                q.max_children,
                q.boost
            ),
            details: vec![explain_query(
                &q.query, plan, segment, doc_id, 0.0, sec, analyzers,
            )],
        },
        Query::HasParent(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "has_parent(parent_type={}, score={}, boost={})",
                q.parent_type, q.score, q.boost
            ),
            details: vec![explain_query(
                &q.query, plan, segment, doc_id, 0.0, sec, analyzers,
            )],
        },
        Query::ParentId(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "parent_id(type={}, id={}, boost={})",
                q.type_name, q.id, q.boost
            ),
            details: Vec::new(),
        },
        Query::Knn(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "knn(field={}, k={:?}, min_score={:?}, max_distance={:?}, boost={})",
                    q.field, q.k, q.min_score, q.max_distance, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::TermsLookup(q) => ScoreExplanation {
            value: fallback_score,
            description: format!("terms_lookup(field={}, index={})", q.field, q.index),
            details: Vec::new(),
        },
        Query::Neural(q) => {
            if !field_visible(sec, &q.field) {
                return suppressed_field_explanation();
            }
            ScoreExplanation {
                value: fallback_score,
                description: format!(
                    "neural(field={}, model_id={:?}, k={:?}, min_score={:?}, max_distance={:?}, boost={})",
                    q.field, q.model_id, q.k, q.min_score, q.max_distance, q.boost
                ),
                details: Vec::new(),
            }
        }
        Query::Hybrid(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "hybrid(queries={}, pagination_depth={:?}, boost={})",
                q.queries.len(),
                q.pagination_depth,
                q.boost
            ),
            details: q
                .queries
                .iter()
                .map(|sub| explain_query(sub, plan, segment, doc_id, 0.0, sec, analyzers))
                .collect(),
        },
        Query::NeuralSparse(q) => ScoreExplanation {
            value: fallback_score,
            description: format!(
                "neural_sparse(field={}, tokens={}, max_token_score={:?}, boost={})",
                q.field,
                q.query_tokens.len(),
                q.max_token_score,
                q.boost
            ),
            details: Vec::new(),
        },
    }
}

fn explain_term(
    field: &str,
    term: &str,
    boost: f32,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
) -> Option<ScoreExplanation> {
    if !sec.can_access_field_unmasked(field) {
        return None;
    }
    let fid = segment.field_id_by_name(field, sec)?;
    let dict = segment.term_dict(fid, sec)?;
    let postings = segment.postings(fid, sec)?;
    let meta = dict.seek_exact(term.as_bytes()).ok()??;
    let mut cursor = postings.open_cursor(meta.to_term_posting_meta()).ok()?;
    let landed = cursor.advance(doc_id);
    if landed != doc_id {
        return None;
    }
    let freq = cursor.freq().max(1);
    let strict_doc_freq = if sec.has_dls() && sec.strict_dls_idf {
        dict.live_doc_freq(&meta).ok().map(u64::from)
    } else {
        None
    };
    let (field_stats, doc_freq) = plan
        .cached_term_stats(field, term.as_bytes())
        .map(|(fs, df)| (fs, strict_doc_freq.unwrap_or(df)))
        .unwrap_or_else(|| {
            let fs = segment
                .field_bm25_stats(fid, sec)
                .map_or(ShardFieldStats::new(1, 1), |s| {
                    ShardFieldStats::new(
                        s.doc_count,
                        i64::try_from(s.sum_total_term_freq).unwrap_or(i64::MAX),
                    )
                });
            (fs, strict_doc_freq.unwrap_or(u64::from(meta.doc_freq)))
        });

    let norm_byte = segment
        .norms(fid, sec)
        .and_then(|n| n.get(doc_id as usize).copied())
        .unwrap_or(OMITTED_NORM_BYTE);
    let scorer = Bm25Scorer::new(
        plan.bm25(),
        TermBm25Stats::new(field_stats, doc_freq.min(field_stats.doc_count), boost),
    )
    .ok()?;
    let params = scorer.params();
    let doc_len = byte4_to_int(norm_byte) as f32;
    let avgdl = scorer.avgdl() as f32;
    let idf = scorer.idf() as f32;
    let norm_inverse = scorer.norm_lut().get(norm_byte);
    let freq_f32 = freq as f32;
    // The same operations as `Bm25Scorer::score_single`, split the way Lucene explains them.
    let score = scorer.score_single(freq, norm_byte);
    let tf = 1.0_f32 - 1.0_f32 / (1.0_f32 + freq_f32 * norm_inverse);
    let leaf = |value: f32, description: &str| ScoreExplanation {
        value,
        description: description.to_owned(),
        details: Vec::new(),
    };

    let mut parts = Vec::with_capacity(3);
    if boost != 1.0 {
        parts.push(leaf(boost, "boost"));
    }
    parts.push(ScoreExplanation {
        value: idf,
        description: "idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:".to_owned(),
        details: vec![
            leaf(doc_freq as f32, "n, number of documents containing term"),
            leaf(
                field_stats.doc_count as f32,
                "N, total number of documents with field",
            ),
        ],
    });
    parts.push(ScoreExplanation {
        value: tf,
        description: "tf, computed as freq / (freq + k1 * (1 - b + b * dl / avgdl)) from:"
            .to_owned(),
        details: vec![
            leaf(freq_f32, "freq, occurrences of term within document"),
            leaf(params.k1, "k1, term saturation parameter"),
            leaf(params.b, "b, length normalization parameter"),
            leaf(
                doc_len,
                if norm_byte > 39 {
                    "dl, length of field (approximate)"
                } else {
                    "dl, length of field"
                },
            ),
            leaf(avgdl, "avgdl, average length of field"),
        ],
    });

    Some(ScoreExplanation {
        value: score,
        description: format!("weight({field}:{term} in {doc_id}) [PerFieldSimilarity], result of:"),
        details: vec![ScoreExplanation {
            value: score,
            description: format!(
                "score(freq={}), computed as boost * idf * tf from:",
                java_float_to_string(freq_f32)
            ),
            details: parts,
        }],
    })
}

/// Lucene's text of a `ConstantScoreQuery`, with the boost when it is not 1.
fn constant_score_description(filter: &str, boost: f32) -> String {
    if boost == 1.0 {
        format!("ConstantScore({filter})")
    } else {
        format!("ConstantScore({filter})^{}", java_float_to_string(boost))
    }
}

/// Field types that score with a constant instead of BM25.
fn is_constant_score_type(field_type: &str) -> bool {
    matches!(
        field_type,
        "keyword"
            | "constant_keyword"
            | "ip"
            | "long"
            | "integer"
            | "short"
            | "byte"
            | "unsigned_long"
            | "double"
            | "float"
            | "half_float"
            | "scaled_float"
            | "date"
            | "date_nanos"
            | "token_count"
            | "wildcard"
            | "flat_object"
    )
}

/// Explains a phrase like Lucene's `PhraseWeight`: the idf of every term summed, and the term
/// frequency part computed from the phrase frequency.
fn explain_phrase(
    q: &quorix_query::MatchPhraseQuery,
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<ScoreExplanation> {
    let fid = segment.field_id_by_name(&q.field, sec)?;
    let analyzer = q
        .analyzer
        .as_deref()
        .or_else(|| segment.field_info(fid, sec)?.analyzer.as_deref())
        .unwrap_or("standard");
    let tokens = quorix_query::analyze_phrase_tokens(analyzers, analyzer, &q.query).ok()?;
    if tokens.len() < 2 {
        return None;
    }
    let freq = quorix_query::phrase_freq_in_doc(segment, sec, &q.field, &tokens, q.slop, doc_id)?;
    if freq <= 0.0 {
        return None;
    }
    let dict = segment.term_dict(fid, sec)?;
    let leaf = |value: f32, description: &str| ScoreExplanation {
        value,
        description: description.to_owned(),
        details: Vec::new(),
    };
    let mut idf_parts = Vec::with_capacity(tokens.len());
    let mut sum_idf = 0.0_f64;
    let mut first_scorer = None;
    for tok in &tokens {
        let meta = dict.seek_exact(tok.term.as_bytes()).ok()??;
        let (field_stats, doc_freq) = plan
            .cached_term_stats(&q.field, tok.term.as_bytes())
            .unwrap_or_else(|| {
                let fs =
                    segment
                        .field_bm25_stats(fid, sec)
                        .map_or(ShardFieldStats::new(1, 1), |s| {
                            ShardFieldStats::new(
                                s.doc_count,
                                i64::try_from(s.sum_total_term_freq).unwrap_or(i64::MAX),
                            )
                        });
                (fs, u64::from(meta.doc_freq))
            });
        let scorer = Bm25Scorer::new(
            plan.bm25(),
            TermBm25Stats::new(field_stats, doc_freq.min(field_stats.doc_count), 1.0),
        )
        .ok()?;
        let idf = scorer.idf() as f32;
        sum_idf += f64::from(idf);
        idf_parts.push(ScoreExplanation {
            value: idf,
            description: "idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:".to_owned(),
            details: vec![
                leaf(doc_freq as f32, "n, number of documents containing term"),
                leaf(
                    field_stats.doc_count as f32,
                    "N, total number of documents with field",
                ),
            ],
        });
        first_scorer.get_or_insert(scorer);
    }
    let scorer = first_scorer?;
    let params = scorer.params();
    let norm_byte = segment
        .norms(fid, sec)
        .and_then(|n| n.get(doc_id as usize).copied())
        .unwrap_or(OMITTED_NORM_BYTE);
    let inv = scorer.norm_lut().get(norm_byte);
    let freq_f32 = freq as f32;
    let weight = q.boost * (sum_idf as f32);
    let score = weight - weight / (1.0_f32 + freq_f32 * inv);
    let tf = 1.0_f32 - 1.0_f32 / (1.0_f32 + freq_f32 * inv);
    let mut parts = Vec::with_capacity(3);
    if q.boost != 1.0 {
        parts.push(leaf(q.boost, "boost"));
    }
    parts.push(ScoreExplanation {
        value: sum_idf as f32,
        description: "idf, sum of:".to_owned(),
        details: idf_parts,
    });
    parts.push(ScoreExplanation {
        value: tf,
        description: "tf, computed as freq / (freq + k1 * (1 - b + b * dl / avgdl)) from:"
            .to_owned(),
        details: vec![
            leaf(
                freq_f32,
                &format!("phraseFreq={}", java_float_to_string(freq_f32)),
            ),
            leaf(params.k1, "k1, term saturation parameter"),
            leaf(params.b, "b, length normalization parameter"),
            leaf(
                byte4_to_int(norm_byte) as f32,
                if norm_byte > 39 {
                    "dl, length of field (approximate)"
                } else {
                    "dl, length of field"
                },
            ),
            leaf(scorer.avgdl() as f32, "avgdl, average length of field"),
        ],
    });
    let text = tokens
        .iter()
        .map(|t| t.term.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let slop = if q.slop > 0 {
        format!("~{}", q.slop)
    } else {
        String::new()
    };
    Some(ScoreExplanation {
        value: score,
        description: format!(
            "weight({}:\"{text}\"{slop} in {doc_id}) [PerFieldSimilarity], result of:",
            q.field
        ),
        details: vec![ScoreExplanation {
            value: score,
            description: format!(
                "score(freq={}), computed as boost * idf * tf from:",
                java_float_to_string(freq_f32)
            ),
            details: parts,
        }],
    })
}
