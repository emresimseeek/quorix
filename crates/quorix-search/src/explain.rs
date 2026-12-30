//! Explanations of scores, node by node as the `Weight` classes of Lucene and OpenSearch write
//! them.
//!
//! The query is turned into the tree of the Lucene query first (see [`crate::lucene`]). Whether a
//! leaf matches comes from running it on the one document; a query with parts is put together from
//! what its parts say, so that no clause runs once more for every level above it.

use std::cell::RefCell;
use std::collections::HashMap;

use quorix_common::{IndexMapping, SecurityContext};
use quorix_index::{SegmentReader, byte4_to_int};
use quorix_query::explain_parts::{
    combined_fields_parts, feature_value, interval_freq, join_parts, nested_children,
    script_score_f64, span_freq, span_terms, term_freq,
};
use quorix_query::function_score::{
    ScoreModeAccum, combine_boost_mode_f64, eval_decay_window_f64, eval_fvf_window_f64,
};
use quorix_query::sltr::SltrQuery;
use quorix_query::{
    AnalyzerRegistry, Bm25Scorer, BoostMode, CombinedFieldsQuery, DecayFunction, DecayKind,
    DistanceFeatureQuery, DistanceOrigin, FieldValueFactorFunction, FieldValueFactorModifier,
    FunctionScoreQuery, IntervalsQuery, MICRO_BATCH_DOCS, MatchAllQuery, MultiValueMode,
    NestedQuery, NestedScoreMode, OMITTED_NORM_BYTE, PreparedShardPlan, Query, RankFeatureFunction,
    ScoreFunction, ScoreFunctionKind, ScoreMode, ScriptParam, ScriptScoreQuery, ScriptSpec,
    SelectionMask, ShardFieldStats, SpanQuery, TermBm25Stats, TermsSetQuery,
};

use crate::lucene::{
    ConstantLeaf, Fields, Node, Occur, Phrase, distance_numbers, double, feature_function_text,
    float, script_text, without_root_filter,
};
use crate::response::{ExactNumber, ScoreExplanation};

const SUPPRESSED: &str = "restricted field (suppressed by security policy)";
const NO_TERM: &str = "no matching term";
const PRODUCT: &str = "function score, product of:";
const IDF: &str = "idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:";
const TF: &str = "tf, computed as freq / (freq + k1 * (1 - b + b * dl / avgdl)) from:";
const PIVOT: &str = "k, pivot feature value that would give a score contribution equal to w/2";
const WEIGHT: &str = "w, weight of this function";

/// Explains the score `total_score` of the hit `doc_id`.
///
/// Fails closed under active DLS/FLS/masking:
/// - If `doc_id` is not live or excluded by DLS, the explanation says nothing about it.
/// - A clause on a field that is excluded or masked shows no name, value, term or statistics.
pub fn explain_hit(
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    total_score: f32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> ScoreExplanation {
    explain_document(
        plan,
        segment,
        doc_id,
        Some(total_score),
        None,
        sec,
        analyzers,
    )
}

/// Explains how the query of `plan` scores a document, or why it does not match when `score` is
/// `None`. `mapping` names the fields that the segment does not know.
pub fn explain_document(
    plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    doc_id: u32,
    score: Option<f32>,
    mapping: Option<&IndexMapping>,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> ScoreExplanation {
    if !segment.effective_live_docs(sec).is_live(doc_id) {
        return leaf(0.0, "no matching document");
    }
    let (query, nested) = without_root_filter(plan.optimized_query());
    let (request, _) = without_root_filter(plan.requested_query());
    let fields = Fields {
        mapping,
        segment: Some(segment),
        segments: &[segment],
        plan: Some(plan),
        sec,
        analyzers,
    };
    // A fuzzy query that expands to zero terms rewrites to an empty BooleanQuery.
    if matches!(query, Query::MatchNone(_)) && matches!(request, Query::Fuzzy(_)) {
        return if matches!(fields.build(request), Node::Hidden) {
            leaf(0.0, SUPPRESSED)
        } else {
            leaf(score.unwrap_or(0.0), "empty BooleanQuery")
        };
    }
    // The filter for nested documents is set before the lowering, which knows more.
    let nested = nested && fields.build(request).might_match_nested();
    let tree = if let (Query::Range(range), Query::Term(term)) = (query, request)
        && term.field == range.field
        && fields.kind(&range.field).as_deref() == Some("date_nanos")
    {
        fields.date_term_range(range, "date_nanos")
    } else {
        fields.build(query)
    }
    .into_searched(nested);
    if matches!(tree, Node::Hidden) {
        return leaf(0.0, SUPPRESSED);
    }
    let explainer = Explainer {
        plan,
        segment,
        sec,
        analyzers,
        doc: doc_id,
        runs: RefCell::default(),
    };
    let found = explainer.explain(&tree, 1.0);
    match score {
        Some(score) if found.matched => ScoreExplanation {
            value: score,
            exact: None,
            ..found.explanation
        },
        // The engine decides about the score, whatever the parts say.
        Some(score) => leaf(score, tree.text()),
        None if found.matched => no_match_in(&tree.text(), doc_id).explanation,
        None => found.explanation,
    }
}

fn leaf(value: f32, description: impl Into<String>) -> ScoreExplanation {
    ScoreExplanation::new(value, description, Vec::new())
}

/// What one node says about the document.
struct Found {
    matched: bool,
    explanation: ScoreExplanation,
}

fn matched(value: f32, description: impl Into<String>, details: Vec<ScoreExplanation>) -> Found {
    Found {
        matched: true,
        explanation: ScoreExplanation::new(value, description, details),
    }
}

fn no_match(description: impl Into<String>, details: Vec<ScoreExplanation>) -> Found {
    Found {
        matched: false,
        explanation: ScoreExplanation::new(0.0, description, details),
    }
}

fn no_match_in(text: &str, doc: u32) -> Found {
    no_match(format!("{text} doesn't match id {doc}"), Vec::new())
}

/// `ConstantScoreWeight.explain`
fn constant(text: &str, boost: f32, matches: bool, doc: u32) -> Found {
    if !matches {
        return no_match_in(text, doc);
    }
    if boost == 1.0 {
        matched(boost, text, Vec::new())
    } else {
        matched(boost, format!("{text}^{}", float(boost)), Vec::new())
    }
}

/// Sum of the scores of required and of optional clauses, added the way the scorers do.
#[derive(Default)]
struct Sum {
    required: f64,
    optional: f64,
}

impl Sum {
    fn value(&self) -> f32 {
        self.required as f32 + self.optional as f32
    }
}

/// Lucene's BM25 of one term or phrase, split the way it is explained.
struct Bm25 {
    boost: f32,
    idf: Vec<ScoreExplanation>,
    sum_idf: Option<f64>,
    freq: f32,
    freq_text: String,
    k1: f32,
    b: f32,
    dl: f32,
    dl_text: &'static str,
    avgdl: f32,
    norm_inverse: f32,
}

impl Bm25 {
    fn explain(self, what: &str) -> Found {
        let mut idf = if self.idf.len() == 1 {
            self.idf
        } else {
            let sum = self
                .sum_idf
                .unwrap_or_else(|| self.idf.iter().map(|part| f64::from(part.value)).sum());
            vec![ScoreExplanation::new(sum as f32, "idf, sum of:", self.idf)]
        };
        let weight = match self.sum_idf {
            Some(sum) => self.boost * sum as f32,
            None => self.boost * idf.first().map_or(0.0, |idf| idf.value),
        };
        let score = weight - weight / (1.0 + self.freq * self.norm_inverse);
        let tf = 1.0 - 1.0 / (1.0 + self.freq * self.norm_inverse);
        let mut parts = Vec::with_capacity(3);
        if self.boost != 1.0 {
            parts.push(leaf(self.boost, "boost"));
        }
        parts.append(&mut idf);
        parts.push(ScoreExplanation::new(
            tf,
            TF,
            vec![
                leaf(self.freq, self.freq_text),
                leaf(self.k1, "k1, term saturation parameter"),
                leaf(self.b, "b, length normalization parameter"),
                leaf(self.dl, self.dl_text),
                leaf(self.avgdl, "avgdl, average length of field"),
            ],
        ));
        let description = format!(
            "score(freq={}), computed as boost * idf * tf from:",
            float(self.freq)
        );
        matched(
            score,
            what,
            vec![ScoreExplanation::new(score, description, parts)],
        )
    }
}

fn idf_part(idf: f32, doc_freq: u64, doc_count: u64) -> ScoreExplanation {
    let count = |n: u64, text: &str| {
        ScoreExplanation::exact(
            ExactNumber::Long(i64::try_from(n).unwrap_or(i64::MAX)),
            text,
        )
    };
    ScoreExplanation::new(
        idf,
        IDF,
        vec![
            count(doc_freq, "n, number of documents containing term"),
            count(doc_count, "N, total number of documents with field"),
        ],
    )
}

struct Explainer<'a> {
    plan: &'a PreparedShardPlan,
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    analyzers: &'a AnalyzerRegistry,
    doc: u32,
    /// Scores of the leaves that ran already.
    runs: RefCell<HashMap<String, Option<f32>>>,
}

impl Explainer<'_> {
    /// Runs a query on the document.
    fn run(&self, query: Query) -> Option<f32> {
        let key = format!("{query:?}");
        if let Some(known) = self.runs.borrow().get(&key) {
            return *known;
        }
        let score = self
            .plan
            .score_clause(query, self.segment, self.doc, self.sec, self.analyzers)
            .unwrap_or_default();
        self.runs.borrow_mut().insert(key, score);
        score
    }

    fn matches(&self, node: &Node) -> bool {
        match node {
            Node::All(_) | Node::NotNested | Node::Sltr { .. } => true,
            Node::Constant(inner) | Node::Boost(inner, _) => self.matches(inner),
            Node::Leaf(leaf) => self.run(leaf.query.clone()).is_some(),
            Node::Bool { clauses, required } => {
                let mut optional = 0;
                let (mut has_required, mut has_optional) = (false, false);
                for (occur, query) in clauses {
                    match occur {
                        Occur::Must | Occur::Filter => {
                            has_required = true;
                            if !self.matches(query) {
                                return false;
                            }
                        }
                        Occur::MustNot => {
                            if self.matches(query) {
                                return false;
                            }
                        }
                        Occur::Should => {
                            has_optional = true;
                            optional += usize::from(self.matches(query));
                        }
                    }
                }
                optional >= *required
                    && (has_required || !has_optional || optional > 0)
                    && (has_required || has_optional)
            }
            Node::DisMax { queries, .. } => queries.iter().any(|q| self.matches(q)),
            other => self.explain(other, 1.0).matched,
        }
    }

    fn explain(&self, node: &Node, boost: f32) -> Found {
        match node {
            Node::All(_) => constant("*:*", boost, true, self.doc),
            Node::NotNested => constant(&node.text(), boost, true, self.doc),
            Node::Nothing(reason) | Node::Never(reason) => no_match(reason.clone(), Vec::new()),
            Node::Hidden => no_match(SUPPRESSED, Vec::new()),
            Node::Constant(inner) => constant(&node.text(), boost, self.matches(inner), self.doc),
            Node::Boost(inner, factor) => self.explain(inner, boost * factor),
            Node::Leaf(leaf) => self.explain_leaf(leaf, boost),
            Node::Term {
                field,
                term,
                doc_freq,
                ..
            } => self.explain_terms(field, &[term.as_str()], *doc_freq, &node.text(), boost),
            Node::Synonym { field, terms } => {
                let terms: Vec<&str> = terms.iter().map(String::as_str).collect();
                self.explain_terms(field, &terms, None, &node.text(), boost)
            }
            Node::Blended { rewritten, .. } => self.explain(rewritten, boost),
            Node::Phrase(phrase) => self.explain_phrase(phrase, &node.text(), boost),
            Node::Bool { clauses, required } => self.explain_bool(clauses, *required, boost),
            Node::DisMax {
                queries,
                tie_breaker,
            } => self.explain_dis_max(queries, *tie_breaker, boost),
            Node::Span { query, expanded } => {
                self.explain_span(query, expanded, &node.text(), boost)
            }
            Node::Intervals { query, .. } => self.explain_intervals(query, &node.text(), boost),
            Node::Combined { query, term, .. } => {
                self.explain_combined(query, term, &node.text(), boost)
            }
            Node::Feature {
                field,
                feature,
                function,
            } => self.explain_feature(field, feature, function, &node.text(), boost),
            Node::Distance { query, nanos } => self.explain_distance(query, *nanos, boost),
            Node::Covering { query, terms } => self.explain_covering(query, terms, boost),
            Node::FunctionScore {
                query,
                inner,
                filters,
            } => self.explain_function_score(query, inner, filters, boost),
            Node::ScriptScore { query, inner } => self.explain_script_score(query, inner, boost),
            Node::Sltr { query, features } => self.explain_sltr(query, features, boost),
            Node::Boosting {
                query,
                positive,
                negative,
                negative_text,
            } => {
                let sub = self.explain(positive, boost);
                if !sub.matched {
                    return sub;
                }
                let what = format!("weight({}), result of:", node.text());
                if !self.matches(negative) {
                    return matched(sub.explanation.value, what, vec![sub.explanation]);
                }
                let factor = query.negative_boost;
                let value = f64::from(sub.explanation.value) * f64::from(factor);
                let product = ScoreExplanation {
                    exact: Some(ExactNumber::Double(value)),
                    ..ScoreExplanation::new(
                        value as f32,
                        "product of:",
                        vec![
                            sub.explanation,
                            leaf(
                                factor,
                                format!("Matched boosting query score({negative_text})"),
                            ),
                        ],
                    )
                };
                Found {
                    matched: true,
                    explanation: ScoreExplanation {
                        exact: product.exact,
                        ..ScoreExplanation::new(value as f32, what, vec![product])
                    },
                }
            }
            Node::Nested { query, inner } => self.explain_nested(query, inner, boost),
            Node::HasChild { query, .. } => {
                let mut query = query.clone();
                query.boost = boost;
                let scored = query.score_mode != NestedScoreMode::None;
                self.explain_join(
                    Query::HasChild(query),
                    &node.join_parent(),
                    true,
                    scored,
                    boost,
                )
            }
            Node::HasParent { query, .. } => {
                let mut query = query.clone();
                query.boost = boost;
                let scored = query.score;
                self.explain_join(
                    Query::HasParent(query),
                    &node.join_parent(),
                    false,
                    scored,
                    boost,
                )
            }
            Node::Other { query, text, inner } => {
                if let Query::KnnResolved(resolved) = query {
                    return self.explain_knn_resolved(resolved, boost);
                }
                match self.run(query.clone()) {
                    Some(score) => {
                        let details = inner
                            .iter()
                            .map(|q| self.explain(q, 1.0))
                            .filter(|found| found.matched)
                            .map(|found| found.explanation)
                            .collect();
                        matched(score * boost, text.clone(), details)
                    }
                    None => no_match_in(text, self.doc),
                }
            }
        }
    }

    fn explain_knn_resolved(&self, resolved: &quorix_query::KnnResolvedQuery, boost: f32) -> Found {
        let total_winners = resolved.total_winners();
        let seg_hits = match resolved.hits_for_segment(self.segment.segment_ulid()) {
            Ok(h) => h,
            Err(err) => {
                return no_match(
                    format!("Not in top {total_winners} doc(s): {err}"),
                    Vec::new(),
                );
            }
        };
        if let Ok(idx) = seg_hits.doc_ids.binary_search(&self.doc) {
            let desc = if resolved.k.is_some() {
                format!("Within top {total_winners} doc(s)")
            } else {
                format!("Matched radial knn on field \"{}\"", resolved.field)
            };
            let score = seg_hits.scores[idx] * resolved.boost * boost;
            return matched(score, desc, Vec::new());
        }
        let prefix = format!("Not in top {total_winners} doc(s): ");
        if let Some(meta) = resolved.explain_meta.as_deref() {
            if let Some(filter_q) = meta.origin.filter.as_deref()
                && self.run(filter_q.clone()).is_none()
            {
                return no_match(format!("{prefix}excluded by filter"), Vec::new());
            }
            match quorix_query::knn_doc_score(
                self.segment,
                &meta.origin.field,
                &meta.origin.vector,
                self.doc,
                self.sec,
            ) {
                Ok(Some(score)) => {
                    if let Some(min_s) = meta.min_top_k_score {
                        if score < min_s {
                            return no_match(
                                format!("{prefix}score {score} < minimum top-K score {min_s}"),
                                Vec::new(),
                            );
                        }
                        return no_match(
                            format!(
                                "{prefix}score {score} >= minimum top-K score {min_s} (tie-break or approximate-search miss)"
                            ),
                            Vec::new(),
                        );
                    }
                }
                Ok(None) => {
                    return no_match(
                        format!("{prefix}no vector value in field \"{}\"", meta.origin.field),
                        Vec::new(),
                    );
                }
                Err(err) => {
                    return no_match(format!("{prefix}vector scoring failed: {err}"), Vec::new());
                }
            }
        }
        no_match(format!("Not in top {total_winners} doc(s)"), Vec::new())
    }

    fn explain_leaf(&self, leaf: &ConstantLeaf, boost: f32) -> Found {
        let text = leaf.shown.as_ref().unwrap_or(&leaf.text);
        let matches = self.run(leaf.query.clone()).is_some();
        constant(text, boost, matches, self.doc)
    }

    /// Statistics of a term in the whole shard.
    fn statistics(&self, field: &str, term: &str) -> (ShardFieldStats, u64) {
        let known = self.plan.cached_term_stats(field, term.as_bytes());
        let fid = self.segment.field_id_by_name(field, self.sec);
        let local = || {
            fid.and_then(|fid| {
                let dict = self.segment.term_dict(fid, self.sec)?;
                let meta = dict.seek_exact(term.as_bytes()).ok()??;
                Some((dict.live_doc_freq(&meta).ok(), meta.doc_freq))
            })
        };
        // Documents that DLS hides do not show in the frequency either.
        let strict = if self.sec.has_dls() && self.sec.strict_dls_idf {
            local().and_then(|(live, _)| live).map(u64::from)
        } else {
            None
        };
        let (stats, doc_freq) = known.unwrap_or_else(|| {
            let stats = fid
                .and_then(|fid| self.segment.field_bm25_stats(fid, self.sec))
                .map_or(ShardFieldStats::new(1, 1), |s| {
                    ShardFieldStats::new(
                        s.doc_count,
                        i64::try_from(s.sum_total_term_freq).unwrap_or(i64::MAX),
                    )
                });
            (
                stats,
                local().map_or(0, |(_, doc_freq)| u64::from(doc_freq)),
            )
        });
        (stats, strict.unwrap_or(doc_freq))
    }

    fn norm(&self, field: &str) -> u8 {
        self.segment
            .field_id_by_name(field, self.sec)
            .and_then(|fid| self.segment.norms(fid, self.sec))
            .and_then(|norms| norms.get(self.doc as usize).copied())
            .unwrap_or(OMITTED_NORM_BYTE)
    }

    /// Explains the terms of `idf` as one word that occurs `freq` times. `None` for fields with
    /// another similarity, whose parts are not known here.
    fn bm25(
        &self,
        field: &str,
        statistics: &[(ShardFieldStats, u64)],
        sum_idf: Option<f64>,
        (freq, freq_text): (f32, String),
        boost: f32,
    ) -> Option<Bm25> {
        let mut idf = Vec::with_capacity(statistics.len());
        let mut scorer = None;
        for (stats, doc_freq) in statistics {
            if stats.similarity.is_boolean() || stats.similarity.model().is_some() {
                return None;
            }
            let one = Bm25Scorer::new(
                self.plan.bm25(),
                TermBm25Stats::new(*stats, (*doc_freq).min(stats.doc_count), 1.0),
            )
            .ok()?;
            idf.push(idf_part(one.idf() as f32, *doc_freq, stats.doc_count));
            scorer.get_or_insert((one, stats.similarity.boost_factor()));
        }
        let (scorer, factor) = scorer?;
        let norm = self.norm(field);
        let params = scorer.params();
        Some(Bm25 {
            boost: boost * factor,
            idf,
            sum_idf,
            freq,
            freq_text,
            k1: params.k1,
            b: params.b,
            dl: byte4_to_int(norm) as f32,
            dl_text: if norm > 39 {
                "dl, length of field (approximate)"
            } else {
                "dl, length of field"
            },
            avgdl: scorer.avgdl() as f32,
            norm_inverse: scorer.norm_lut().get(norm),
        })
    }

    /// `TermWeight` and `SynonymWeight`: several terms count as one.
    fn explain_terms(
        &self,
        field: &str,
        terms: &[&str],
        doc_freq: Option<u64>,
        text: &str,
        boost: f32,
    ) -> Found {
        let freqs: Vec<u32> = terms
            .iter()
            .filter_map(|term| term_freq(self.segment, self.sec, field, term.as_bytes(), self.doc))
            .map(|freq| freq.max(1))
            .collect();
        if freqs.is_empty() {
            return no_match(NO_TERM, Vec::new());
        }
        let freq = freqs.iter().sum::<u32>() as f32;
        let statistics = terms
            .iter()
            .map(|term| self.statistics(field, term))
            .max_by_key(|(_, doc_freq)| *doc_freq)
            .map(|(stats, known)| (stats, doc_freq.unwrap_or(known)));
        let what = format!("weight({text} in {}) [PerFieldSimilarity]", self.doc);
        let freq_text = if terms.len() == 1 {
            "freq, occurrences of term within document".to_owned()
        } else {
            format!("termFreq={}", float(freq))
        };
        let freq_part = (freq, freq_text);
        match statistics.and_then(|s| self.bm25(field, &[s], None, freq_part, boost)) {
            Some(bm25) => bm25.explain(&format!("{what}, result of:")),
            None => {
                let query = Query::Bool(quorix_query::BoolQuery {
                    should: terms
                        .iter()
                        .map(|term| {
                            Query::Term(quorix_query::TermQuery {
                                field: field.to_owned(),
                                value: quorix_query::TermValue::String((*term).to_owned()),
                                doc_freq,
                                boost,
                            })
                        })
                        .collect(),
                    ..quorix_query::BoolQuery::default()
                });
                matched(self.run(query).unwrap_or(boost), what, Vec::new())
            }
        }
    }

    fn explain_phrase(&self, phrase: &Phrase, text: &str, boost: f32) -> Found {
        let freq = quorix_query::phrase_freq_in_doc(
            self.segment,
            self.sec,
            &phrase.field,
            &phrase.positions,
            phrase.slop,
            self.doc,
        );
        let freq = match freq {
            None => return no_match("no matching terms", Vec::new()),
            Some(freq) if freq <= 0.0 => return no_match("no matching phrase", Vec::new()),
            Some(freq) => freq,
        };
        let constant_score = self
            .segment
            .field_id_by_name(&phrase.field, self.sec)
            .and_then(|fid| self.segment.field_info(fid, self.sec))
            .is_some_and(|fi| fi.field_type == "match_only_text");
        if constant_score {
            let what = format!("weight({text} in {}) [PerFieldSimilarity]", self.doc);
            return matched(boost, what, Vec::new());
        }
        let statistics: Vec<_> = phrase
            .positions
            .iter()
            .flat_map(|(_, terms)| terms)
            .map(|term| self.statistics(&phrase.field, term))
            .collect();
        self.explain_freq(
            &phrase.field,
            &statistics,
            None,
            freq as f32,
            text,
            boost,
            || self.run(phrase.query.clone()).map(|score| score * boost),
        )
    }

    /// A phrase or a span that occurs `freq` times.
    #[allow(clippy::too_many_arguments)]
    fn explain_freq(
        &self,
        field: &str,
        statistics: &[(ShardFieldStats, u64)],
        sum_idf: Option<f64>,
        freq: f32,
        text: &str,
        boost: f32,
        score: impl Fn() -> Option<f32>,
    ) -> Found {
        let what = format!("weight({text} in {}) [PerFieldSimilarity]", self.doc);
        let freq_part = (freq, format!("phraseFreq={}", float(freq)));
        match self.bm25(field, statistics, sum_idf, freq_part, boost) {
            Some(bm25) => bm25.explain(&format!("{what}, result of:")),
            None => matched(score().unwrap_or(boost), what, Vec::new()),
        }
    }

    fn explain_span(
        &self,
        query: &SpanQuery,
        expanded: &SpanQuery,
        text: &str,
        boost: f32,
    ) -> Found {
        let freq = span_freq(query, self.segment, self.sec, self.doc).unwrap_or_default();
        let Some(freq) = freq else {
            return no_match(NO_TERM, Vec::new());
        };
        let terms = span_terms(expanded);
        let field = expanded.field();
        let cached = self.plan.cached_span_stats(query);
        let masked_stats = cached.map(|(fs, _)| fs).or_else(|| {
            terms
                .iter()
                .any(|(term_field, _)| term_field.as_str() != field)
                .then(|| {
                    self.segment
                        .field_id_by_name(field, self.sec)
                        .and_then(|fid| self.segment.field_bm25_stats(fid, self.sec))
                        .map(|s| ShardFieldStats::from_segment_stats(std::iter::once(s)))
                        .filter(|s| s.doc_count > 0)
                })
                .flatten()
        });
        let statistics: Vec<_> = terms
            .iter()
            .map(|(term_field, term)| {
                let (leaf_stats, doc_freq) = self.statistics(term_field, term);
                (masked_stats.unwrap_or(leaf_stats), doc_freq)
            })
            .collect();
        self.explain_freq(
            field,
            &statistics,
            cached.map(|(_, sum)| sum),
            freq as f32,
            text,
            boost,
            || self.run(Query::Span(query.clone())).map(|s| s * boost),
        )
    }

    fn explain_intervals(&self, query: &IntervalsQuery, text: &str, boost: f32) -> Found {
        let freq = interval_freq(query, self.segment, self.sec, self.analyzers, self.doc)
            .unwrap_or_default();
        let Some(freq) = freq else {
            return no_match("no matching intervals", Vec::new());
        };
        let mut query = query.clone();
        query.boost = boost;
        matched(
            self.run(Query::Intervals(query)).unwrap_or(boost),
            "Saturation function on interval frequency, computed as w * S / (S + k) from:",
            vec![
                leaf(boost, WEIGHT),
                leaf(1.0, PIVOT),
                leaf(
                    freq,
                    format!("S, the sloppy frequency of the interval query {text}"),
                ),
            ],
        )
    }

    fn explain_combined(
        &self,
        query: &CombinedFieldsQuery,
        term: &str,
        text: &str,
        boost: f32,
    ) -> Found {
        let parts = combined_fields_parts(
            query,
            self.plan,
            self.segment,
            self.doc,
            self.sec,
            self.analyzers,
        );
        let Some((parts, found, freq)) = parts.as_ref().and_then(|parts| {
            let found = parts.terms.iter().find(|t| t.term == term)?;
            Some((parts, found, found.freq?))
        }) else {
            return no_match(NO_TERM, Vec::new());
        };
        let params = self.plan.bm25();
        let idf = quorix_query::compute_idf(parts.doc_count, found.doc_freq.min(parts.doc_count));
        let length = (1.0 - params.b) + params.b * parts.doc_len / parts.avg_len;
        Bm25 {
            boost,
            idf: vec![idf_part(idf as f32, found.doc_freq, parts.doc_count)],
            sum_idf: None,
            freq,
            freq_text: format!("termFreq={}", float(freq)),
            k1: params.k1,
            b: params.b,
            dl: parts.doc_len,
            dl_text: "dl, length of field",
            avgdl: parts.avg_len,
            norm_inverse: 1.0 / (params.k1 * length),
        }
        .explain(&format!("weight({text} in {}), result of:", self.doc))
    }

    fn explain_feature(
        &self,
        field: &str,
        feature: &str,
        function: &RankFeatureFunction,
        text: &str,
        boost: f32,
    ) -> Found {
        let name = |feature: &str| {
            if field == "_feature" {
                (feature.to_owned(), None)
            } else {
                (field.to_owned(), Some(feature.to_owned()))
            }
        };
        let (stored, of) = name(feature);
        let value = feature_value(self.segment, self.sec, &stored, of.as_deref(), self.doc);
        let Some(value) = value else {
            return no_match(
                format!(
                    "weight({text} in {}) [{}]. Feature {feature} isn't set.",
                    self.doc,
                    feature_function_text(function)
                ),
                Vec::new(),
            );
        };
        let run = Query::RankFeatures(quorix_query::RankFeaturesQuery {
            field: stored,
            feature: of,
            function: *function,
            boost,
        });
        let mut parts = vec![leaf(boost, WEIGHT)];
        let (curve, formula) = match function {
            RankFeatureFunction::Saturation { pivot } => {
                parts.push(leaf(*pivot as f32, PIVOT));
                ("Saturation", "w * S / (S + k)")
            }
            RankFeatureFunction::SaturationAuto => ("Saturation", "w * S / (S + k)"),
            RankFeatureFunction::Log { scaling_factor } => {
                parts.push(leaf(*scaling_factor as f32, "a, scaling factor"));
                ("Log", "w * log(a + S)")
            }
            RankFeatureFunction::Sigmoid { pivot, exponent } => {
                parts.push(leaf(*pivot as f32, PIVOT));
                parts.push(leaf(
                    *exponent as f32,
                    "a, exponent, higher values make the function grow slower before k and \
                     faster after k",
                ));
                ("Sigmoid", "w * S^a / (S^a + k^a)")
            }
            RankFeatureFunction::Linear => ("Linear", "w * S"),
        };
        parts.push(leaf(value, "S, feature value"));
        matched(
            self.run(run).unwrap_or(boost),
            format!(
                "{curve} function on the {field} field for the {feature} feature, computed as \
                 {formula} from:"
            ),
            parts,
        )
    }

    /// The values of a numeric or date field of the document.
    fn numbers(&self, field: &str) -> Vec<ExactNumber> {
        let values = || {
            let fid = self.segment.field_id_by_name(field, self.sec)?;
            let column = self.segment.doc_values(fid, self.sec)?;
            if let Ok(values) = column.iter_doc_values_i64(self.doc) {
                return Some(values.map(ExactNumber::Long).collect());
            }
            let values = column.iter_doc_values_f64(self.doc).ok()?;
            Some(values.map(ExactNumber::Double).collect())
        };
        values().unwrap_or_default()
    }

    fn points(&self, field: &str) -> Vec<(f64, f64)> {
        self.segment
            .field_id_by_name(field, self.sec)
            .and_then(|fid| self.segment.doc_values(fid, self.sec))
            .and_then(|column| column.doc_geo_points(self.doc).ok())
            .unwrap_or_default()
    }

    fn explain_distance(&self, query: &DistanceFeatureQuery, nanos: bool, boost: f32) -> Found {
        let field = &query.field;
        let missing = || {
            no_match(
                format!(
                    "Document {} doesn't have a value for field {field}",
                    self.doc
                ),
                Vec::new(),
            )
        };
        let mut run = query.clone();
        run.boost = boost;
        let Some(score) = self.run(Query::DistanceFeature(run)) else {
            return missing();
        };
        let mut parts = vec![leaf(boost, "weight")];
        let distance = match &query.origin {
            DistanceOrigin::GeoPoint(origin) => {
                let nearest = self
                    .points(field)
                    .into_iter()
                    .map(|(lat, lon)| {
                        let meters =
                            quorix_query::haversine_meters(origin.lat, origin.lon, lat, lon);
                        (lat, lon, meters)
                    })
                    .min_by(|a, b| a.2.total_cmp(&b.2));
                let Some((lat, lon, meters)) = nearest else {
                    return missing();
                };
                for (value, text) in [
                    (query.pivot, "pivotDistance"),
                    (origin.lat, "originLat"),
                    (origin.lon, "originLon"),
                    (lat, "current lat"),
                    (lon, "current lon"),
                    (meters, "distance"),
                ] {
                    parts.push(ScoreExplanation::exact(ExactNumber::Double(value), text));
                }
                "distance"
            }
            DistanceOrigin::DateMillis(_) | DistanceOrigin::Number(_) => {
                let (origin, pivot) = match &query.origin {
                    DistanceOrigin::DateMillis(ms) => distance_numbers(*ms, query.pivot, nanos),
                    DistanceOrigin::Number(n) => (*n as i64, query.pivot as i64),
                    DistanceOrigin::GeoPoint(_) => (0, 0),
                };
                let nearest = self
                    .numbers(field)
                    .into_iter()
                    .filter_map(|value| match value {
                        ExactNumber::Long(value) => Some(value),
                        ExactNumber::Double(_) => None,
                    })
                    .min_by_key(|value| value.abs_diff(origin));
                let Some(value) = nearest else {
                    return missing();
                };
                for (value, text) in [
                    (pivot, "pivotDistance"),
                    (origin, "origin"),
                    (value, "current value"),
                ] {
                    parts.push(ScoreExplanation::exact(ExactNumber::Long(value), text));
                }
                "value - origin"
            }
        };
        matched(
            score,
            format!(
                "Distance score, computed as weight * pivotDistance / (pivotDistance + \
                 abs({distance})) from:"
            ),
            parts,
        )
    }

    fn explain_covering(&self, query: &TermsSetQuery, terms: &[Node], boost: f32) -> Found {
        let minimum = match (
            &query.minimum_should_match_field,
            &query.minimum_should_match_script,
        ) {
            (Some(field), _) => self.numbers(field).first().map(|value| match value {
                ExactNumber::Long(value) => *value,
                ExactNumber::Double(value) => *value as i64,
            }),
            (None, Some(script)) => {
                let mut script = script.clone();
                script
                    .params
                    .insert("num_terms".to_owned(), ScriptParam::Int(terms.len() as i64));
                self.script_value(&script, 1.0).map(|value| value as i64)
            }
            (None, None) => None,
        };
        let Some(minimum) = minimum else {
            return no_match(
                "minimumNumberMatch has no value on the current document",
                Vec::new(),
            );
        };
        let minimum = minimum.max(1);
        let parts: Vec<Found> = terms.iter().map(|term| self.explain(term, boost)).collect();
        let count = parts.iter().filter(|part| part.matched).count();
        let text = format!("{count} matches for {minimum} required matches");
        if (count as i64) < minimum {
            return no_match(text, parts.into_iter().map(|p| p.explanation).collect());
        }
        let parts: Vec<_> = parts
            .into_iter()
            .filter(|part| part.matched)
            .map(|part| part.explanation)
            .collect();
        let sum: f64 = parts.iter().map(|part| f64::from(part.value)).sum();
        matched(sum as f32, format!("{text}, sum of:"), parts)
    }

    fn explain_bool(&self, clauses: &[(Occur, Node)], required: usize, boost: f32) -> Found {
        let mut parts = Vec::new();
        let mut failing_optional = Vec::new();
        let mut sum = Sum::default();
        let (mut fail, mut matching, mut optional) = (false, 0, 0);
        for (occur, query) in clauses {
            let scoring = matches!(occur, Occur::Must | Occur::Should);
            let part = if scoring {
                self.explain(query, boost)
            } else {
                self.explain_filter(query)
            };
            if part.matched {
                match occur {
                    Occur::Must | Occur::Should => {
                        let value = f64::from(part.explanation.value);
                        if *occur == Occur::Must {
                            sum.required += value;
                        } else {
                            sum.optional += value;
                            optional += 1;
                        }
                        parts.push(part.explanation);
                    }
                    Occur::Filter => parts.push(ScoreExplanation::new(
                        0.0,
                        "match on required clause, product of:",
                        vec![leaf(0.0, "# clause"), part.explanation],
                    )),
                    Occur::MustNot => {
                        fail = true;
                        parts.push(ScoreExplanation::new(
                            0.0,
                            format!("match on prohibited clause ({})", query.text()),
                            vec![part.explanation],
                        ));
                    }
                }
                if *occur != Occur::MustNot {
                    matching += 1;
                }
            } else {
                let failure = |kind: &str| {
                    ScoreExplanation::new(
                        0.0,
                        format!("no match on {kind} clause ({})", query.text()),
                        vec![part.explanation.clone()],
                    )
                };
                match occur {
                    Occur::Must | Occur::Filter => {
                        fail = true;
                        parts.push(failure("required"));
                    }
                    Occur::Should => failing_optional.push(failure("optional")),
                    Occur::MustNot => {}
                }
            }
        }
        if fail {
            return no_match(
                "Failure to meet condition(s) of required/prohibited clause(s)",
                parts,
            );
        }
        if matching == 0 {
            parts.append(&mut failing_optional);
            return no_match("No matching clauses", parts);
        }
        if optional < required {
            parts.append(&mut failing_optional);
            return no_match(
                format!(
                    "Failure to match minimum number of optional clauses: {required}, matched: \
                     {optional}"
                ),
                parts,
            );
        }
        matched(sum.value(), "sum of:", parts)
    }

    /// A clause that counts without its score.
    fn explain_filter(&self, node: &Node) -> Found {
        if matches!(node, Node::Hidden) {
            return no_match(SUPPRESSED, Vec::new());
        }
        constant(&node.text(), 1.0, self.matches(node), self.doc)
    }

    fn explain_dis_max(&self, queries: &[Node], tie_breaker: f32, boost: f32) -> Found {
        let parts: Vec<Found> = queries.iter().map(|q| self.explain(q, boost)).collect();
        if !parts.iter().any(|part| part.matched) {
            return no_match(
                "No matching clause",
                parts.into_iter().map(|part| part.explanation).collect(),
            );
        }
        let (mut max, mut others) = (0.0_f32, 0.0_f64);
        let mut details = Vec::new();
        for part in parts.into_iter().filter(|part| part.matched) {
            let value = part.explanation.value;
            if value >= max {
                others += f64::from(max);
                max = value;
            } else {
                others += f64::from(value);
            }
            details.push(part.explanation);
        }
        let value = (f64::from(max) + others * f64::from(tie_breaker)) as f32;
        let text = if tie_breaker == 0.0 {
            "max of:".to_owned()
        } else {
            format!("max plus {} times others of:", float(tie_breaker))
        };
        matched(value, text, details)
    }

    fn explain_function_score(
        &self,
        query: &FunctionScoreQuery,
        inner: &Node,
        filters: &[Option<Node>],
        boost: f32,
    ) -> Found {
        let sub = self.explain(inner, boost);
        if !sub.matched {
            return sub;
        }
        let sub_score = sub.explanation.value;
        let mut total = sub.explanation.clone();
        if !query.functions.is_empty() {
            let mut parts = Vec::new();
            let mut accumulated = ScoreModeAccum::new(query.score_mode);
            let mut matched_count = 0usize;
            for (function, filter) in query.functions.iter().zip(filters) {
                if filter.as_ref().is_some_and(|filter| !self.matches(filter)) {
                    continue;
                }
                let weight = f64::from(function.weight.unwrap_or(1.0));
                let (value_f64, part) = self.explain_function(function, &sub.explanation);
                accumulated.push_weighted(value_f64, weight);
                matched_count += 1;
                parts.push(match filter {
                    None => part,
                    Some(filter) => {
                        let name = function
                            .filter_name
                            .as_deref()
                            .filter(|n| !n.is_empty())
                            .map_or_else(String::new, |n| format!("(_name: {n})"));
                        ScoreExplanation::new(
                            part.value,
                            PRODUCT,
                            vec![
                                leaf(1.0, format!("match filter{name}: {}", filter.text())),
                                part,
                            ],
                        )
                    }
                });
            }
            let single = query.functions.len() == 1 && filters.iter().all(Option::is_none);
            let factor_f64 = accumulated.finish_f64();
            let factor = if matched_count == 0 {
                leaf(1.0, "No function matched")
            } else if single && parts.len() == 1 {
                parts.remove(0)
            } else {
                let mode = match query.score_mode {
                    ScoreMode::Multiply => "multiply",
                    ScoreMode::Sum => "sum",
                    ScoreMode::Avg => "avg",
                    ScoreMode::First => "first",
                    ScoreMode::Max => "max",
                    ScoreMode::Min => "min",
                };
                ScoreExplanation::new(
                    factor_f64 as f32,
                    format!("function score, score mode [{mode}]"),
                    parts,
                )
            };
            let max_boost = query.max_boost.unwrap_or(f32::MAX);
            let capped_f64 = factor_f64.min(f64::from(max_boost));
            let capped = ScoreExplanation::new(
                capped_f64 as f32,
                "min of:",
                vec![factor, leaf(max_boost, "maxBoost")],
            );
            let value = combine_boost_mode_f64(f64::from(sub_score), capped_f64, query.boost_mode);
            let text = match query.boost_mode {
                BoostMode::Replace => None,
                BoostMode::Multiply => Some(PRODUCT),
                BoostMode::Sum => Some("sum of"),
                BoostMode::Avg => Some("avg of"),
                BoostMode::Max => Some("max of:"),
                BoostMode::Min => Some("min of"),
            };
            total = match text {
                None => capped,
                Some(text) => ScoreExplanation::new(value, text, vec![sub.explanation, capped]),
            };
        }
        limited(total, query.min_score)
    }

    /// Value of one function for a document whose query scored `sub_score`.
    fn function_value(&self, kind: &ScoreFunctionKind, sub_score: f32) -> Option<f32> {
        self.run(Query::FunctionScore(FunctionScoreQuery {
            query: Box::new(Query::MatchAll(MatchAllQuery { boost: sub_score })),
            boost: 1.0,
            boost_mode: BoostMode::Replace,
            score_mode: ScoreMode::First,
            max_boost: None,
            min_score: None,
            functions: vec![ScoreFunction {
                filter: None,
                filter_name: None,
                weight: None,
                kind: Some(kind.clone()),
            }],
        }))
    }

    /// Value of one function in `f64` for a document whose query scored `sub_score`.
    fn function_value_f64(&self, kind: &ScoreFunctionKind, sub_score: f32) -> f64 {
        let rel = self.doc as usize % MICRO_BATCH_DOCS;
        let base = self.doc - rel as u32;
        let mut active = SelectionMask::new_empty();
        active.set(rel);
        let mut out = [1.0_f64; MICRO_BATCH_DOCS];
        match kind {
            ScoreFunctionKind::FieldValueFactor(fvf) => {
                if eval_fvf_window_f64(fvf, self.segment, self.sec, base, &active, &mut out).is_ok()
                {
                    out[rel]
                } else {
                    1.0
                }
            }
            ScoreFunctionKind::Decay(decay) => {
                if eval_decay_window_f64(decay, self.segment, self.sec, base, &active, &mut out)
                    .is_ok()
                {
                    out[rel]
                } else {
                    1.0
                }
            }
            ScoreFunctionKind::RandomScore(_) => {
                self.function_value(kind, sub_score).map_or(1.0, f64::from)
            }
            ScoreFunctionKind::ScriptScore(script) => {
                script_score_f64(script, self.segment, self.sec, self.doc, sub_score).unwrap_or(1.0)
            }
        }
    }

    fn script_value(&self, script: &ScriptSpec, sub_score: f32) -> Option<f32> {
        self.function_value(&ScoreFunctionKind::ScriptScore(script.clone()), sub_score)
    }

    fn explain_function(
        &self,
        function: &ScoreFunction,
        sub: &ScoreExplanation,
    ) -> (f64, ScoreExplanation) {
        let (raw, part) = match &function.kind {
            None => (
                1.0_f64,
                leaf(1.0, "constant score 1.0 - no function provided"),
            ),
            Some(kind) => {
                let raw = self.function_value_f64(kind, sub.value);
                let value = raw as f32;
                let node = match kind {
                    ScoreFunctionKind::RandomScore(f) => {
                        let seed = f
                            .seed
                            .unwrap_or(quorix_query::function_score::DEFAULT_RANDOM_SEED);
                        leaf(
                            value,
                            format!(
                                "random score function (seed: {}, field: {})",
                                seed as i32,
                                f.field.as_deref().unwrap_or("null")
                            ),
                        )
                    }
                    ScoreFunctionKind::FieldValueFactor(f) => leaf(value, field_factor_text(f)),
                    ScoreFunctionKind::Decay(f) => ScoreExplanation::new(
                        value,
                        format!("Function for field {}:", f.field),
                        vec![leaf(value, self.decay_text(f))],
                    ),
                    ScoreFunctionKind::ScriptScore(script) => explain_script(value, script, sub),
                };
                (raw, node)
            }
        };
        match function.weight {
            None => (raw, part),
            Some(weight) => {
                let weighted = raw * f64::from(weight);
                (
                    weighted,
                    ScoreExplanation::new(
                        weighted as f32,
                        "product of:",
                        vec![part, leaf(weight, "weight")],
                    ),
                )
            }
        }
    }

    fn decay_text(&self, f: &DecayFunction) -> String {
        let mode = match f.multi_value_mode {
            MultiValueMode::Min => "MIN",
            MultiValueMode::Max => "MAX",
            MultiValueMode::Avg => "AVG",
            MultiValueMode::Sum => "SUM",
        };
        let offset = double(f.offset);
        let distance = if let Some(origin) = &f.geo_origin {
            let values: Vec<String> = self
                .points(&f.field)
                .into_iter()
                .map(|(lat, lon)| {
                    format!(
                        "Math.max(arcDistance({}, {}(=doc value),{}, {}(=origin)) - \
                         {offset}(=offset), 0)",
                        double(lat),
                        double(lon),
                        double(origin.lat),
                        double(origin.lon)
                    )
                })
                .collect();
            if values.is_empty() {
                format!("{mode} of: [0.0]")
            } else {
                format!("{mode} of: [{}]", values.join(", "))
            }
        } else {
            let values: Vec<String> = self
                .numbers(&f.field)
                .into_iter()
                .map(|value| {
                    let value = match value {
                        ExactNumber::Long(value) => value as f64,
                        ExactNumber::Double(value) => value,
                    };
                    format!(
                        "Math.max(Math.abs({}(=doc value) - {}(=origin))) - {offset}(=offset), 0)",
                        double(value),
                        double(f.origin)
                    )
                })
                .collect();
            if values.is_empty() {
                format!("{mode}[0.0]")
            } else {
                format!("{mode}[{}]", values.join(", "))
            }
        };
        match f.kind {
            DecayKind::Gauss => {
                let scale = 0.5 * f.scale.powi(2) / f.decay.ln();
                format!("exp(-0.5*pow({distance},2.0)/{})", double(-scale))
            }
            DecayKind::Exp => {
                format!("exp(- {distance} * {})", double(-(f.decay.ln() / f.scale)))
            }
            DecayKind::Linear => {
                let scale = double(f.scale / (1.0 - f.decay));
                format!("max(0.0, (({scale} - {distance})/{scale})")
            }
        }
    }

    fn explain_script_score(&self, query: &ScriptScoreQuery, inner: &Node, boost: f32) -> Found {
        let sub = self.explain(inner, 1.0);
        if !sub.matched {
            return sub;
        }
        let value = self
            .run(Query::ScriptScore(ScriptScoreQuery {
                query: Box::new(Query::MatchAll(MatchAllQuery {
                    boost: sub.explanation.value,
                })),
                script: query.script.clone(),
                min_score: None,
                boost: 1.0,
            }))
            .unwrap_or_default();
        let mut total = explain_script(value, &query.script, &sub.explanation);
        if boost != 1.0 {
            total = ScoreExplanation::new(
                value * boost,
                "Boosted score, product of:",
                vec![leaf(boost, "boost"), total],
            );
        }
        limited(total, query.min_score)
    }

    fn explain_sltr(&self, query: &SltrQuery, features: &[Option<Node>], boost: f32) -> Found {
        let mut feature_values = vec![f32::NAN; query.model.features.len()];
        let mut details = Vec::with_capacity(query.model.features.len());
        for (at, (feature, node)) in query.model.features.iter().zip(features).enumerate() {
            if let Some(node) = node {
                if matches!(node, Node::Hidden) {
                    details.push(leaf(0.0, SUPPRESSED));
                    continue;
                }
                let sub = self.explain(node, 1.0);
                let factor = if feature.is_script { 1.0 } else { boost };
                if sub.matched {
                    feature_values[at] = sub.explanation.value * factor;
                }
                details.push(ScoreExplanation::new(
                    sub.explanation.value,
                    format!("Feature {at}({})", feature.name),
                    vec![sub.explanation],
                ));
            } else if let Some(expr) = &feature.derived {
                let val = expr.eval(&feature_values[..at]);
                feature_values[at] = val;
                details.push(leaf(
                    if val.is_finite() { val } else { 0.0 },
                    format!("Feature {at}({}) [derived]", feature.name),
                ));
            } else {
                details.push(leaf(
                    0.0,
                    format!("Feature {at}({}) [inactive]", feature.name),
                ));
            }
        }
        let raw = query.model.ranker.score(&feature_values);
        matched(
            raw,
            format!(
                "sltr(model={:?}, featureset={:?}, boost={})",
                query.request.model, query.request.featureset, boost
            ),
            details,
        )
    }

    fn explain_nested(&self, query: &NestedQuery, inner: &Node, boost: f32) -> Found {
        if matches!(inner, Node::Hidden) {
            return no_match(SUPPRESSED, Vec::new());
        }
        let children = nested_children(
            query,
            self.plan,
            self.segment,
            self.sec,
            self.analyzers,
            self.doc,
        )
        .unwrap_or_default();
        let Some(first) = children.first().copied() else {
            return no_match("Not a match", Vec::new());
        };
        let min = query.score_mode == NestedScoreMode::Min;
        let shown = children.iter().copied().fold(first, |best, child| {
            let better = if min {
                child.1 < best.1
            } else {
                child.1 > best.1
            };
            if better { child } else { best }
        });
        let child = Explainer {
            doc: shown.0,
            runs: RefCell::default(),
            ..*self
        };
        let part = if query.score_mode == NestedScoreMode::None {
            constant(
                &format!("ConstantScore({})", inner.text()),
                0.0,
                true,
                shown.0,
            )
        } else {
            child.explain(inner, boost)
        };
        let mut run = query.clone();
        run.boost = boost;
        let mode = match query.score_mode {
            NestedScoreMode::Avg => "Avg",
            NestedScoreMode::Sum => "Total",
            NestedScoreMode::Min => "Min",
            NestedScoreMode::Max => "Max",
            NestedScoreMode::None => "None",
        };
        matched(
            self.run(Query::Nested(run)).unwrap_or_default(),
            format!(
                "Score based on {} child docs in range from {} to {}, using score mode {mode}",
                children.len(),
                first.0,
                self.doc.saturating_sub(1)
            ),
            vec![part.explanation],
        )
    }

    /// `GlobalOrdinalsWithScoreQuery`: the document names the parent, or is the parent.
    fn explain_join(
        &self,
        query: Query,
        parent: &str,
        parents_match: bool,
        scored: bool,
        boost: f32,
    ) -> Found {
        let parts = join_parts(self.segment, self.sec, self.doc, "").unwrap_or_default();
        let value = if parts.relation.as_deref() == Some(parent) {
            self.segment
                .primary_id_for_doc(self.doc, self.sec)
                .map(str::to_owned)
        } else if parts.parent_relation.as_deref() == Some(parent) || !parents_match {
            parts.parent_id
        } else {
            None
        };
        let boost_suffix = if scored && boost != 1.0 {
            format!("^{}", float(boost))
        } else {
            String::new()
        };
        match (self.run(query), value) {
            (Some(score), Some(value)) => matched(
                score,
                format!("A match, join value {value}{boost_suffix}"),
                Vec::new(),
            ),
            (Some(score), None) => matched(score, "A match", Vec::new()),
            (None, Some(value)) => no_match(format!("Not a match, join value {value}"), Vec::new()),
            (None, None) => no_match("Not a match", Vec::new()),
        }
    }
}

impl Node {
    /// Parent relation of a join query.
    fn join_parent(&self) -> String {
        match self {
            Self::HasChild { join, .. } | Self::HasParent { join, .. } => join
                .0
                .split_once('#')
                .map_or_else(String::new, |(_, parent)| parent.to_owned()),
            _ => String::new(),
        }
    }
}

/// A score below `min_score` is no match.
fn limited(explanation: ScoreExplanation, min_score: Option<f32>) -> Found {
    match min_score {
        Some(min) if min > explanation.value => no_match(
            format!(
                "Score value is too low, expected at least {} but got {}",
                float(min),
                float(explanation.value)
            ),
            vec![explanation],
        ),
        _ => Found {
            matched: true,
            explanation,
        },
    }
}

fn explain_script(value: f32, script: &ScriptSpec, sub: &ScoreExplanation) -> ScoreExplanation {
    let details = if script.source.contains("_score") {
        vec![ScoreExplanation::new(
            sub.value,
            "_score: ",
            vec![sub.clone()],
        )]
    } else {
        Vec::new()
    };
    ScoreExplanation::new(
        value,
        format!(
            "script score function, computed with script:\"{}\"",
            script_text(script)
        ),
        details,
    )
}

fn field_factor_text(f: &FieldValueFactorFunction) -> String {
    let modifier = match f.modifier {
        FieldValueFactorModifier::None => "none",
        FieldValueFactorModifier::Log => "log",
        FieldValueFactorModifier::Log1p => "log1p",
        FieldValueFactorModifier::Log2p => "log2p",
        FieldValueFactorModifier::Ln => "ln",
        FieldValueFactorModifier::Ln1p => "ln1p",
        FieldValueFactorModifier::Ln2p => "ln2p",
        FieldValueFactorModifier::Square => "square",
        FieldValueFactorModifier::Sqrt => "sqrt",
        FieldValueFactorModifier::Reciprocal => "reciprocal",
    };
    let missing = f
        .missing
        .map(|missing| format!("?:{}", double(missing)))
        .unwrap_or_default();
    format!(
        "field value function: {modifier}(doc['{}'].value{missing} * factor={})",
        f.field,
        float(f.factor as f32)
    )
}
