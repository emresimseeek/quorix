//! Phrase clauses of a lenient query on a text field that was indexed without positions: the
//! clause is dropped (matches nothing), where a strict query fails.

use quorix_analysis::AnalyzerRegistry;
use quorix_common::SecurityContext;
use quorix_index::SegmentReader;

use crate::dsl::Query;
use crate::multi_field::{analyze_token_counts, resolve_field_analyzer};

fn lacks_positions(field: &str, segments: &[&dyn SegmentReader], sec: &SecurityContext) -> bool {
    segments.iter().any(|segment| {
        segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.field_info(fid, sec))
            .is_some_and(|info| info.indexed && info.field_type == "text" && !info.has_positions)
    })
}

fn is_phrase_of_many(
    field: &str,
    text: &str,
    analyzer: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> bool {
    let name = resolve_field_analyzer(field, analyzer, segments, sec);
    analyze_token_counts(analyzers, &name, text)
        .map(|tokens| tokens.iter().map(|(_, n)| u64::from(*n)).sum::<u64>() > 1)
        .unwrap_or(false)
}

/// Replaces the phrase clauses of `query` that cannot run for lack of positions by `match_none`.
#[must_use]
pub(crate) fn drop_positionless_phrases(
    mut query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Query {
    drop_in(&mut query, segments, sec, analyzers);
    query
}

fn drop_in(
    query: &mut Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) {
    let positionless = match query {
        Query::MatchPhrase(q) => {
            lacks_positions(&q.field, segments, sec)
                && is_phrase_of_many(
                    &q.field,
                    &q.query,
                    q.analyzer.as_deref(),
                    segments,
                    sec,
                    analyzers,
                )
        }
        Query::MatchPhrasePrefix(q) => {
            lacks_positions(&q.field, segments, sec)
                && is_phrase_of_many(
                    &q.field,
                    &q.query,
                    q.analyzer.as_deref(),
                    segments,
                    sec,
                    analyzers,
                )
        }
        Query::Bool(q) => {
            for c in q
                .must
                .iter_mut()
                .chain(&mut q.filter)
                .chain(&mut q.should)
                .chain(&mut q.must_not)
            {
                drop_in(c, segments, sec, analyzers);
            }
            false
        }
        Query::DisMax(q) => {
            for c in &mut q.queries {
                drop_in(c, segments, sec, analyzers);
            }
            false
        }
        Query::ConstantScore(q) => {
            drop_in(&mut q.filter, segments, sec, analyzers);
            false
        }
        Query::Boosting(q) => {
            drop_in(&mut q.positive, segments, sec, analyzers);
            drop_in(&mut q.negative, segments, sec, analyzers);
            false
        }
        _ => false,
    };
    if positionless {
        *query = Query::match_none();
    }
}
