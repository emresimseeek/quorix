//! Unit tests for `Query::Sltr` explanations and Lucene query text.

#![deny(unsafe_code)]

use std::sync::{Arc, Mutex};

use quorix_common::{FlsPolicy, IndexMapping, SecurityContext, SegmentUlid};
use quorix_index::{QsegReader, QsegSegmentReader, QsegWriter, SegmentReader};
use quorix_query::sltr::{DerivedExpr, Ranker, SltrFeature, SltrModel, SltrQuery, SltrRequest};
use quorix_query::{
    AnalyzerRegistry, MatchAllQuery, MatchNoneQuery, PreparedShardPlan, Query, TermQuery, TermValue,
};
use quorix_search::explain_hit;
use quorix_search::lucene::query_text;

fn empty_segment(doc_count: u32) -> Arc<dyn SegmentReader> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&78_001_u64.to_be_bytes());
    let qseg = QsegWriter::new(SegmentUlid::from_bytes(bytes), doc_count).expect("QsegWriter::new");
    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

#[derive(Debug)]
struct RecordingRanker {
    intercept: f32,
    seen: Mutex<Option<Vec<f32>>>,
}

impl RecordingRanker {
    fn new(intercept: f32) -> Self {
        Self {
            intercept,
            seen: Mutex::new(None),
        }
    }
}

impl Ranker for RecordingRanker {
    fn score(&self, features: &[f32]) -> f32 {
        *self.seen.lock().expect("lock") = Some(features.to_vec());
        self.intercept
            + features
                .iter()
                .filter(|v| v.is_finite())
                .copied()
                .sum::<f32>()
    }
}

#[derive(Debug)]
struct DoubleFirst;

impl DerivedExpr for DoubleFirst {
    fn eval(&self, features: &[f32]) -> f32 {
        features[0] * 2.0
    }
}

fn prepare(
    query: &Query,
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> PreparedShardPlan {
    PreparedShardPlan::prepare_unfolded(query, &[seg], &[seg], sec, analyzers, Default::default())
        .expect("prepare")
}

#[test]
fn sltr_explain_records_active_zero_boost_unmatched_derived_and_inactive_features() {
    let seg = empty_segment(1);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let ranker = Arc::new(RecordingRanker::new(0.5));
    let model = Arc::new(SltrModel {
        features: vec![
            SltrFeature {
                name: "matched".to_owned(),
                query: Some(Query::MatchAll(MatchAllQuery { boost: 1.5 })),
                derived: None,
                is_script: false,
            },
            SltrFeature {
                name: "zero_match".to_owned(),
                query: Some(Query::MatchAll(MatchAllQuery { boost: 0.0 })),
                derived: None,
                is_script: false,
            },
            SltrFeature {
                name: "missing".to_owned(),
                query: Some(Query::MatchNone(MatchNoneQuery)),
                derived: None,
                is_script: false,
            },
            SltrFeature {
                name: "doubled".to_owned(),
                query: None,
                derived: Some(Arc::new(DoubleFirst)),
                is_script: false,
            },
            SltrFeature {
                name: "off".to_owned(),
                query: None,
                derived: None,
                is_script: false,
            },
        ],
        ranker: Arc::clone(&ranker) as Arc<dyn Ranker>,
    });
    let query = Query::Sltr(SltrQuery {
        request: SltrRequest {
            model: Some("m1".to_owned()),
            featureset: Some("fs1".to_owned()),
            ..SltrRequest::default()
        },
        model,
        boost: 2.0,
        name: None,
    });

    assert_eq!(
        query_text(
            &query,
            &IndexMapping::default(),
            &[seg.as_ref()],
            &sec,
            &analyzers,
        ),
        r#"(sltr(model=Some("m1"), featureset=Some("fs1")))^2.0"#
    );

    let plan = prepare(&query, seg.as_ref(), &sec, &analyzers);
    let expected_score = 0.5 + 3.0 + 0.0 + 6.0;
    let exp = explain_hit(&plan, seg.as_ref(), 0, expected_score, &sec, &analyzers);

    assert_eq!(exp.value, expected_score);
    assert_eq!(
        exp.description,
        r#"sltr(model=Some("m1"), featureset=Some("fs1"), boost=2)"#
    );
    assert_eq!(exp.details.len(), 5);
    assert_eq!(exp.details[0].description, "Feature 0(matched)");
    assert_eq!(exp.details[0].value, 1.5);
    assert_eq!(exp.details[1].description, "Feature 1(zero_match)");
    assert_eq!(exp.details[1].value, 0.0);
    assert_eq!(exp.details[2].description, "Feature 2(missing)");
    assert_eq!(exp.details[2].value, 0.0);
    assert_eq!(exp.details[3].description, "Feature 3(doubled) [derived]");
    assert_eq!(exp.details[3].value, 6.0);
    assert_eq!(exp.details[4].description, "Feature 4(off) [inactive]");
    assert_eq!(exp.details[4].value, 0.0);

    let seen = ranker.seen.lock().expect("lock").clone().expect("seen");
    assert_eq!(seen[0], 3.0);
    assert_eq!(seen[1], 0.0);
    assert!(
        seen[2].is_nan(),
        "unmatched feature must stay NaN: {seen:?}"
    );
    assert_eq!(seen[3], 6.0);
    assert!(seen[4].is_nan(), "inactive feature must stay NaN: {seen:?}");
}

#[test]
fn sltr_explain_suppresses_hidden_feature_and_leaves_slot_nan() {
    let seg = empty_segment(1);
    let sec = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".into()]));
    let analyzers = AnalyzerRegistry::with_builtins();
    let ranker = Arc::new(RecordingRanker::new(1.0));
    let model = Arc::new(SltrModel {
        features: vec![SltrFeature {
            name: "secret_feature".to_owned(),
            query: Some(Query::Term(TermQuery {
                doc_freq: None,
                field: "secret".to_owned(),
                value: TermValue::String("hidden_value".to_owned()),
                boost: 1.0,
            })),
            derived: None,
            is_script: false,
        }],
        ranker: Arc::clone(&ranker) as Arc<dyn Ranker>,
    });
    let query = Query::Sltr(SltrQuery {
        request: SltrRequest {
            model: Some("m_sec".to_owned()),
            featureset: Some("fs_sec".to_owned()),
            ..SltrRequest::default()
        },
        model,
        boost: 1.0,
        name: None,
    });

    let plan = prepare(&query, seg.as_ref(), &sec, &analyzers);
    let exp = explain_hit(&plan, seg.as_ref(), 0, 1.0, &sec, &analyzers);
    let json = sonic_rs::to_string(&exp).expect("json");
    let text = query_text(
        &query,
        &IndexMapping::default(),
        &[seg.as_ref()],
        &sec,
        &analyzers,
    );
    assert!(
        exp.details[0]
            .description
            .contains("restricted field (suppressed by security policy)")
    );
    for forbidden in ["secret", "secret_feature", "hidden_value"] {
        assert!(!json.contains(forbidden), "{forbidden} leaked in {json}");
        assert!(!text.contains(forbidden), "{forbidden} leaked in {text}");
    }
    let seen = ranker.seen.lock().expect("lock").clone().expect("seen");
    assert!(seen[0].is_nan(), "hidden feature must stay NaN: {seen:?}");
}

#[test]
fn sltr_explain_zero_boost_keeps_ranker_intercept() {
    let seg = empty_segment(1);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let ranker = Arc::new(RecordingRanker::new(5.0));
    let model = Arc::new(SltrModel {
        features: vec![SltrFeature {
            name: "matched".to_owned(),
            query: Some(Query::MatchAll(MatchAllQuery { boost: 3.0 })),
            derived: None,
            is_script: false,
        }],
        ranker: Arc::clone(&ranker) as Arc<dyn Ranker>,
    });
    let query = Query::Sltr(SltrQuery {
        request: SltrRequest {
            model: Some("m0".to_owned()),
            featureset: None,
            ..SltrRequest::default()
        },
        model,
        boost: 0.0,
        name: None,
    });

    let plan = prepare(&query, seg.as_ref(), &sec, &analyzers);
    let exp = explain_hit(&plan, seg.as_ref(), 0, 5.0, &sec, &analyzers);
    assert_eq!(exp.value, 5.0);
    assert_eq!(
        exp.description,
        r#"sltr(model=Some("m0"), featureset=None, boost=0)"#
    );
    assert_eq!(exp.details.len(), 1);
    let seen = ranker.seen.lock().expect("lock").clone().expect("seen");
    assert_eq!(seen[0], 0.0);
}

#[test]
fn sltr_script_feature_ignores_boost_during_eval_and_explain() {
    let seg = empty_segment(1);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let ranker = Arc::new(RecordingRanker::new(0.0));
    let model = Arc::new(SltrModel {
        features: vec![
            SltrFeature {
                name: "query_feat".to_owned(),
                query: Some(Query::MatchAll(MatchAllQuery { boost: 1.5 })),
                derived: None,
                is_script: false,
            },
            SltrFeature {
                name: "script_feat".to_owned(),
                query: Some(Query::MatchAll(MatchAllQuery { boost: 3.0 })),
                derived: None,
                is_script: true,
            },
        ],
        ranker: Arc::clone(&ranker) as Arc<dyn Ranker>,
    });
    let query = Query::Sltr(SltrQuery {
        request: SltrRequest {
            model: Some("m_script".to_owned()),
            featureset: Some("fs".to_owned()),
            ..SltrRequest::default()
        },
        model,
        boost: 2.0,
        name: None,
    });

    let plan = prepare(&query, seg.as_ref(), &sec, &analyzers);
    let mut got = None;
    plan.eval_segment_window_range_public(
        seg.as_ref(),
        0,
        0,
        1,
        &sec,
        &analyzers,
        &quorix_common::CancellationToken::new(),
        true,
        |_, mask, scores| {
            if mask.is_set(0) {
                got = Some(scores.0[0]);
            }
            Ok(())
        },
    )
    .expect("eval");
    // Query feature scales by boost (1.5 * 2.0 = 3.0); script feature stays 3.0; sum is 6.0.
    assert_eq!(got, Some(6.0));
    let seen = ranker.seen.lock().expect("lock").clone().expect("seen");
    assert_eq!(seen, vec![3.0, 3.0]);

    let logged = PreparedShardPlan::eval_sltr_features(
        match &query {
            Query::Sltr(q) => q,
            _ => unreachable!(),
        },
        &[seg.as_ref()],
        &[(0, 0)],
        &sec,
        &analyzers,
        &quorix_common::CancellationToken::new(),
    )
    .expect("eval_sltr_features");
    assert_eq!(logged, vec![vec![3.0, 3.0]]);

    let exp = explain_hit(&plan, seg.as_ref(), 0, 6.0, &sec, &analyzers);
    assert_eq!(exp.value, 6.0);
    let seen = ranker.seen.lock().expect("lock").clone().expect("seen");
    assert_eq!(seen, vec![3.0, 3.0]);
}
