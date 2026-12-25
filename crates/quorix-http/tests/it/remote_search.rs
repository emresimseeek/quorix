//! Contexts, merge and messages of a search over several nodes.

use std::time::{Duration, Instant};

use quorix_common::{QuorixError, Tenant};
use quorix_http::remote_search::{
    ContextOwner, Contexts, FetchStep, MAX_CONTEXTS, MergeSpec, QueryReply, QueryStep, WireHit,
    WireValue, decode, merge,
};
use quorix_query::{TotalHitsRelation, TrackTotalHits};

const KEEP: Duration = Duration::from_secs(300);

fn missing(result: Result<u32, QuorixError>) -> String {
    match result {
        Err(err @ QuorixError::ResourceNotFound { .. }) => err.to_string(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_context_is_its_owners_alone() {
    let contexts = Contexts::default();
    let now = Instant::now();
    let tenant_a = Tenant::Custom("tenant-a".to_owned());
    let tenant_b = Tenant::Custom("tenant-b".to_owned());
    let owner = |user, tenant, security_epoch, node| ContextOwner {
        user,
        tenant,
        security_epoch,
        node,
    };
    let id = contexts
        .open(owner("ann", &tenant_a, 3, "node-1"), KEEP, now, 7_u32)
        .unwrap();
    let unknown =
        missing(contexts.take(&"0".repeat(32), owner("ann", &tenant_a, 3, "node-1"), now));
    for (user, tenant, epoch, node) in [
        ("eve", &tenant_a, 3, "node-1"),
        ("ann", &tenant_b, 3, "node-1"),
        ("ann", &Tenant::Private, 3, "node-1"),
        ("ann", &tenant_a, 4, "node-1"),
        ("ann", &tenant_a, 3, "node-2"),
        ("", &Tenant::Global, 0, ""),
    ] {
        // A stranger or stale security scope learns no more than from an unknown id.
        let refused = missing(contexts.take(&id, owner(user, tenant, epoch, node), now));
        assert_eq!(refused.replace(&id, &"0".repeat(32)), unknown);
    }
    assert_eq!(
        contexts
            .take(&id, owner("ann", &tenant_a, 3, "node-1"), now)
            .unwrap(),
        7
    );
    missing(contexts.take(&id, owner("ann", &tenant_a, 3, "node-1"), now));
    missing(contexts.take("not an id", owner("ann", &tenant_a, 3, "node-1"), now));
}

#[test]
fn a_context_ends_with_its_time() {
    let contexts = Contexts::default();
    let now = Instant::now();
    let owner = ContextOwner {
        user: "ann",
        tenant: &Tenant::Global,
        security_epoch: 0,
        node: "node-1",
    };
    let id = contexts.open(owner, KEEP, now, 1_u32).unwrap();
    contexts.open(owner, KEEP * 2, now, 2_u32).unwrap();
    missing(contexts.take(&id, owner, now + KEEP));
    contexts.sweep(now + KEEP);
    assert_eq!(contexts.len(), 1);
    contexts.sweep(now + KEEP * 2);
    assert!(contexts.is_empty());
}

#[test]
fn a_node_holds_a_limited_number_of_contexts() {
    let contexts = Contexts::default();
    let now = Instant::now();
    let owner = ContextOwner {
        user: "ann",
        tenant: &Tenant::Global,
        security_epoch: 0,
        node: "node-1",
    };
    for _ in 0..MAX_CONTEXTS {
        contexts.open(owner, KEEP, now, 0_u32).unwrap();
    }
    let full = contexts.open(owner, KEEP, now, 0_u32);
    assert!(matches!(full, Err(QuorixError::RejectedExecution { .. })));
    // The ones whose time has passed make room.
    contexts.open(owner, KEEP, now + KEEP, 0_u32).unwrap();
    assert_eq!(contexts.len(), 1);
}

#[test]
fn query_reply_without_suggest_decodes_cleanly() {
    let raw = br#"{"context":null,"hits":[],"total":1,"total_is_lower":false,"max_score":null,"timed_out":false,"shards":{}}"#;
    let reply = QueryReply::read(raw).unwrap();
    assert!(reply.suggest.is_none());
    assert_eq!(reply.total, 1);
}

#[test]
fn damaged_messages_are_refused() {
    let good = br#"{"body":"{}","indices":["a"],"several":true,"now":0}"#;
    assert!(decode::<QueryStep>(good).is_ok());
    for cut in 0..good.len() {
        assert!(decode::<QueryStep>(&good[..cut]).is_err(), "{cut}");
    }
    for bad in [
        &b"\xff\xfe"[..],
        br#"{"context":"1","hits":[-1]}"#,
        br#"{"context":"1","hits":[4294967296]}"#,
        br#"{"context":1,"hits":[]}"#,
    ] {
        assert!(decode::<FetchStep>(bad).is_err());
    }
}

fn hit(index: &str, score: f32, sort: &[i64]) -> WireHit {
    WireHit {
        index: index.to_owned(),
        shard: 0,
        score: score.to_bits(),
        sort: sort.iter().map(|v| WireValue::I(*v)).collect(),
        group: None,
    }
}

fn reply(hits: Vec<WireHit>, total: u64) -> QueryReply {
    QueryReply {
        context: None,
        scroll: None,
        max_score: hits.first().map(|h| h.score),
        hits,
        total,
        total_is_lower: false,
        timed_out: false,
        terminated_early: false,
        shards: serde_json::value::RawValue::from_string("{}".to_owned()).unwrap(),
        profile: None,
        aggs: None,
        suggest: None,
        hybrid_subqueries: None,
    }
}

fn spec(from: usize, size: usize) -> MergeSpec {
    MergeSpec {
        from,
        size,
        sort: Vec::new(),
        rescored: false,
        track_total_hits: TrackTotalHits::Count(10_000),
        terminate_after: None,
    }
}

fn order(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

#[test]
fn equal_scores_keep_the_order_of_the_indices_whoever_answers_first() {
    let names = order(&["a", "b", "c"]);
    let first = reply(vec![hit("c", 2.0, &[]), hit("a", 1.0, &[])], 2);
    let second = reply(vec![hit("b", 1.0, &[]), hit("b", 1.0, &[])], 2);
    for replies in [[&first, &second], [&second, &first]] {
        let merged = merge(&spec(0, 10), &names, &replies);
        let shown: Vec<(&str, u32)> = merged
            .page
            .iter()
            .map(|w| (replies[w.part].hits[w.hit as usize].index.as_str(), w.hit))
            .collect();
        assert_eq!(shown[0].0, "c");
        assert_eq!(shown[1].0, "a");
        assert_eq!((shown[2].0, shown[3].0), ("b", "b"));
        assert!(shown[2].1 < shown[3].1);
        assert_eq!(merged.total.value, 4);
        assert_eq!(merged.max_score, Some(2.0));
    }
}

#[test]
fn a_group_is_shown_once_and_the_page_is_cut_after_that() {
    let names = order(&["a", "b"]);
    let group = |mut hit: WireHit, value: u8| {
        hit.group = Some(vec![value]);
        hit
    };
    let first = reply(
        vec![group(hit("a", 3.0, &[]), 1), group(hit("a", 1.0, &[]), 2)],
        2,
    );
    let second = reply(
        vec![group(hit("b", 2.0, &[]), 1), group(hit("b", 0.5, &[]), 3)],
        2,
    );
    let merged = merge(&spec(1, 5), &names, &[&first, &second]);
    let shown: Vec<(usize, u32)> = merged.page.iter().map(|w| (w.part, w.hit)).collect();
    assert_eq!(shown, [(0, 1), (1, 1)]);
}

#[test]
fn totals_stop_where_the_request_says() {
    let names = order(&["a", "b"]);
    let first = reply(vec![hit("a", 1.0, &[]), hit("a", 1.0, &[])], 5);
    let second = reply(vec![hit("b", 1.0, &[])], 5);
    let mut limited = spec(0, 10);
    limited.track_total_hits = TrackTotalHits::Count(4);
    let merged = merge(&limited, &names, &[&first, &second]);
    assert_eq!(merged.total.value, 4);
    assert_eq!(merged.total.relation, TotalHitsRelation::Gte);
    assert!(!merged.terminated_early);

    let mut stopped = spec(0, 10);
    stopped.terminate_after = Some(2);
    let merged = merge(&stopped, &names, &[&first, &second]);
    assert_eq!((merged.total.value, merged.page.len()), (2, 2));
    assert!(merged.terminated_early);
}

#[test]
fn max_score_ignores_nan_in_any_reply_order() {
    let names = order(&["a", "b"]);
    let mut nan = reply(Vec::new(), 1);
    nan.max_score = Some(f32::NAN.to_bits());
    let mut finite = reply(Vec::new(), 1);
    finite.max_score = Some(1.5_f32.to_bits());
    for replies in [[&nan, &finite], [&finite, &nan]] {
        let merged = merge(&spec(0, 10), &names, &replies);
        assert_eq!(merged.max_score, Some(1.5));
    }
}

#[test]
fn global_dfs_stats_merge_is_order_independent_and_round_trips() {
    use quorix_query::{GlobalDfsStats, GlobalFieldStats, GlobalTermEntry, GlobalTermKeyStats};

    let mut a = GlobalDfsStats {
        max_doc: 10,
        root_doc_count: 8,
        fields: Default::default(),
        terms: vec![GlobalTermKeyStats {
            field: "body".to_owned(),
            term: b"rust".to_vec(),
            stats: GlobalTermEntry {
                text_doc_freq: 3,
                text_total_term_freq: 5,
                const_doc_freq: 0,
                const_total_term_freq: 0,
            },
        }],
    };
    a.fields.insert(
        "body".to_owned(),
        GlobalFieldStats {
            text_doc_count: 8,
            text_sum_total_term_freq: 40,
            has_text: true,
            has_text_bm25: true,
            has_bm25_stats: true,
            ..GlobalFieldStats::default()
        },
    );
    let mut b = GlobalDfsStats {
        max_doc: 5,
        root_doc_count: 5,
        fields: Default::default(),
        terms: vec![
            GlobalTermKeyStats {
                field: "body".to_owned(),
                term: b"rust".to_vec(),
                stats: GlobalTermEntry {
                    text_doc_freq: 1,
                    text_total_term_freq: 2,
                    const_doc_freq: 2,
                    const_total_term_freq: 2,
                },
            },
            GlobalTermKeyStats {
                field: "body".to_owned(),
                term: b"go".to_vec(),
                stats: GlobalTermEntry {
                    text_doc_freq: 0,
                    text_total_term_freq: 0,
                    const_doc_freq: 1,
                    const_total_term_freq: 1,
                },
            },
        ],
    };
    b.fields.insert(
        "body".to_owned(),
        GlobalFieldStats {
            const_doc_count: 5,
            const_sum_total_term_freq: 5,
            has_constant: true,
            has_bm25_stats: true,
            ..GlobalFieldStats::default()
        },
    );

    let mut ab = GlobalDfsStats::default();
    ab.merge_node(&a);
    ab.merge_node(&b);
    let mut ba = GlobalDfsStats::default();
    ba.merge_node(&b);
    ba.merge_node(&a);
    assert_eq!(ab, ba);
    assert_eq!(ab.max_doc, 15);
    assert_eq!(ab.root_doc_count, 13);
    assert_eq!(ab.fields["body"].text_doc_count, 8);
    assert_eq!(ab.fields["body"].const_doc_count, 5);
    assert!(ab.fields["body"].has_text && ab.fields["body"].has_constant);

    let encoded = serde_json::to_vec(&ab).unwrap();
    let decoded: GlobalDfsStats = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, ab);

    let step = QueryStep {
        body: "{}".to_owned(),
        indices: vec!["a".to_owned()],
        several: true,
        named_scores: false,
        now: 0,
        global_stats: Some(ab.clone()),
        hybrid_fetch_depth: None,
        units: std::collections::BTreeMap::new(),
        shard_bases: std::collections::BTreeMap::new(),
        slice_shards: std::collections::BTreeMap::new(),
        total_shards: None,
        index_filters: None,
    };
    let wire = serde_json::to_vec(&step).unwrap();
    let round: QueryStep = decode(&wire).unwrap();
    assert_eq!(round.global_stats, Some(ab));
}

#[test]
fn hybrid_merge_normalizes_globally_in_every_reply_order() {
    use quorix_http::remote_search::{HybridMergeSpec, HybridSubHit, merge_hybrid};
    use quorix_query::{CombinationTechnique, HybridFusionConfig, NormalizationTechnique};

    let names = order(&["a", "b"]);
    let mut node_a = reply(Vec::new(), 0);
    node_a.hybrid_subqueries = Some(vec![
        vec![HybridSubHit {
            index: "a".to_owned(),
            shard: 0,
            score: 10.0_f64.to_bits(),
            candidate: 0,
            sort: Vec::new(),
            group: None,
        }],
        vec![HybridSubHit {
            index: "a".to_owned(),
            shard: 0,
            score: 2.0_f64.to_bits(),
            candidate: 0,
            sort: Vec::new(),
            group: None,
        }],
    ]);
    let mut node_b = reply(Vec::new(), 0);
    node_b.hybrid_subqueries = Some(vec![
        vec![HybridSubHit {
            index: "b".to_owned(),
            shard: 0,
            score: 0.0_f64.to_bits(),
            candidate: 0,
            sort: Vec::new(),
            group: None,
        }],
        vec![HybridSubHit {
            index: "b".to_owned(),
            shard: 0,
            score: 10.0_f64.to_bits(),
            candidate: 0,
            sort: Vec::new(),
            group: None,
        }],
    ]);
    let spec = HybridMergeSpec {
        from: 0,
        size: 10,
        num_queries: 2,
        fetch_depth: 10,
        fusion: HybridFusionConfig::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean {
                weights: Some(vec![0.5, 0.5]),
            },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        },
        boost: 1.0,
        min_score: None,
        sort: Vec::new(),
        track_scores: false,
        track_total_hits: TrackTotalHits::Accurate,
        terminate_after: None,
    };
    let ab = merge_hybrid(&spec, &names, &[&node_a, &node_b]).unwrap();
    let ba = merge_hybrid(&spec, &names, &[&node_b, &node_a]).unwrap();
    let key = |m: &quorix_http::remote_search::MergedHybrid,
               replies: &[&QueryReply]|
     -> Vec<(String, u32, u32)> {
        m.merged
            .page
            .iter()
            .zip(&m.scores)
            .map(|(w, &s)| {
                let idx = replies[w.part].hybrid_subqueries.as_ref().unwrap()[0][0]
                    .index
                    .clone();
                (idx, w.hit, s)
            })
            .collect()
    };
    assert_eq!(key(&ab, &[&node_a, &node_b]), key(&ba, &[&node_b, &node_a]));
    // Both docs score 0.5005 after global min-max (a: 1.0 and 0.001, b: 0.001 and 1.0); index "a" wins tie.
    assert_eq!(key(&ab, &[&node_a, &node_b])[0].0, "a");
    assert_eq!(key(&ab, &[&node_a, &node_b])[1].0, "b");
    assert_eq!(f32::from_bits(ab.scores[0]), 0.5005);
    assert_eq!(f32::from_bits(ab.scores[1]), 0.5005);
    assert_eq!(ab.merged.total.value, 2);
}

#[test]
fn nan_scores_keep_index_order_after_finite_scores_in_any_reply_order() {
    let names = order(&["a", "b", "c"]);
    let mut pos_nan = hit("a", 0.0, &[]);
    pos_nan.score = 0x7fc0_0001;
    let mut neg_nan = hit("b", 0.0, &[]);
    neg_nan.score = 0xffc0_0002;
    let finite = hit("c", 1.0, &[]);
    let r1 = reply(vec![neg_nan, finite], 2);
    let r2 = reply(vec![pos_nan], 1);
    for replies in [[&r1, &r2], [&r2, &r1]] {
        let merged = merge(&spec(0, 10), &names, &replies);
        let indices: Vec<&str> = merged
            .page
            .iter()
            .map(|w| replies[w.part].hits[w.hit as usize].index.as_str())
            .collect();
        assert_eq!(indices, ["c", "a", "b"]);
    }
}

#[test]
fn merge_per_unit_matches_single_node_tie_order() {
    let unit_hit = |index: &str, shard: u32, doc: i64| WireHit {
        index: index.to_owned(),
        shard,
        score: 1.0_f32.to_bits(),
        sort: vec![WireValue::I(doc)],
        group: None,
    };
    let names = order(&["events"]);
    let solo = reply(
        vec![
            unit_hit("events", 0, 10),
            unit_hit("events", 1, 20),
            unit_hit("events", 2, 30),
        ],
        3,
    );
    let u0 = reply(vec![unit_hit("events", 0, 10)], 1);
    let u1 = reply(vec![unit_hit("events", 1, 20)], 1);
    let u2 = reply(vec![unit_hit("events", 2, 30)], 1);
    let expected: Vec<(u32, WireValue)> = merge(&spec(0, 10), &names, &[&solo])
        .page
        .into_iter()
        .map(|w| {
            let h = &solo.hits[w.hit as usize];
            (h.shard, h.sort[0].clone())
        })
        .collect();
    for replies in [[&u0, &u1, &u2], [&u2, &u0, &u1], [&u1, &u2, &u0]] {
        let got: Vec<(u32, WireValue)> = merge(&spec(0, 10), &names, &replies)
            .page
            .into_iter()
            .map(|w| {
                let h = &replies[w.part].hits[w.hit as usize];
                (h.shard, h.sort[0].clone())
            })
            .collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn hybrid_merge_keeps_split_units_with_same_candidate_separate() {
    use quorix_http::remote_search::{HybridMergeSpec, HybridSubHit, merge_hybrid};
    use quorix_query::{CombinationTechnique, HybridFusionConfig, NormalizationTechnique};

    let names = order(&["events"]);
    let mut node_a = reply(Vec::new(), 0);
    node_a.hybrid_subqueries = Some(vec![vec![HybridSubHit {
        index: "events".to_owned(),
        shard: 0,
        score: 5.0_f64.to_bits(),
        candidate: 0,
        sort: Vec::new(),
        group: None,
    }]]);
    let mut node_b = reply(Vec::new(), 0);
    node_b.hybrid_subqueries = Some(vec![vec![HybridSubHit {
        index: "events".to_owned(),
        shard: 1,
        score: 5.0_f64.to_bits(),
        candidate: 0,
        sort: Vec::new(),
        group: None,
    }]]);
    let spec = HybridMergeSpec {
        from: 0,
        size: 10,
        num_queries: 1,
        fetch_depth: 10,
        fusion: HybridFusionConfig::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean {
                weights: Some(vec![1.0]),
            },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        },
        boost: 1.0,
        min_score: None,
        sort: Vec::new(),
        track_scores: false,
        track_total_hits: TrackTotalHits::Accurate,
        terminate_after: None,
    };
    let merged = merge_hybrid(&spec, &names, &[&node_b, &node_a]).unwrap();
    assert_eq!(merged.merged.total.value, 2);
    assert_eq!(merged.merged.page.len(), 2);
    assert_eq!(merged.merged.page[0].part, 1);
    assert_eq!(merged.merged.page[1].part, 0);
}

#[test]
fn query_step_and_wire_hit_omit_split_fields_for_whole_indices() {
    let step = QueryStep {
        body: "{}".to_owned(),
        indices: vec!["a".to_owned()],
        several: false,
        named_scores: false,
        now: 1,
        global_stats: None,
        hybrid_fetch_depth: None,
        units: std::collections::BTreeMap::new(),
        shard_bases: std::collections::BTreeMap::new(),
        slice_shards: std::collections::BTreeMap::new(),
        total_shards: None,
        index_filters: None,
    };
    let wire = String::from_utf8(serde_json::to_vec(&step).unwrap()).unwrap();
    assert!(!wire.contains("\"units\""));
    assert!(!wire.contains("\"shard_bases\""));
    assert!(!wire.contains("\"slice_shards\""));
    assert!(!wire.contains("\"total_shards\""));

    let whole_hit = hit("a", 1.0, &[3]);
    let hit_wire = String::from_utf8(serde_json::to_vec(&whole_hit).unwrap()).unwrap();
    assert!(!hit_wire.contains("\"shard\""));

    let encoded_sd: WireValue =
        WireValue::from(&quorix_search::SortValue::ShardDoc((2_i64 << 32) | 9_i64));
    let decoded_sd = quorix_search::SortValue::from(encoded_sd);
    assert_eq!(
        decoded_sd,
        quorix_search::SortValue::ShardDoc((2_i64 << 32) | 9_i64)
    );
}

#[test]
fn merge_propagates_terminated_early_from_query_reply() {
    let mut r = reply(Vec::new(), 2);
    r.terminated_early = true;
    let mut s = spec(0, 10);
    s.terminate_after = Some(2);
    let merged = merge(&s, &["idx".to_owned()], &[&r]);
    assert!(merged.terminated_early);
}
