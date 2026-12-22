//! Integration tests for Point in Time (PIT), Scroll API, ref-counted `SnapshotContextRegistry`,
//! `_shard_doc` tie-breaker pagination, TTL sweeper, limits, disk watermark eviction, and
//! cross-principal security isolation.

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{
    CancellationToken, FieldId, PoolConfig, PrimaryTerm, Principal, QuorixError, SecurityContext,
    SegmentUlid, SeqNo, Tenant, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, IdEntry, IdPrimaryIndexWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SegmentReader, StoredFieldsWriter,
};
use quorix_query::{AnalyzerRegistry, MatchAllQuery, Query, TotalHitsRelation};
use quorix_search::{
    ClockFn, LocalSearchCoordinator, PitReference, SearchRequest, SnapshotContextRegistry,
    SnapshotRegistryConfig, SortOrder, SortSpec, clear_all_scrolls, clear_scroll, create_pit,
    delete_all_pits, delete_pit, list_all_pits,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn make_pools(search_threads: usize) -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(search_threads)
        .with_search(PoolConfig::new(search_threads, 64).expect("valid pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
}

fn make_clock(initial: u64) -> (Arc<AtomicU64>, ClockFn) {
    let now = Arc::new(AtomicU64::new(initial));
    let now_clone = Arc::clone(&now);
    let clock: ClockFn = Arc::new(move || now_clone.load(Ordering::Relaxed));
    (now, clock)
}

struct SimpleDoc {
    id: String,
    group_id: i64,
}

fn build_segment(seed: u64, docs: &[SimpleDoc]) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(seed), doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "group_id".to_owned(),
            field_type: "long".to_owned(),
            multi_valued: false,
            indexed: false,
            doc_values: true,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let groups: Vec<Option<i64>> = docs.iter().map(|d| Some(d.group_id)).collect();
    dv.add_i64_column(FieldId::new(1), &groups)
        .expect("group_id dv");
    dv.write_to_qseg(&mut qseg).expect("write doc values");

    let mut sf = StoredFieldsWriter::with_defaults();
    for doc in docs {
        let json = format!(r#"{{"id":"{}","group_id":{}}}"#, doc.id, doc.group_id);
        sf.append_raw_utf8(json.as_bytes()).expect("append source");
    }
    sf.finish_into_qseg(&mut qseg).expect("write stored fields");

    let mut idw = IdPrimaryIndexWriter::new();
    for (idx, doc) in docs.iter().enumerate() {
        let entry = IdEntry::new(
            idx as u32,
            1,
            SeqNo::new((idx + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        idw.add(doc.id.clone(), entry).expect("add id");
    }
    idw.write_to_qseg(&mut qseg).expect("write id index");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn docs_range(prefix: &str, range: std::ops::Range<usize>, tied_group: bool) -> Vec<SimpleDoc> {
    range
        .map(|i| SimpleDoc {
            id: format!("{prefix}-{i:03}"),
            group_id: if tied_group { (i % 3) as i64 } else { i as i64 },
        })
        .collect()
}

#[test]
fn pit_search_after_consistent_across_interleaved_additions_and_merges() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (now, clock) = make_clock(10_000);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
    let sec = SecurityContext::unrestricted();

    // Initial live shard with 2 segments (14 docs total, many tied `group_id` values).
    let seg_a = build_segment(1, &docs_range("a", 0..7, true));
    let seg_b = build_segment(2, &docs_range("b", 0..7, true));
    let mut live_segments = vec![Arc::clone(&seg_a), Arc::clone(&seg_b)];

    let expected_ids: BTreeSet<String> = docs_range("a", 0..7, true)
        .into_iter()
        .chain(docs_range("b", 0..7, true))
        .map(|d| d.id)
        .collect();

    // Open PIT pinning the initial snapshot.
    let pit = create_pit(
        &registry,
        vec!["events".into()],
        live_segments.clone(),
        "30s",
        &sec,
    )
    .expect("create_pit");
    assert_eq!(pit.creation_time, 10_000);
    assert_eq!(Arc::strong_count(&seg_a), 3); // local + live_segments + PIT snapshot

    // Interleave concurrent additions and a simulated segment merge on the live index.
    let seg_c = build_segment(3, &docs_range("post", 0..5, true));
    let merged_docs: Vec<SimpleDoc> = docs_range("a", 0..7, true)
        .into_iter()
        .chain(docs_range("b", 0..7, true))
        .chain(docs_range("post", 0..5, true))
        .collect();
    let merged_seg = build_segment(4, &merged_docs);
    live_segments.clear();
    live_segments.push(seg_c);
    live_segments.push(merged_seg);
    // Live index no longer references seg_a or seg_b, yet PIT keeps them pinned.
    assert_eq!(Arc::strong_count(&seg_a), 2);
    assert_eq!(Arc::strong_count(&seg_b), 2);

    // Paginate through PIT with page size 4, sorting by tied `group_id ASC` (relies on `_shard_doc`).
    let mut collected = Vec::new();
    let mut cursor = None;
    let mut pages = 0;

    loop {
        now.fetch_add(10_000, Ordering::Relaxed); // refresh TTL each page
        let mut req = SearchRequest::new("events", Query::MatchAll(MatchAllQuery { boost: 1.0 }))
            .with_pit(PitReference::new(&pit.pit_id).with_keep_alive("30s"));
        req.size = 4;
        req.sort = vec![SortSpec::field("group_id").with_order(SortOrder::Asc)];
        req.search_after = cursor.clone();

        let resp = coordinator
            .search_with_pit(&registry, &req, &analyzers, &sec, CancellationToken::new())
            .expect("search_with_pit");

        if resp.hits.is_empty() {
            break;
        }
        pages += 1;
        for hit in &resp.hits {
            // `_shard_doc` tie-breaker must always be appended as the second sort key.
            assert_eq!(hit.sort.len(), 2);
            collected.push(hit.id.clone());
        }
        cursor = resp.hits.last().map(|h| h.sort.clone());
    }

    assert!(pages >= 4);
    assert_eq!(collected.len(), expected_ids.len());
    let collected_set: BTreeSet<String> = collected.into_iter().collect();
    assert_eq!(
        collected_set, expected_ids,
        "PIT must return exact snapshot docs with 0 duplicates, 0 misses, and no post-snapshot docs"
    );

    // List and delete PIT; strong_count drops back to 1 (only our local handle).
    let listed = list_all_pits(&registry);
    assert_eq!(listed.pits.len(), 1);
    assert_eq!(listed.pits[0].pit_id, pit.pit_id);
    assert_eq!(listed.pits[0].keep_alive, 30_000);

    let del = delete_pit(&registry, std::slice::from_ref(&pit.pit_id), &sec).expect("delete_pit");
    assert_eq!(del.pits.len(), 1);
    assert!(del.pits[0].successful);
    assert_eq!(Arc::strong_count(&seg_a), 1);
    assert_eq!(Arc::strong_count(&seg_b), 1);
}

#[test]
fn scroll_pagination_consistent_across_interleaved_writes_and_merges() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (_now, clock) = make_clock(20_000);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
    let sec = SecurityContext::unrestricted();

    let seg_1 = build_segment(11, &docs_range("s1", 0..6, true));
    let seg_2 = build_segment(12, &docs_range("s2", 0..5, true));
    let expected_ids: BTreeSet<String> = docs_range("s1", 0..6, true)
        .into_iter()
        .chain(docs_range("s2", 0..5, true))
        .map(|d| d.id)
        .collect();

    let mut req = SearchRequest::new("logs", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    req.size = 3;
    req.sort = vec![SortSpec::field("group_id").with_order(SortOrder::Desc)];

    let first = coordinator
        .create_scroll(
            &registry,
            &req,
            vec![Arc::clone(&seg_1), Arc::clone(&seg_2)],
            "1m",
            &sec,
            &analyzers,
            CancellationToken::new(),
        )
        .expect("create_scroll");

    assert_eq!(first.response.total_hits.value, expected_ids.len() as u64);
    assert_eq!(first.response.total_hits.relation, TotalHitsRelation::Eq);
    assert_eq!(first.response.hits.len(), 3);
    assert_eq!(Arc::strong_count(&seg_1), 2);
    assert_eq!(Arc::strong_count(&seg_2), 2);

    // Simulate a merge + new doc ingestion after scroll opened (scroll snapshot stays isolated).
    let _post_seg = build_segment(13, &docs_range("new", 0..10, false));

    let mut collected: Vec<String> = first.response.hits.iter().map(|h| h.id.clone()).collect();
    let scroll_id = first.scroll_id;

    loop {
        let page = coordinator
            .next_scroll(
                &registry,
                &scroll_id,
                Some("1m"),
                &sec,
                &analyzers,
                CancellationToken::new(),
            )
            .expect("next_scroll");
        assert_eq!(page.response.total_hits.value, expected_ids.len() as u64);
        if page.response.hits.is_empty() {
            break;
        }
        collected.extend(page.response.hits.iter().map(|h| h.id.clone()));
    }

    assert_eq!(collected.len(), expected_ids.len());
    let collected_set: BTreeSet<String> = collected.into_iter().collect();
    assert_eq!(collected_set, expected_ids);

    // Clearing scroll releases pinned segments immediately.
    let cleared =
        clear_scroll(&registry, std::slice::from_ref(&scroll_id), &sec).expect("clear_scroll");
    assert!(cleared.succeeded);
    assert_eq!(cleared.num_freed, 1);
    assert_eq!(Arc::strong_count(&seg_1), 1);
    assert_eq!(Arc::strong_count(&seg_2), 1);
}

#[test]
fn ttl_sweeper_unpins_expired_segment_readers() {
    let coordinator = LocalSearchCoordinator::new(make_pools(1));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (now, clock) = make_clock(5_000);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
    let sec = SecurityContext::unrestricted();

    let seg_pit = build_segment(21, &docs_range("p", 0..3, false));
    let seg_scroll = build_segment(22, &docs_range("s", 0..3, false));

    let _pit = create_pit(
        &registry,
        vec!["idx".into()],
        vec![Arc::clone(&seg_pit)],
        "5s",
        &sec,
    )
    .expect("create_pit");
    let mut req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    req.size = 2;
    let _scroll = coordinator
        .create_scroll(
            &registry,
            &req,
            vec![Arc::clone(&seg_scroll)],
            "10s",
            &sec,
            &analyzers,
            CancellationToken::new(),
        )
        .expect("create_scroll");

    assert_eq!(Arc::strong_count(&seg_pit), 2);
    assert_eq!(Arc::strong_count(&seg_scroll), 2);

    // Advance past PIT TTL only.
    now.store(10_000, Ordering::Relaxed);
    let s1 = registry.sweep_expired(10_000);
    assert_eq!(s1.evicted_pits, 1);
    assert_eq!(s1.evicted_scrolls, 0);
    assert_eq!(s1.unpinned_segments, 1);
    assert_eq!(Arc::strong_count(&seg_pit), 1);
    assert_eq!(Arc::strong_count(&seg_scroll), 2);

    // Advance past Scroll TTL.
    now.store(15_000, Ordering::Relaxed);
    let s2 = registry.sweep_expired(15_000);
    assert_eq!(s2.evicted_pits, 0);
    assert_eq!(s2.evicted_scrolls, 1);
    assert_eq!(s2.unpinned_segments, 1);
    assert_eq!(Arc::strong_count(&seg_scroll), 1);
}

#[test]
fn context_limits_and_high_disk_watermark_eviction() {
    let coordinator = LocalSearchCoordinator::new(make_pools(1));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (_now, clock) = make_clock(1_000);
    let registry = SnapshotContextRegistry::with_clock(
        SnapshotRegistryConfig::default()
            .with_max_pit_contexts(2)
            .with_max_open_scroll_contexts(1),
        clock,
    );
    let sec = SecurityContext::unrestricted();
    let seg = build_segment(31, &docs_range("w", 0..3, false));

    let _p1 = create_pit(
        &registry,
        vec!["idx".into()],
        vec![Arc::clone(&seg)],
        "10s",
        &sec,
    )
    .expect("p1");
    let _p2 = create_pit(
        &registry,
        vec!["idx".into()],
        vec![Arc::clone(&seg)],
        "60s",
        &sec,
    )
    .expect("p2");
    let pit_err = create_pit(
        &registry,
        vec!["idx".into()],
        vec![Arc::clone(&seg)],
        "10s",
        &sec,
    )
    .expect_err("3rd pit must hit limit");
    assert!(matches!(pit_err, QuorixError::CircuitBreaking { .. }));
    assert_eq!(pit_err.status_code(), 429);

    let mut req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    req.size = 1;
    let _s1 = coordinator
        .create_scroll(
            &registry,
            &req,
            vec![Arc::clone(&seg)],
            "30s",
            &sec,
            &analyzers,
            CancellationToken::new(),
        )
        .expect("s1");
    let scroll_err = coordinator
        .create_scroll(
            &registry,
            &req,
            vec![Arc::clone(&seg)],
            "30s",
            &sec,
            &analyzers,
            CancellationToken::new(),
        )
        .expect_err("2nd scroll must hit limit");
    assert_eq!(
        scroll_err,
        QuorixError::RejectedExecution {
            reason: "Trying to create too many scroll contexts. Must be less than or equal to: [1]. This limit can be set by changing the [search.max_open_scroll_context] setting.".to_owned()
        }
    );
    assert_eq!(scroll_err.status_code(), 429);

    // The limit follows `search.max_open_scroll_context` while the registry runs.
    registry.set_max_open_scroll_contexts(2);
    let _s2 = coordinator
        .create_scroll(
            &registry,
            &req,
            vec![Arc::clone(&seg)],
            "30s",
            &sec,
            &analyzers,
            CancellationToken::new(),
        )
        .expect("s2");
    registry.set_max_open_scroll_contexts(1);

    // Below 0.90 watermark: no eviction.
    let noop = registry.evict_on_high_disk_watermark(0.89);
    assert!(!noop.triggered);
    assert_eq!(registry.active_pit_count(), 2);
    assert_eq!(registry.active_scroll_count(), 2);

    // At 0.90 watermark: evicts all pinned contexts and releases all segment refs.
    let evicted = registry.evict_on_high_disk_watermark(0.90);
    assert!(evicted.triggered);
    assert_eq!(evicted.evicted_pits, 2);
    assert_eq!(evicted.evicted_scrolls, 2);
    assert_eq!(evicted.unpinned_segments, 4);
    assert_eq!(registry.active_pit_count(), 0);
    assert_eq!(registry.active_scroll_count(), 0);
    assert_eq!(Arc::strong_count(&seg), 1);
}

#[test]
fn cross_principal_access_denied_for_pit_and_scroll() {
    let coordinator = LocalSearchCoordinator::new(make_pools(1));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (_now, clock) = make_clock(1_000);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);

    let alice = SecurityContext::new(Principal::new("alice"), Tenant::Private, 1);
    let bob = SecurityContext::new(Principal::new("bob"), Tenant::Private, 1);
    let seg = build_segment(41, &docs_range("sec", 0..3, false));

    let pit = create_pit(
        &registry,
        vec!["idx".into()],
        vec![Arc::clone(&seg)],
        "1m",
        &alice,
    )
    .expect("create_pit");
    let pit_req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }))
        .with_pit(PitReference::new(&pit.pit_id));
    assert!(matches!(
        coordinator.search_with_pit(
            &registry,
            &pit_req,
            &analyzers,
            &bob,
            CancellationToken::new()
        ),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        delete_pit(&registry, std::slice::from_ref(&pit.pit_id), &bob),
        Err(QuorixError::Forbidden { .. })
    ));

    let mut scroll_req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    scroll_req.size = 1;
    let scroll = coordinator
        .create_scroll(
            &registry,
            &scroll_req,
            vec![Arc::clone(&seg)],
            "1m",
            &alice,
            &analyzers,
            CancellationToken::new(),
        )
        .expect("create_scroll");
    assert!(matches!(
        coordinator.next_scroll(
            &registry,
            &scroll.scroll_id,
            None,
            &bob,
            &analyzers,
            CancellationToken::new(),
        ),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        clear_scroll(&registry, std::slice::from_ref(&scroll.scroll_id), &bob),
        Err(QuorixError::Forbidden { .. })
    ));

    let del_all = delete_all_pits(&registry);
    assert_eq!(del_all.pits.len(), 1);
    let clr_all = clear_all_scrolls(&registry);
    assert_eq!(clr_all.num_freed, 1);
    assert_eq!(Arc::strong_count(&seg), 1);
}

#[test]
fn opensearch_json_dto_serialization_roundtrip() {
    let (_now, clock) = make_clock(12_345);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
    let sec = SecurityContext::unrestricted();

    let created = create_pit(&registry, vec!["my-idx".into()], vec![], "1m", &sec).unwrap();
    let json = sonic_rs::to_string(&created).unwrap();
    assert!(json.contains("\"pit_id\""));
    assert!(json.contains("\"creation_time\":12345"));
    let parsed: quorix_search::CreatePitResponse = sonic_rs::from_str(&json).unwrap();
    assert_eq!(parsed, created);

    let listed = list_all_pits(&registry);
    let listed_json = sonic_rs::to_string(&listed).unwrap();
    assert!(listed_json.contains("\"keep_alive\":60000"));

    let deleted = delete_all_pits(&registry);
    let del_json = sonic_rs::to_string(&deleted).unwrap();
    assert!(del_json.contains("\"successful\":true"));

    let cleared = clear_all_scrolls(&registry);
    let clr_json = sonic_rs::to_string(&cleared).unwrap();
    assert_eq!(clr_json, r#"{"succeeded":true,"num_freed":0}"#);
}

// ---------------------------------------------------------------------------------------------
// `_id` as a real coordinator sort key (UTF-8 byte order), across segments, orders and cursors.
// ---------------------------------------------------------------------------------------------

/// Ids chosen so that byte order differs from numeric, IP and case-insensitive order.
const MIXED_IDS: &[&str] = &[
    "10",
    "9",
    "1.2.3.4",
    "10.0.0.1",
    "9.9.9.9",
    "Z",
    "a",
    "B",
    "b",
    "\u{e9}t\u{e9}",
    "\u{1f600}",
    "\u{ff21}",
    "doc-2",
    "doc-10",
    "doc-1",
];

fn sorted_by_bytes(ids: &[&str], desc: bool) -> Vec<String> {
    let mut v: Vec<String> = ids.iter().map(|s| (*s).to_owned()).collect();
    v.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    if desc {
        v.reverse();
    }
    v
}

fn three_segments(
    ids: &[&str],
    group_of: impl Fn(usize) -> i64 + Copy,
) -> Vec<Arc<dyn SegmentReader>> {
    // Interleave ids over three segments so no segment holds a contiguous id range.
    let mut buckets: [Vec<&str>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (i, id) in ids.iter().enumerate() {
        buckets[i % 3].push(id);
    }
    let mut out = Vec::new();
    let mut offset = 0usize;
    for (seed, bucket) in buckets.iter().enumerate() {
        let docs: Vec<SimpleDoc> = bucket
            .iter()
            .enumerate()
            .map(|(j, id)| SimpleDoc {
                id: (*id).to_owned(),
                group_id: group_of(offset + j),
            })
            .collect();
        offset += bucket.len();
        out.push(build_segment(100 + seed as u64, &docs));
    }
    out
}

fn id_sort(order: SortOrder) -> SortSpec {
    SortSpec::field("_id").with_order(order)
}

#[test]
fn id_sort_uses_utf8_byte_order_across_segments_in_both_directions() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let segments = three_segments(MIXED_IDS, |i| i as i64);

    for (order, desc) in [(SortOrder::Asc, false), (SortOrder::Desc, true)] {
        let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
        req.size = 100;
        req.sort = vec![id_sort(order)];
        let resp = coordinator
            .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
            .expect("search");
        let got: Vec<String> = resp.hits.iter().map(|h| h.id.clone()).collect();
        assert_eq!(got, sorted_by_bytes(MIXED_IDS, desc));
        for hit in &resp.hits {
            assert_eq!(hit.sort.len(), 1);
            assert!(
                matches!(&hit.sort[0], quorix_search::SortValue::Keyword(k) if *k == hit.id),
                "the `_id` sort value must carry the real id"
            );
        }
    }
}

#[test]
fn id_sort_top_k_and_from_window_pick_the_right_documents() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let segments = three_segments(MIXED_IDS, |i| i as i64);
    let expected = sorted_by_bytes(MIXED_IDS, false);

    let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    req.from = 4;
    req.size = 3;
    req.sort = vec![id_sort(SortOrder::Asc)];
    let resp = coordinator
        .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
        .expect("search");
    let got: Vec<String> = resp.hits.iter().map(|h| h.id.clone()).collect();
    assert_eq!(got, expected[4..7].to_vec());
    assert_eq!(resp.total_hits.value, MIXED_IDS.len() as u64);
}

#[test]
fn id_as_later_key_breaks_ties_beyond_the_fetched_window() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    // Every document ties on the first key, far more than the two hits fetched.
    let segments = three_segments(MIXED_IDS, |_| 7);

    for (order, desc) in [(SortOrder::Asc, false), (SortOrder::Desc, true)] {
        let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
        req.size = 2;
        req.sort = vec![
            SortSpec::field("group_id").with_order(SortOrder::Asc),
            id_sort(order),
        ];
        let resp = coordinator
            .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
            .expect("search");
        let got: Vec<String> = resp.hits.iter().map(|h| h.id.clone()).collect();
        assert_eq!(got, sorted_by_bytes(MIXED_IDS, desc)[..2].to_vec());
    }
}

#[test]
fn id_sort_search_after_walks_every_document_once() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let segments = three_segments(MIXED_IDS, |i| (i % 2) as i64);

    for (order, desc) in [(SortOrder::Asc, false), (SortOrder::Desc, true)] {
        // `_id` primary.
        let mut collected = Vec::new();
        let mut cursor = None;
        loop {
            let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            req.size = 4;
            req.sort = vec![id_sort(order)];
            req.search_after = cursor.clone();
            let resp = coordinator
                .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
                .expect("search");
            if resp.hits.is_empty() {
                break;
            }
            collected.extend(resp.hits.iter().map(|h| h.id.clone()));
            cursor = resp.hits.last().map(|h| h.sort.clone());
        }
        assert_eq!(collected, sorted_by_bytes(MIXED_IDS, desc));

        // `_id` as the second key behind a tied first key.
        let mut collected = Vec::new();
        let mut cursor = None;
        loop {
            let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            req.size = 4;
            req.sort = vec![
                SortSpec::field("group_id").with_order(SortOrder::Desc),
                id_sort(order),
            ];
            req.search_after = cursor.clone();
            let resp = coordinator
                .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
                .expect("search");
            if resp.hits.is_empty() {
                break;
            }
            collected.extend(resp.hits.iter().map(|h| h.id.clone()));
            cursor = resp.hits.last().map(|h| h.sort.clone());
        }
        let mut expected: Vec<(i64, String)> = Vec::new();
        // Group assignment follows the segment interleave, so recompute it the same way.
        let mut group_of_id: std::collections::BTreeMap<&str, i64> = Default::default();
        let mut buckets: [Vec<&str>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (i, id) in MIXED_IDS.iter().enumerate() {
            buckets[i % 3].push(id);
        }
        let mut offset = 0usize;
        for bucket in &buckets {
            for (j, id) in bucket.iter().enumerate() {
                group_of_id.insert(id, ((offset + j) % 2) as i64);
            }
            offset += bucket.len();
        }
        for (id, g) in &group_of_id {
            expected.push((*g, (*id).to_owned()));
        }
        expected.sort_by(|a, b| {
            b.0.cmp(&a.0).then_with(|| {
                let o = a.1.as_bytes().cmp(b.1.as_bytes());
                if desc { o.reverse() } else { o }
            })
        });
        let expected_ids: Vec<String> = expected.into_iter().map(|(_, id)| id).collect();
        assert_eq!(collected, expected_ids);
    }
}

#[test]
fn id_sort_scroll_and_pit_paginate_without_repeats_or_misses() {
    let coordinator = LocalSearchCoordinator::new(make_pools(2));
    let analyzers = AnalyzerRegistry::with_builtins();
    let (_now, clock) = make_clock(50_000);
    let registry = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
    let sec = SecurityContext::unrestricted();
    let segments = three_segments(MIXED_IDS, |_| 1);

    for (order, desc) in [(SortOrder::Asc, false), (SortOrder::Desc, true)] {
        let expected = sorted_by_bytes(MIXED_IDS, desc);

        // Scroll.
        let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
        req.size = 4;
        req.sort = vec![id_sort(order)];
        let first = coordinator
            .create_scroll(
                &registry,
                &req,
                segments.clone(),
                "1m",
                &sec,
                &analyzers,
                CancellationToken::new(),
            )
            .expect("create_scroll");
        let mut collected: Vec<String> = first.response.hits.iter().map(|h| h.id.clone()).collect();
        let scroll_id = first.scroll_id;
        loop {
            let page = coordinator
                .next_scroll(
                    &registry,
                    &scroll_id,
                    Some("1m"),
                    &sec,
                    &analyzers,
                    CancellationToken::new(),
                )
                .expect("next_scroll");
            if page.response.hits.is_empty() {
                break;
            }
            collected.extend(page.response.hits.iter().map(|h| h.id.clone()));
        }
        assert_eq!(collected, expected, "scroll order {order:?}");
        clear_scroll(&registry, std::slice::from_ref(&scroll_id), &sec).expect("clear_scroll");

        // PIT + search_after.
        let pit = create_pit(&registry, vec!["t".into()], segments.clone(), "1m", &sec)
            .expect("create_pit");
        let mut collected = Vec::new();
        let mut cursor = None;
        loop {
            let mut req = SearchRequest::new("t", Query::MatchAll(MatchAllQuery { boost: 1.0 }))
                .with_pit(PitReference::new(&pit.pit_id).with_keep_alive("1m"));
            req.size = 4;
            req.sort = vec![id_sort(order)];
            req.search_after = cursor.clone();
            let resp = coordinator
                .search_with_pit(&registry, &req, &analyzers, &sec, CancellationToken::new())
                .expect("search_with_pit");
            if resp.hits.is_empty() {
                break;
            }
            collected.extend(resp.hits.iter().map(|h| h.id.clone()));
            cursor = resp.hits.last().map(|h| h.sort.clone());
        }
        assert_eq!(collected, expected, "pit order {order:?}");
        delete_pit(&registry, std::slice::from_ref(&pit.pit_id), &sec).expect("delete_pit");
    }
}
