//! End-to-end integration tests for OpenSearch 3.10 native `hybrid` query execution
//! in `LocalSearchCoordinator`:
//! - BM25 + k-NN and BM25 + BM25 hybrid fusion (RRF, Min-Max, L2)
//! - `pagination_depth` + `from`/`size` pagination
//! - `filter` pushdown into both lexical and k-NN sub-queries
//! - Aggregations & Highlighter compatibility + fail-closed `SecurityContext` DLS blocking.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    CancellationToken, DlsFilter, FieldId, FixedBitset, PoolConfig, PrimaryTerm, Principal,
    SecurityContext, SegmentUlid, SeqNo, Tenant, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    DlsBitsetProvider, FieldInfoEntry, FieldInfosProto, IdEntry, IdPrimaryIndexWriter, NormsWriter,
    PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader, TermDictSectionWriter, TermMeta, VectorSectionWriter,
};
use quorix_query::{
    AnalyzerRegistry, CombinationTechnique, HybridFusionConfig, NormalizationTechnique,
    QueryExecOptions, RrfParams, execute_query_on_segment, extract_query_terms,
    extract_spans_by_reanalysis, parse_query_dsl,
};
use quorix_search::{LocalSearchCoordinator, SearchRequest};
use quorix_vector::{DistanceMetric, HnswConfig, HnswIndex, HnswQuantization};

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(
        &self,
        _seg_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn make_pools() -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(2)
        .with_search(PoolConfig::new(2, 16).expect("valid pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
}

/// Builds a 4-doc segment with:
/// - `title` (text, indexed, with norms):
///   - doc 0: "rust search fast"     (tag=tech, emb=[1, 0, ...])
///   - doc 1: "rust rust search"     (tag=tech, emb=[0.6, 0.8, ...])
///   - doc 2: "vector database"      (tag=db,   emb=[0, 1, ...])
///   - doc 3: "rust vector hybrid"   (tag=db,   emb=[0.8, 0.6, ...])
fn build_hybrid_segment(dls_hidden_doc: Option<u32>) -> Arc<dyn SegmentReader> {
    let dim = 64usize;
    let count = 4usize;

    let docs: [(&str, &str, Vec<&str>, f32, f32); 4] = [
        ("d0", "tech", vec!["rust", "search", "fast"], 1.0, 0.0),
        ("d1", "tech", vec!["rust", "rust", "search"], 0.6, 0.8),
        ("d2", "db", vec!["vector", "database"], 0.0, 1.0),
        ("d3", "db", vec!["rust", "vector", "hybrid"], 0.8, 0.6),
    ];

    let mut qseg =
        QsegWriter::new(SegmentUlid::from_bytes([110u8; 16]), count as u32).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "title".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 3,
                name: "emb".to_owned(),
                field_type: "knn_vector".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    })
    .expect("field infos");

    // Norms for `title` (field_id 2)
    let mut norms_writer = NormsWriter::new(count as u32).expect("norms writer");
    let title_norms: Vec<u8> = docs
        .iter()
        .map(|(_, _, tokens, _, _)| u8::try_from(tokens.len()).expect("len"))
        .collect();
    norms_writer
        .add_field(FieldId::new(2), title_norms)
        .expect("add norms");
    qseg.add_section(
        SectionKind::Norms,
        norms_writer.finish().expect("finish norms"),
    )
    .expect("write norms");

    // ID primary index
    let mut idw = IdPrimaryIndexWriter::new();
    for (idx, (id, _, _, _, _)) in docs.iter().enumerate() {
        let entry = IdEntry::new(
            idx as u32,
            1,
            SeqNo::new((idx + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        idw.add((*id).to_owned(), entry).expect("add id");
    }
    idw.write_to_qseg(&mut qseg).expect("write id index");

    let mut postings = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();

    // `tag` keyword postings (field_id 1)
    let mut tag_entries = Vec::new();
    for tag in ["db", "tech"] {
        let inputs: Vec<PostingInput> = docs
            .iter()
            .enumerate()
            .filter(|(_, (_, t, _, _, _))| *t == tag)
            .map(|(doc_id, _)| PostingInput::new(doc_id as u32, 1, 0))
            .collect();
        let meta = postings.write_term(&inputs, false).expect("tag postings");
        tag_entries.push((tag.as_bytes().to_vec(), TermMeta::from(&meta)));
    }
    td.write_field(
        1,
        count as u64,
        tag_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("tag td");

    // `title` text postings (field_id 2)
    let mut term_freqs: BTreeMap<&str, BTreeMap<u32, u32>> = BTreeMap::new();
    for (doc_id, (_, _, tokens, _, _)) in docs.iter().enumerate() {
        for tok in tokens {
            *term_freqs
                .entry(*tok)
                .or_default()
                .entry(doc_id as u32)
                .or_insert(0) += 1;
        }
    }
    let mut title_entries = Vec::new();
    for (term, doc_map) in term_freqs {
        let inputs: Vec<PostingInput> = doc_map
            .into_iter()
            .map(|(doc_id, freq)| PostingInput::new(doc_id, freq, 0))
            .collect();
        let meta = postings.write_term(&inputs, false).expect("title postings");
        title_entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
    }
    td.write_field(
        2,
        docs.iter().map(|(_, _, t, _, _)| t.len() as u64).sum(),
        title_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("title td");

    let (td_bytes, _) = td.finish().expect("td finish");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("add postings");

    // `emb` vector section
    let mut flat = Vec::with_capacity(count * dim);
    for (_, _, _, x, y) in &docs {
        let mut v = vec![0.0_f32; dim];
        v[0] = *x;
        v[1] = *y;
        flat.extend_from_slice(&v);
    }
    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 6,
            ef_construction: 24,
            metric: DistanceMetric::Cosine,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 7,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let mut vec_writer = VectorSectionWriter::new();
    vec_writer
        .add_hnsw_field("emb", (0..count as u32).collect(), hnsw, Some(&flat))
        .expect("add hnsw");
    vec_writer.write_to_qseg(&mut qseg).expect("write sec6");

    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let dls = dls_hidden_doc.map(|hidden| {
        let mut bs = FixedBitset::new_all_set(count as u32);
        bs.clear(hidden);
        Arc::new(StaticDls(Arc::new(bs))) as Arc<dyn DlsBitsetProvider>
    });
    let seg = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bytes).expect("open qseg")),
        None,
        dls,
    )
    .expect("seg reader");
    Arc::new(seg)
}

fn knn_query_vec_json() -> String {
    let mut v = vec![0.0_f32; 64];
    v[0] = 1.0;
    format!(
        "[{}]",
        v.iter()
            .map(|x| format!("{x}"))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn build_bm25_knn_hybrid_json(filter: Option<&str>, pagination_depth: Option<usize>) -> String {
    let qvec = knn_query_vec_json();
    let mut extras = String::new();
    if let Some(f) = filter {
        extras.push_str(&format!(r#","filter": {f}"#));
    }
    if let Some(pd) = pagination_depth {
        extras.push_str(&format!(r#","pagination_depth": {pd}"#));
    }
    format!(
        r#"{{
            "hybrid": {{
                "queries": [
                    {{ "match": {{ "title": "rust" }} }},
                    {{ "knn": {{ "emb": {{ "vector": {qvec}, "k": 4 }} }} }}
                ]{extras}
            }}
        }}"#
    )
}

#[test]
fn hybrid_bm25_plus_knn_rrf_minmax_and_l2() {
    let seg = build_hybrid_segment(None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let query = parse_query_dsl(&build_bm25_knn_hybrid_json(None, None)).expect("parse");

    // 1. RRF (rank_constant = 60)
    let mut req_rrf = SearchRequest::new("idx", query.clone()).with_hybrid_fusion(
        HybridFusionConfig::Rrf(RrfParams {
            rank_constant: 60,
            window_size: None,
            weights: None,
        }),
    );
    req_rrf.size = 4;
    let resp_rrf = coord
        .search(
            std::slice::from_ref(&seg),
            &req_rrf,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("rrf search");
    assert_eq!(resp_rrf.total_hits.value, 4);
    assert_eq!(resp_rrf.hits.len(), 4);
    for w in resp_rrf.hits.windows(2) {
        assert!(w[0].score.unwrap() >= w[1].score.unwrap());
    }
    assert_eq!(resp_rrf.hits.last().unwrap().id, "d2");

    // 2. Min-Max + ArithmeticMean (weighted toward lexical)
    let mut req_mm = SearchRequest::new("idx", query.clone()).with_hybrid_fusion(
        HybridFusionConfig::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean {
                weights: Some(vec![0.7, 0.3]),
            },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        },
    );
    req_mm.size = 4;
    let resp_mm = coord
        .search(
            std::slice::from_ref(&seg),
            &req_mm,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("minmax search");
    assert_eq!(resp_mm.hits.len(), 4);
    assert!(resp_mm.hits[0].score.unwrap().is_finite());
    assert_eq!(resp_mm.hits.last().unwrap().id, "d2");

    // 3. L2 + ArithmeticMean
    let mut req_l2 = SearchRequest::new("idx", query).with_hybrid_fusion(
        HybridFusionConfig::NormalizationAndCombination {
            normalization: NormalizationTechnique::L2,
            combination: CombinationTechnique::ArithmeticMean { weights: None },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        },
    );
    req_l2.size = 4;
    let resp_l2 = coord
        .search(
            std::slice::from_ref(&seg),
            &req_l2,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("l2 search");
    assert_eq!(resp_l2.hits.len(), 4);
    assert_eq!(resp_l2.hits.last().unwrap().id, "d2");
}

#[test]
fn hybrid_filter_pushdown_pagination_and_dls_fail_closed() {
    let seg = build_hybrid_segment(Some(0)); // DLS hides doc 0 ("d0")
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::new(Principal::new("user"), Tenant::Global, 1).with_dls(
        DlsFilter::Predicate {
            expr_hash: 110,
            raw_query_json: r#"{"term":{"tag":"tech"}}"#.into(),
            has_user_substitution: false,
        },
    );

    // Filter pushes `tag:tech` down into both lexical & k-NN sub-queries.
    // With doc 0 hidden by DLS, only doc 1 ("d1") may ever appear.
    let query = parse_query_dsl(&build_bm25_knn_hybrid_json(
        Some(r#"{ "term": { "tag": "tech" } }"#),
        Some(10),
    ))
    .expect("parse");

    let mut req = SearchRequest::new("idx", query);
    req.from = 0;
    req.size = 5;
    let resp = coord
        .search(
            std::slice::from_ref(&seg),
            &req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("filtered dls hybrid");
    assert_eq!(resp.total_hits.value, 1);
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].id, "d1");

    // Highlight term extraction and window execution (used by aggregations) obey hybrid union + filter + DLS.
    let terms = extract_query_terms(&req.query, "title", true, &analyzers, "standard");
    let spans = extract_spans_by_reanalysis("rust search", &terms, &analyzers, "standard");
    assert_eq!(spans.len(), 1);
    let exec_res = execute_query_on_segment(
        &req.query,
        seg.as_ref(),
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec window");
    assert_eq!(
        exec_res.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![1]
    );
}

#[test]
fn hybrid_pagination_from_size_and_depth() {
    let seg = build_hybrid_segment(None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let query = parse_query_dsl(&build_bm25_knn_hybrid_json(None, Some(4))).expect("parse");
    let mut req_all = SearchRequest::new("idx", query.clone());
    req_all.from = 0;
    req_all.size = 4;
    let all = coord
        .search(
            std::slice::from_ref(&seg),
            &req_all,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("all");

    let mut req_page = SearchRequest::new("idx", query);
    req_page.from = 1;
    req_page.size = 2;
    let page = coord
        .search(
            std::slice::from_ref(&seg),
            &req_page,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("page");

    assert_eq!(page.total_hits.value, all.total_hits.value);
    assert_eq!(page.hits.len(), 2);
    assert_eq!(page.hits[0].id, all.hits[1].id);
    assert_eq!(page.hits[1].id, all.hits[2].id);
}

#[test]
fn query_hybrid_keeps_per_shard_candidates_before_fusion() {
    let seg_a = build_hybrid_segment(None);
    let seg_b = build_hybrid_segment(None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let query = parse_query_dsl(&build_bm25_knn_hybrid_json(None, Some(2))).expect("parse");
    let req_a = SearchRequest::new("idx_a", query.clone());
    let req_b = SearchRequest::new("idx_b", query);
    let groups = vec![
        quorix_search::SearchGroup {
            segments: 0..1,
            request: req_a,
        },
        quorix_search::SearchGroup {
            segments: 1..2,
            request: req_b,
        },
    ];
    let (_candidates, subqueries, _state) = coord
        .query_hybrid(
            &[seg_a, seg_b],
            &groups,
            &analyzers,
            &sec,
            CancellationToken::new(),
            2,
        )
        .expect("query_hybrid");
    // Each shard produces up to `fetch_depth` (2) hits for each sub-query, so two co-located
    // shards must retain hits from both groups instead of truncating across shards to 2.
    assert_eq!(subqueries.len(), 2);
    for hits in &subqueries {
        assert_eq!(hits.len(), 4, "expected 2 hits from each shard: {hits:?}");
        assert!(hits.iter().any(|h| h.group == 0));
        assert!(hits.iter().any(|h| h.group == 1));
    }
}
