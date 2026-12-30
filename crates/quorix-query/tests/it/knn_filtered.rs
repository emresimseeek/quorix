//! Integration tests for `Query::Knn` DSL parsing, pre-filter, radial, post-filter,
//! and fail-closed FLS/DLS enforcement on `QsegSegmentReader`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, FieldInfoEntry, FieldInfosProto, PostingInput, PostingsSectionWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader, TermDictSectionWriter,
    TermMeta, VectorSectionWriter,
};
use quorix_query::{Query, QueryExecOptions, execute_query_on_segment, parse_query_dsl};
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

fn build_vec_segment(dls_hidden_doc: Option<u32>) -> (QsegSegmentReader, Vec<f32>) {
    let dim = 64usize;
    let count = 16usize;
    let mut flat = Vec::with_capacity(count * dim);
    for i in 0..count {
        let mut v = vec![0.0f32; dim];
        v[0] = (i as f32) * 0.25;
        v[1] = 1.0 - (i as f32) * 0.02;
        flat.extend_from_slice(&v);
    }
    // Make doc 1 an exact twin of doc 0 so DLS hiding doc 0 shifts top-1 deterministically.
    let target = flat[0..dim].to_vec();
    flat[dim..2 * dim].copy_from_slice(&target);

    let tags = [
        "alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta",
        "alpha", "beta", "alpha", "beta", "alpha", "beta",
    ];

    let mut qseg =
        QsegWriter::new(SegmentUlid::from_bytes([63u8; 16]), count as u32).expect("qseg writer");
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

    let mut postings = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut by_tag: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    for (doc_id, &t) in tags.iter().enumerate() {
        by_tag.entry(t).or_default().push(doc_id as u32);
    }
    let mut entries = Vec::new();
    for (term, doc_ids) in &by_tag {
        let inputs: Vec<PostingInput> = doc_ids
            .iter()
            .map(|&d| PostingInput::new(d, 1, 0))
            .collect();
        let meta = postings.write_term(&inputs, false).expect("postings");
        entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
    }
    td.write_field(
        1,
        count as u64,
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("td");
    let (td_bytes, _) = td.finish().expect("td finish");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("add postings");

    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 6,
            ef_construction: 24,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 42,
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
    (seg, target)
}

#[test]
fn knn_dsl_parse_validation_and_exec_filter_radial_dls_fls() {
    let (seg, target) = build_vec_segment(Some(0));
    let vec_json = format!(
        "[{}]",
        target
            .iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let analyzers = AnalyzerRegistry::with_builtins();

    // Invalid combinations fail with 400 Parsing.
    assert!(matches!(
        parse_query_dsl(&format!(
            r#"{{"knn":{{"emb":{{"vector":{vec_json},"k":3,"min_score":-1.0,"max_distance":1.0}}}}}}"#
        )),
        Err(QuorixError::Parsing { .. })
    ));
    assert!(matches!(
        parse_query_dsl(&format!(r#"{{"knn":{{"emb":{{"vector":{vec_json}}}}}}}"#)),
        Err(QuorixError::IllegalArgument { .. })
    ));
    assert!(matches!(
        parse_query_dsl(&format!(
            r#"{{"knn":{{"emb":{{"vector":{vec_json},"k":0}}}}}}"#
        )),
        Err(QuorixError::Parsing { .. })
    ));

    // Pre-filter + method_parameters + rescore.
    let q_str = format!(
        r#"{{"knn":{{"emb":{{"vector":{vec_json},"k":3,"filter":{{"term":{{"tag":"alpha"}}}},"method_parameters":{{"ef_search":24}},"rescore":{{"oversample_factor":1.0}}}}}}}}"#
    );
    let q = parse_query_dsl(&q_str).expect("parse knn");
    assert!(matches!(q, Query::Knn(_)));

    let sec_all = SecurityContext::unrestricted();
    let res = execute_query_on_segment(&q, &seg, &sec_all, &analyzers, QueryExecOptions::default())
        .expect("exec");
    assert_eq!(res.hits.len(), 3);
    assert!(res.hits.iter().all(|h| h.doc_id % 2 == 0));

    // Active DLS hiding doc 0 excludes doc 0 even when matching pre-filter "alpha".
    let sec_dls = sec_all.clone().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"tenant":"t1"}}"#.to_owned(),
        has_user_substitution: false,
    });
    let res_dls =
        execute_query_on_segment(&q, &seg, &sec_dls, &analyzers, QueryExecOptions::default())
            .expect("exec dls");
    assert!(res_dls.hits.iter().all(|h| h.doc_id != 0));
    assert!(res_dls.hits.iter().all(|h| h.doc_id % 2 == 0));

    // Fail-closed FLS excluding "emb" returns zero hits.
    let sec_fls = sec_all
        .clone()
        .with_fls(FlsPolicy::Exclude(vec!["emb".to_owned()]));
    let res_fls =
        execute_query_on_segment(&q, &seg, &sec_fls, &analyzers, QueryExecOptions::default())
            .expect("exec fls");
    assert!(res_fls.hits.is_empty());

    // Radial max_distance query returns only near-zero distance twins (docs 0 and 1).
    let radial_q = parse_query_dsl(&format!(
        r#"{{"knn":{{"emb":{{"vector":{vec_json},"max_distance":0.001}}}}}}"#
    ))
    .expect("parse radial");
    let res_radial = execute_query_on_segment(
        &radial_q,
        &seg,
        &sec_all,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec radial");
    let mut ids: Vec<u32> = res_radial.hits.iter().map(|h| h.doc_id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 1]);

    // Post-filtering via bool { must: [knn], filter: [term] }.
    let post_q = parse_query_dsl(&format!(
        r#"{{"bool":{{"must":[{{"knn":{{"emb":{{"vector":{vec_json},"k":4,"rescore":false}}}}}}],"filter":[{{"term":{{"tag":"beta"}}}}]}}}}"#
    ))
    .expect("parse post");
    let res_post = execute_query_on_segment(
        &post_q,
        &seg,
        &sec_dls,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec post");
    assert!(!res_post.hits.is_empty());
    assert!(res_post.hits.iter().all(|h| h.doc_id % 2 == 1));
    assert!(seg.vector_index(FieldId::new(2), &sec_fls).is_none());
}

#[test]
fn nested_knn_parent_diversification_inner_hits_and_dls_fls() {
    use std::collections::HashSet;

    use quorix_index::{
        BlockJoinBlock, BlockJoinWriter, StoredCompressionCodec, StoredFieldsConfig,
        StoredFieldsWriter,
    };
    use quorix_query::{Bm25Params, PreparedInnerHit, extract_inner_hit_defs};

    let num_parents = 12usize;
    let chunks_per_parent = 15usize;
    let dim = 64usize;
    let k = 5usize;
    let total_docs = (num_parents * (chunks_per_parent + 1)) as u32;

    let mut query = vec![0.0f32; dim];
    query[0] = 1.0;

    let mut qseg =
        QsegWriter::new(SegmentUlid::from_bytes([65u8; 16]), total_docs).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 10,
            name: "chunks.emb".to_owned(),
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
        }],
    })
    .expect("field infos");

    let mut sf = StoredFieldsWriter::new(
        StoredFieldsConfig::default().with_compression(StoredCompressionCodec::None),
    )
    .expect("stored writer");
    let mut blocks = Vec::with_capacity(num_parents);
    let mut child_vecs = Vec::with_capacity(num_parents * chunks_per_parent * dim);
    let mut child_doc_ids = Vec::with_capacity(num_parents * chunks_per_parent);

    for p in 0..num_parents {
        let first_doc = (p * (chunks_per_parent + 1)) as u32;
        let parent_doc = first_doc + chunks_per_parent as u32;
        blocks.push(BlockJoinBlock::new(first_doc, parent_doc).expect("valid block"));
        let angle = (p as f32) * 0.08;
        let c0 = angle.cos();
        let c1 = angle.sin();
        for c in 0..chunks_per_parent {
            let mut v = vec![0.0f32; dim];
            v[0] = c0 - (c as f32) * 0.0005;
            v[1] = c1 + (c as f32) * 0.0005;
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
            for x in &mut v {
                *x /= norm;
            }
            child_vecs.extend_from_slice(&v);
            child_doc_ids.push(first_doc + c as u32);
            let src = format!(r#"{{"parent":{p},"chunk":{c}}}"#);
            sf.append_raw_utf8(src.as_bytes()).expect("append child");
        }
        let psrc = format!(r#"{{"parent":{p}}}"#);
        sf.append_raw_utf8(psrc.as_bytes()).expect("append parent");
    }

    let bj = BlockJoinWriter::from_blocks(total_docs, &blocks).expect("block join");
    bj.write_to_qseg(&mut qseg).expect("write block join");
    sf.finish_into_qseg(&mut qseg).expect("finish stored");

    let hnsw = HnswIndex::build_from_flat(
        &child_vecs,
        dim,
        HnswConfig {
            m: 12,
            ef_construction: 48,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 65,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let mut vec_writer = VectorSectionWriter::new();
    vec_writer
        .add_hnsw_field("chunks.emb", child_doc_ids, hnsw, Some(&child_vecs))
        .expect("add hnsw");
    vec_writer.write_to_qseg(&mut qseg).expect("write sec6");

    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let mut dls_bits = FixedBitset::new_all_set(total_docs);
    dls_bits.clear(chunks_per_parent as u32); // Hide Parent 0 (doc 15)!
    let seg = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bytes).expect("open qseg")),
        None,
        Some(Arc::new(StaticDls(Arc::new(dls_bits)))),
    )
    .expect("seg reader");

    let vec_json = format!(
        "[{}]",
        query
            .iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let q = parse_query_dsl(&format!(
        r#"{{
            "nested": {{
                "path": "chunks",
                "score_mode": "max",
                "inner_hits": {{ "size": 3 }},
                "query": {{
                    "knn": {{
                        "chunks.emb": {{
                            "vector": {vec_json},
                            "k": {k},
                            "method_parameters": {{ "ef_search": 48 }}
                        }}
                    }}
                }}
            }}
        }}"#
    ))
    .expect("parse nested knn");

    let analyzers = AnalyzerRegistry::with_builtins();
    let sec_all = SecurityContext::unrestricted();
    let res = execute_query_on_segment(&q, &seg, &sec_all, &analyzers, QueryExecOptions::default())
        .expect("exec nested knn");
    assert_eq!(res.hits.len(), k);
    let unique_parents: HashSet<u32> = res.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(unique_parents.len(), k);
    assert!(
        res.hits
            .iter()
            .any(|h| h.doc_id == chunks_per_parent as u32)
    );

    let cancel = quorix_common::CancellationToken::new();
    let rewritten = quorix_query::rewrite_knn_on_shard(
        q.clone(),
        &quorix_query::KnnRewriteContext {
            segments: &[&seg],
            sec: &sec_all,
            analyzers: &analyzers,
            cancel: &cancel,
            breakers: None,
            keep_explain_meta: true,
            index_ef_search: None,
        },
    )
    .expect("rewrite nested knn");
    let defs = extract_inner_hit_defs(&rewritten).expect("definitions");
    let prepared =
        PreparedInnerHit::new(&defs[0], &seg, &sec_all, &analyzers, Bm25Params::default())
            .expect("inner hits");
    assert_eq!(defs[0].name, "chunks");
    for hit in &res.hits {
        // The candidates are the nearest chunks of this parent; `size` is applied later.
        let candidates = prepared.candidates(hit.doc_id);
        assert!(!candidates.is_empty());
        assert!(candidates.iter().all(|&(doc, _)| doc < hit.doc_id));
    }

    // Active DLS hiding Parent 0 still yields k distinct authorized parents (never Parent 0).
    let sec_dls = sec_all.clone().with_dls(DlsFilter::Predicate {
        expr_hash: 65,
        raw_query_json: r#"{"term":{"tenant":"ok"}}"#.to_owned(),
        has_user_substitution: false,
    });
    let res_dls =
        execute_query_on_segment(&q, &seg, &sec_dls, &analyzers, QueryExecOptions::default())
            .expect("exec nested dls");
    assert_eq!(res_dls.hits.len(), k);
    assert!(
        res_dls
            .hits
            .iter()
            .all(|h| h.doc_id != chunks_per_parent as u32)
    );
    let dls_parents: HashSet<u32> = res_dls.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(dls_parents.len(), k);

    // Fail-closed FLS excluding chunks.emb returns 0 hits.
    let sec_fls = sec_all
        .clone()
        .with_fls(FlsPolicy::Exclude(vec!["chunks.emb".to_owned()]));
    let res_fls =
        execute_query_on_segment(&q, &seg, &sec_fls, &analyzers, QueryExecOptions::default())
            .expect("exec nested fls");
    assert!(res_fls.hits.is_empty());
}

#[test]
fn query_dsl_knn_engine_score_and_radial_parity() {
    use quorix_vector::{BinaryHammingStore, KnnDataType, KnnEngine, KnnSpaceType, ScoreTransform};

    let docs: [f32; 20] = [
        1.0, 0.0, 0.0, 0.0, // doc 0 (d1)
        0.0, 1.0, 0.0, 0.0, // doc 1 (d2)
        -1.0, 0.0, 0.0, 0.0, // doc 2 (d3)
        2.0, 2.0, 0.0, 0.0, // doc 3 (d4)
        0.5, -0.5, 0.5, -0.5, // doc 4 (d5)
    ];
    let make_hnsw = |metric: DistanceMetric| {
        HnswIndex::build_from_flat(
            &docs,
            4,
            HnswConfig {
                m: 4,
                ef_construction: 16,
                metric,
                quantization: HnswQuantization::Fp32,
                block_size: 64,
                seed: 67,
                num_threads: 1,
            },
        )
        .expect("build hnsw")
    };
    let bin_rows: [&[i8]; 4] = [
        &[0, 0, 0, 0],
        &[1, 0, 0, 0],
        &[15, 0, 0, 0],
        &[-1, -1, 0, 0],
    ];
    let bin_store = BinaryHammingStore::from_signed_bytes(32, &bin_rows).expect("bin store");

    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([68u8; 16]), 5).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: [
            ("luc_l2", 1u32),
            ("fai_l2", 2),
            ("nms_cos", 3),
            ("luc_ip", 4),
            ("fai_ip", 5),
            ("luc_ham", 6),
        ]
        .into_iter()
        .map(|(name, field_id)| FieldInfoEntry {
            field_id,
            name: name.to_owned(),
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
        })
        .collect(),
    })
    .expect("field infos");

    let mut sec = VectorSectionWriter::new();
    let doc_ids = vec![0u32, 1, 2, 3, 4];
    sec.add_hnsw_field_with_transform(
        "luc_l2",
        doc_ids.clone(),
        make_hnsw(DistanceMetric::L2),
        None,
        ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float).unwrap(),
    )
    .unwrap();
    sec.add_hnsw_field_with_transform(
        "fai_l2",
        doc_ids.clone(),
        make_hnsw(DistanceMetric::L2),
        None,
        ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::L2, KnnDataType::Float).unwrap(),
    )
    .unwrap();
    sec.add_hnsw_field_with_transform(
        "nms_cos",
        doc_ids.clone(),
        make_hnsw(DistanceMetric::Cosine),
        None,
        ScoreTransform::new(
            KnnEngine::Nmslib,
            KnnSpaceType::CosineSimil,
            KnnDataType::Float,
        )
        .unwrap(),
    )
    .unwrap();
    sec.add_hnsw_field_with_transform(
        "luc_ip",
        doc_ids.clone(),
        make_hnsw(DistanceMetric::InnerProduct),
        None,
        ScoreTransform::new(
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            KnnDataType::Float,
        )
        .unwrap(),
    )
    .unwrap();
    sec.add_hnsw_field_with_transform(
        "fai_ip",
        doc_ids.clone(),
        make_hnsw(DistanceMetric::InnerProduct),
        None,
        ScoreTransform::new(
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            KnnDataType::Float,
        )
        .unwrap(),
    )
    .unwrap();
    sec.add_binary_hamming_field("luc_ham", vec![0, 1, 2, 3], bin_store, KnnEngine::Lucene)
        .unwrap();
    sec.write_to_qseg(&mut qseg).expect("write sec6");
    let (bundle, _) = qseg.into_bytes().expect("bundle");
    let seg = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bundle).expect("open")),
        None,
        None,
    )
    .expect("seg");

    let analyzers = AnalyzerRegistry::with_builtins();
    let sec_all = SecurityContext::unrestricted();
    let run = |dsl: &str| {
        let q = parse_query_dsl(dsl).expect("parse dsl");
        execute_query_on_segment(&q, &seg, &sec_all, &analyzers, QueryExecOptions::default())
            .expect("exec")
    };

    // Lucene vs Faiss L2 max_distance=2.0 boundary difference.
    let r_luc_l2 = run(r#"{"knn":{"luc_l2":{"vector":[1,1,0,0],"max_distance":2.0}}}"#);
    assert_eq!(r_luc_l2.hits.len(), 3);
    assert!((r_luc_l2.hits[0].score - 0.5).abs() < 1e-5);
    assert!((r_luc_l2.hits[2].score - 0.333_333_34).abs() < 1e-5);

    let r_fai_l2 = run(r#"{"knn":{"fai_l2":{"vector":[1,1,0,0],"max_distance":2.0}}}"#);
    assert_eq!(r_fai_l2.hits.len(), 2);

    // NMSLIB cosinesimil scores match OpenSearch 3.10.1 JNI golden output.
    let r_nms_cos = run(r#"{"knn":{"nms_cos":{"vector":[1,1,0,0],"k":5}}}"#);
    assert_eq!(r_nms_cos.hits.len(), 5);
    assert_eq!(r_nms_cos.hits[0].doc_id, 3);
    assert!((r_nms_cos.hits[0].score - 1.0).abs() < 1e-5);
    assert!((r_nms_cos.hits[1].score - 0.853_553_4).abs() < 1e-5);
    assert!((r_nms_cos.hits[4].score - 0.146_446_62).abs() < 1e-5);

    // Lucene vs Faiss innerproduct max_distance sign parity.
    let r_luc_ip = run(r#"{"knn":{"luc_ip":{"vector":[1,1,0,0],"max_distance":0.5}}}"#);
    assert_eq!(r_luc_ip.hits.len(), 3);
    assert!((r_luc_ip.hits[0].score - 5.0).abs() < 1e-5);

    let r_fai_ip = run(r#"{"knn":{"fai_ip":{"vector":[1,1,0,0],"max_distance":0.5}}}"#);
    assert_eq!(r_fai_ip.hits.len(), 4);
    assert!((r_fai_ip.hits[3].score - 1.0).abs() < 1e-5);

    // Binary hamming via Query DSL.
    let r_ham = run(r#"{"knn":{"luc_ham":{"vector":[0,0,0,0],"max_distance":4.0}}}"#);
    assert_eq!(r_ham.hits.len(), 3);
    assert!((r_ham.hits[0].score - 1.0).abs() < 1e-5);
    assert!((r_ham.hits[1].score - 0.5).abs() < 1e-5);
    assert!((r_ham.hits[2].score - 0.2).abs() < 1e-5);

    // Negative max_distance on L2 rejected via Query DSL.
    let bad_q = parse_query_dsl(r#"{"knn":{"luc_l2":{"vector":[1,1,0,0],"max_distance":-1.0}}}"#)
        .expect("parse");
    assert!(matches!(
        execute_query_on_segment(
            &bad_q,
            &seg,
            &sec_all,
            &analyzers,
            QueryExecOptions::default()
        ),
        Err(QuorixError::IllegalArgument { .. })
    ));
}

#[test]
fn root_knn_skips_child_vectors_in_legacy_segment() {
    use quorix_index::{BlockJoinBlock, BlockJoinWriter};

    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([90u8; 16]), 2).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "v".to_owned(),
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
        }],
    })
    .expect("field infos");

    // Legacy segment shape: child doc 0 carries a closer vector than root doc 1 inside root `v`.
    let vecs: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0];
    let hnsw = HnswIndex::build_from_flat(
        &vecs,
        4,
        HnswConfig {
            m: 8,
            ef_construction: 16,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 8,
            seed: 90,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let mut vec_w = VectorSectionWriter::new();
    vec_w
        .add_hnsw_field("v", vec![0, 1], hnsw, Some(&vecs))
        .expect("add hnsw");
    vec_w.write_to_qseg(&mut qseg).expect("write vectors");

    let bj = BlockJoinWriter::from_blocks(2, &[BlockJoinBlock::new(0, 1).expect("block")])
        .expect("block join");
    bj.write_to_qseg(&mut qseg).expect("write block join");

    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let seg = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bytes).expect("open qseg")),
        None,
        None,
    )
    .expect("reader");

    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let cancel = quorix_common::CancellationToken::new();
    let q = parse_query_dsl(r#"{"knn":{"v":{"vector":[1,0,0,0],"k":1}}}"#).expect("parse");
    let rewritten = quorix_query::rewrite_knn_on_shard(
        q,
        &quorix_query::KnnRewriteContext {
            segments: &[&seg],
            sec: &sec,
            analyzers: &analyzers,
            cancel: &cancel,
            breakers: None,
            keep_explain_meta: false,
            index_ef_search: None,
        },
    )
    .expect("rewrite");
    let res = execute_query_on_segment(
        &rewritten,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(
        res.hits[0].doc_id, 1,
        "root knn must ignore child doc 0 even when child vector is closer"
    );
}

#[test]
fn mixed_fp32_and_quantized_segments_share_shard_first_pass_k() {
    let dim = 64usize;
    let mut query = vec![0.0_f32; dim];
    query[0] = 1.0;

    let make_seg = |ulid_byte: u8, n: usize, hnsw: HnswIndex, raw_fp32: Option<&[f32]>| {
        let mut qseg =
            QsegWriter::new(SegmentUlid::from_bytes([ulid_byte; 16]), n as u32).expect("qseg");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "v".to_owned(),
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
            }],
        })
        .expect("field infos");
        let mut vec_w = VectorSectionWriter::new();
        vec_w
            .add_hnsw_field("v", (0..n as u32).collect(), hnsw, raw_fp32)
            .expect("add hnsw");
        vec_w.write_to_qseg(&mut qseg).expect("write vectors");
        let (bytes, _) = qseg.into_bytes().expect("bytes");
        QsegSegmentReader::from_qseg(
            Arc::new(QsegReader::open_bytes(bytes).expect("open qseg")),
            None,
            None,
        )
        .expect("reader")
    };

    // Segment 1 (old FP32, no cold tail): 100 docs very close to query (distance^2 = 0.01 -> score = 1/1.01).
    let fp32_count = 100usize;
    let mut fp32_vecs = vec![0.0_f32; fp32_count * dim];
    for i in 0..fp32_count {
        fp32_vecs[i * dim] = 1.0;
        fp32_vecs[i * dim + 1] = 0.1;
    }
    let fp32_hnsw = HnswIndex::build_from_flat(
        &fp32_vecs,
        dim,
        HnswConfig {
            m: 8,
            ef_construction: 32,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 1,
            num_threads: 1,
        },
    )
    .expect("build fp32 hnsw");
    let seg_fp32 = make_seg(0x11, fp32_count, fp32_hnsw, None);

    // Segment 2 (RaBitQ1 with cold FP32 tail): all indexed vectors are far from query (dist^2 = 100)
    // so Stage-1 quantized scores lose to all 100 FP32 docs, while cold tail doc 0 holds exact query
    // (score = 1.0). With a single shard-level first_pass_k=100 cap, doc 0 must be pruned before
    // Stage-2 rescoring; without the cap, Segment 2 rescores doc 0 and wrongly wins.
    let q_count = 120usize;
    let mut q_indexed = vec![0.0_f32; q_count * dim];
    for i in 0..q_count {
        q_indexed[i * dim] = -9.0;
        q_indexed[i * dim + 2] = (i as f32) * 0.01;
    }
    let mut q_cold = q_indexed.clone();
    q_cold[0..dim].copy_from_slice(&query);
    let q_hnsw = HnswIndex::build_from_flat(
        &q_indexed,
        dim,
        HnswConfig {
            m: 8,
            ef_construction: 32,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ1,
            block_size: 64,
            seed: 2,
            num_threads: 1,
        },
    )
    .expect("build rabitq1 hnsw");
    let seg_q = make_seg(0x22, q_count, q_hnsw, Some(&q_cold));

    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let cancel = quorix_common::CancellationToken::new();
    let q_json = format!(
        r#"{{"knn":{{"v":{{"vector":[{}],"k":1,"rescore":{{"oversample_factor":1.0}}}}}}}}"#,
        query
            .iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let q = parse_query_dsl(&q_json).expect("parse");
    let rewritten = quorix_query::rewrite_knn_on_shard(
        q,
        &quorix_query::KnnRewriteContext {
            segments: &[&seg_fp32, &seg_q],
            sec: &sec,
            analyzers: &analyzers,
            cancel: &cancel,
            breakers: None,
            keep_explain_meta: false,
            index_ef_search: None,
        },
    )
    .expect("rewrite");

    let q_res = execute_query_on_segment(
        &rewritten,
        &seg_q,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec q");
    assert!(
        q_res.hits.is_empty(),
        "quantized segment must be pruned by shard-level first_pass_k=100 cap across mixed FP32+quantized segments, got {:?}",
        q_res.hits
    );
    let fp32_res = execute_query_on_segment(
        &rewritten,
        &seg_fp32,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec fp32");
    assert_eq!(fp32_res.hits.len(), 1);
}
