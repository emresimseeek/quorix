//! Integration tests for `.qseg` Section 6 (`VECTORS` flat FastScan) codec and security boundary.

#![deny(unsafe_code)]

use quorix_common::{EffectiveLiveDocs, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    QsegReader, QsegWriter, VECTOR_SECTION_ALIGN, VectorSectionError, VectorSectionReader,
    VectorSectionWriter,
};
use quorix_vector::{DistanceMetric, FastScanFlatStore, RaBitQBits};

fn make_dataset(count: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut flat = Vec::with_capacity(count * dim);
    for _ in 0..(count * dim) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let v = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        flat.push(v);
    }
    flat
}

#[test]
fn qseg_section6_roundtrip_bit_identical_and_fail_closed_security() {
    let dim = if cfg!(miri) { 64 } else { 128 };
    let count = if cfg!(miri) { 10 } else { 40 };
    let flat1 = make_dataset(count, dim, 11);
    let flat2 = make_dataset(count, dim, 29);
    let query = flat1[0..dim].to_vec();

    let store_1bit =
        FastScanFlatStore::build_from_flat(&flat1, dim, RaBitQBits::One, 64, 101).expect("1bit");
    let store_4bit =
        FastScanFlatStore::build_from_flat(&flat2, dim, RaBitQBits::Four, 64, 202).expect("4bit");
    let doc_ids: Vec<u32> = (0..count as u32).map(|i| i * 2).collect();
    let max_doc = (count as u32) * 2;

    let expected_1bit = store_1bit
        .search_top_k(&query, 5, DistanceMetric::L2)
        .expect("expected 1bit");
    let expected_4bit = store_4bit
        .search_top_k(&query, 5, DistanceMetric::Cosine)
        .expect("expected 4bit");

    let mut sec_writer = VectorSectionWriter::new();
    sec_writer
        .add_flat_fastscan_field("emb_1bit", DistanceMetric::L2, doc_ids.clone(), store_1bit)
        .expect("add 1bit");
    sec_writer
        .add_flat_fastscan_field(
            "emb_4bit",
            DistanceMetric::Cosine,
            doc_ids.clone(),
            store_4bit,
        )
        .expect("add 4bit");

    let ulid = SegmentUlid::from_bytes([7u8; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, max_doc).expect("qseg writer");
    let written_bytes = sec_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("write sec6");
    assert!(written_bytes > 0);
    let (bundle, _) = qseg_writer.into_bytes().expect("bundle");

    let qseg_reader = QsegReader::open_bytes(bundle).expect("open qseg");
    let sec_reader = VectorSectionReader::from_qseg(&qseg_reader)
        .expect("decode sec6")
        .expect("sec6 present");
    assert_eq!(sec_reader.len(), 2);

    // Alignment proof for loaded FastScan stores.
    let f1 = sec_reader.field("emb_1bit").expect("emb_1bit");
    assert_eq!(
        f1.store.blocks().as_ptr() as usize % VECTOR_SECTION_ALIGN,
        0
    );

    let all_live = EffectiveLiveDocs::from_parts(max_doc, None, None);
    let ctx_all = SecurityContext::unrestricted();

    let got_1bit = sec_reader
        .search_scoped(&ctx_all, &all_live, "emb_1bit", &query, 5, None)
        .expect("search 1bit");
    let expected_mapped_1bit: Vec<(u32, u32)> = expected_1bit
        .iter()
        .map(|&(idx, s)| (doc_ids[idx], s.to_bits()))
        .collect();
    let got_mapped_1bit: Vec<(u32, u32)> = got_1bit
        .iter()
        .map(|&(doc, s)| (doc, s.to_bits()))
        .collect();
    assert_eq!(got_mapped_1bit, expected_mapped_1bit);

    let got_4bit = sec_reader
        .search_scoped(&ctx_all, &all_live, "emb_4bit", &query, 5, None)
        .expect("search 4bit");
    let expected_mapped_4bit: Vec<(u32, u32)> = expected_4bit
        .iter()
        .map(|&(idx, s)| (doc_ids[idx], s.to_bits()))
        .collect();
    let got_mapped_4bit: Vec<(u32, u32)> = got_4bit
        .iter()
        .map(|&(doc, s)| (doc, s.to_bits()))
        .collect();
    assert_eq!(got_mapped_4bit, expected_mapped_4bit);

    // Fail-closed FLS: denied field returns empty slice.
    let ctx_fls_deny =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["emb_1bit".to_owned()]));
    assert!(
        sec_reader
            .search_scoped(&ctx_fls_deny, &all_live, "emb_1bit", &query, 5, None)
            .expect("fls search")
            .is_empty()
    );

    // Fail-closed .del tombstone + DLS filtering: hidden top hit never leaks.
    let top_doc = got_1bit[0].0;
    let mut del_live = FixedBitset::new_all_set(max_doc);
    let mut dls_mask = FixedBitset::new_all_set(max_doc);
    del_live.clear(top_doc);
    let second_doc = got_1bit[1].0;
    dls_mask.clear(second_doc);
    let masked_live =
        EffectiveLiveDocs::from_parts(max_doc, Some(del_live.as_view()), Some(dls_mask.as_view()));
    let filtered = sec_reader
        .search_scoped(&ctx_all, &masked_live, "emb_1bit", &query, 5, None)
        .expect("filtered search");
    assert!(
        filtered
            .iter()
            .all(|&(d, _)| d != top_doc && d != second_doc)
    );
}

#[test]
fn qseg_section6_detects_corruption_and_truncation() {
    let dim = 64;
    let flat = make_dataset(8, dim, 5);
    let store =
        FastScanFlatStore::build_from_flat(&flat, dim, RaBitQBits::One, 64, 9).expect("store");
    let mut writer = VectorSectionWriter::new();
    writer
        .add_flat_fastscan_field("vec", DistanceMetric::L2, (0..8).collect(), store)
        .expect("add");
    let encoded = writer.encode().expect("encode");

    // Header CRC corruption.
    let mut bad_header = encoded.clone();
    bad_header[10] ^= 0xff;
    assert!(matches!(
        VectorSectionReader::decode(&bad_header),
        Err(VectorSectionError::ChecksumMismatch(_))
    ));

    // Trailer XXH3-64 corruption.
    let mut bad_trailer = encoded.clone();
    let last = bad_trailer.len() - 1;
    bad_trailer[last] ^= 0x01;
    assert!(matches!(
        VectorSectionReader::decode(&bad_trailer),
        Err(VectorSectionError::ChecksumMismatch(_))
    ));

    // Truncated payload.
    assert!(matches!(
        VectorSectionReader::decode(&encoded[..20]),
        Err(VectorSectionError::InvalidFormat(_))
    ));
}

fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(v) => v,
        std::task::Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
    }
}

#[test]
fn qseg_section6_hnsw_roundtrip_and_exclusive_read_batch_rescoring() {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use quorix_common::QuorixResult;
    use quorix_index::SectionKind;
    use quorix_storage::{
        AlignedBuf, AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
    };
    use quorix_vector::{HnswConfig, HnswIndex, HnswQuantization, HnswSearchParams};

    struct CountingFile<F> {
        inner: F,
        batch_calls: Arc<AtomicUsize>,
        read_at_calls: Arc<AtomicUsize>,
    }

    impl<F: RandomReadWrite> RandomReadWrite for CountingFile<F> {
        async fn read_at(
            &self,
            offset: u64,
            len: usize,
            buf: AlignedBuf,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            self.read_at_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_at(offset, len, buf).await
        }

        async fn read_batch(
            &self,
            ops: Vec<(u64, usize, AlignedBuf)>,
        ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
            self.batch_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_batch(ops).await
        }

        async fn write_at(
            &self,
            offset: u64,
            buf: AlignedBuf,
            sync: SyncMode,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            self.inner.write_at(offset, buf, sync).await
        }

        async fn fsync(&self) -> QuorixResult<()> {
            self.inner.fsync().await
        }

        async fn len(&self) -> QuorixResult<u64> {
            self.inner.len().await
        }
    }

    let dim = 64;
    let count = if cfg!(miri) { 10 } else { 32 };
    let m = if cfg!(miri) { 4 } else { 8 };
    let ef_construction = if cfg!(miri) { 10 } else { 32 };
    let k = if cfg!(miri) { 3 } else { 5 };
    let ef_search = if cfg!(miri) { 10 } else { 24 };
    let query_row = if cfg!(miri) { 3usize } else { 5usize };
    let expected_top_doc = 100 + query_row as u32;

    let flat = make_dataset(count, dim, 123);
    let query = flat[query_row * dim..(query_row + 1) * dim].to_vec();
    let doc_ids: Vec<u32> = (0..count as u32).map(|i| 100 + i).collect();
    let max_doc = 100 + count as u32;

    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m,
            ef_construction,
            quantization: HnswQuantization::RaBitQ4,
            block_size: 64,
            metric: DistanceMetric::L2,
            seed: 55,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let flat_store =
        FastScanFlatStore::build_from_flat(&flat, dim, RaBitQBits::One, 64, 19).expect("flat");

    let mut sec_writer = VectorSectionWriter::new();
    sec_writer
        .add_flat_fastscan_field("flat_emb", DistanceMetric::L2, doc_ids.clone(), flat_store)
        .expect("add flat");
    sec_writer
        .add_hnsw_field("hnsw_emb", doc_ids.clone(), hnsw, Some(&flat))
        .expect("add hnsw");

    let ulid = SegmentUlid::from_bytes([9u8; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, max_doc).expect("qseg writer");
    sec_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("write sec6");
    let (bundle, _) = qseg_writer.into_bytes().expect("bundle");

    // Persist `.qseg` into SimStorageIo so rescoring runs against a real RandomReadWrite handle.
    let sim = SimStorageIo::new();
    let path = PathBuf::from("seg_hnsw.qseg");
    let raw_file =
        block_on_ready(sim.open_buffered(&path, OpenFlags::create_truncate())).expect("open write");
    let pool = AlignedBufPool::with_capacity(32);
    let mut write_buf = pool.acquire(bundle.len().next_multiple_of(4096));
    write_buf.copy_from_slice(&bundle);
    let (wr, _) = block_on_ready(raw_file.write_at(0, write_buf, SyncMode::Dsync));
    wr.expect("write bundle");

    let qseg_reader = QsegReader::open_bytes(bundle).expect("open qseg");
    let sec_entry = qseg_reader
        .section_entry(SectionKind::Vectors)
        .expect("sec6 entry");
    let sec_reader = VectorSectionReader::from_qseg(&qseg_reader)
        .expect("decode sec6")
        .expect("sec6 present");
    assert_eq!(sec_reader.len(), 2);

    let batch_calls = Arc::new(AtomicUsize::new(0));
    let read_at_calls = Arc::new(AtomicUsize::new(0));
    let counting = CountingFile {
        inner: raw_file,
        batch_calls: Arc::clone(&batch_calls),
        read_at_calls: Arc::clone(&read_at_calls),
    };

    let ctx_all = SecurityContext::unrestricted();
    let all_live = EffectiveLiveDocs::from_parts(max_doc, None, None);
    let params = HnswSearchParams::new(k)
        .with_ef_search(ef_search)
        .with_oversample_factor(3.0);
    let (hits, stats) = block_on_ready(sec_reader.search_hnsw_rescored_scoped(
        &ctx_all,
        &all_live,
        "hnsw_emb",
        &query,
        &params,
        sec_entry.offset,
        &counting,
        &pool,
    ))
    .expect("rescored search");

    assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(read_at_calls.load(Ordering::SeqCst), 0);
    assert_eq!(stats.batch_calls, 1);
    assert!(stats.vectors_fetched >= k);
    assert_eq!(hits[0].0, expected_top_doc);
    assert!(hits[0].1.abs() < 1.0e-5);

    // Fail-closed FLS: denied field returns empty with zero I/O.
    let ctx_deny =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["hnsw_emb".to_owned()]));
    let (denied, denied_stats) = block_on_ready(sec_reader.search_hnsw_rescored_scoped(
        &ctx_deny,
        &all_live,
        "hnsw_emb",
        &query,
        &params,
        sec_entry.offset,
        &counting,
        &pool,
    ))
    .expect("denied search");
    assert!(denied.is_empty());
    assert_eq!(denied_stats.batch_calls, 0);
    assert_eq!(batch_calls.load(Ordering::SeqCst), 1);

    // Fail-closed DLS/tombstone mask hides expected_top_doc.
    let mut live_bits = FixedBitset::new_all_set(max_doc);
    live_bits.clear(expected_top_doc);
    let masked = EffectiveLiveDocs::from_parts(max_doc, Some(live_bits.as_view()), None);
    let (filtered, _) = block_on_ready(sec_reader.search_hnsw_rescored_scoped(
        &ctx_all,
        &masked,
        "hnsw_emb",
        &query,
        &params,
        sec_entry.offset,
        &counting,
        &pool,
    ))
    .expect("filtered search");
    assert!(filtered.iter().all(|&(d, _)| d != expected_top_doc));
}

#[test]
fn scoped_vector_reader_enforces_dls_exact_twin_exclusion_and_rescore() {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use quorix_common::{DlsFilter, FieldId, QuorixResult};
    use quorix_index::{
        DlsBitsetProvider, FieldInfoEntry, FieldInfosProto, QsegSegmentReader, SegmentReader,
    };
    use quorix_storage::{
        AlignedBuf, AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
    };
    use quorix_vector::{
        FilterExecutionMode, FilteredSearchParams, HnswConfig, HnswIndex, HnswQuantization,
    };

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

    struct CountingFile<F> {
        inner: F,
        batch_calls: Arc<AtomicUsize>,
    }

    impl<F: RandomReadWrite> RandomReadWrite for CountingFile<F> {
        async fn read_at(
            &self,
            offset: u64,
            len: usize,
            buf: AlignedBuf,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            self.inner.read_at(offset, len, buf).await
        }

        async fn read_batch(
            &self,
            ops: Vec<(u64, usize, AlignedBuf)>,
        ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
            self.batch_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_batch(ops).await
        }

        async fn write_at(
            &self,
            offset: u64,
            buf: AlignedBuf,
            sync: SyncMode,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            self.inner.write_at(offset, buf, sync).await
        }

        async fn fsync(&self) -> QuorixResult<()> {
            self.inner.fsync().await
        }

        async fn len(&self) -> QuorixResult<u64> {
            self.inner.len().await
        }
    }

    let dim = 64;
    let count = if cfg!(miri) { 10 } else { 24 };
    let mut flat = make_dataset(count, dim, 777);
    // Doc 0 is an exact 0.0-distance twin of the query, hidden by active DLS!
    let query = flat[2 * dim..3 * dim].to_vec();
    flat[0..dim].copy_from_slice(&query);

    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: if cfg!(miri) { 4 } else { 8 },
            ef_construction: if cfg!(miri) { 12 } else { 32 },
            quantization: HnswQuantization::RaBitQ4,
            block_size: 64,
            metric: DistanceMetric::L2,
            seed: 63,
            num_threads: 1,
        },
    )
    .expect("build hnsw");

    let doc_ids: Vec<u32> = (0..count as u32).collect();
    let max_doc = count as u32;
    let mut sec_writer = VectorSectionWriter::new();
    sec_writer
        .add_hnsw_field("emb", doc_ids, hnsw, Some(&flat))
        .expect("add hnsw");

    let mut qseg_writer =
        QsegWriter::new(SegmentUlid::from_bytes([63u8; 16]), max_doc).expect("qseg writer");
    qseg_writer
        .add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 7,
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
            }],
        })
        .expect("field infos");
    sec_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("write sec6");
    let (bundle, _) = qseg_writer.into_bytes().expect("bundle");

    let sim = SimStorageIo::new();
    let path = PathBuf::from("seg_scoped_vec.qseg");
    let raw_file =
        block_on_ready(sim.open_buffered(&path, OpenFlags::create_truncate())).expect("open write");
    let pool = AlignedBufPool::with_capacity(32);
    let mut write_buf = pool.acquire(bundle.len().next_multiple_of(4096));
    write_buf.copy_from_slice(&bundle);
    let (wr, _) = block_on_ready(raw_file.write_at(0, write_buf, SyncMode::Dsync));
    wr.expect("write bundle");

    let mut dls_bits = FixedBitset::new_all_set(max_doc);
    dls_bits.clear(0); // Hide exact 0.0-distance twin doc 0!
    let seg_reader = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bundle).expect("open qseg")),
        None,
        Some(Arc::new(StaticDls(Arc::new(dls_bits)))),
    )
    .expect("segment reader");

    let ctx_dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: "{\"term\":{\"tenant\":\"allowed\"}}".to_owned(),
        has_user_substitution: false,
    });
    let ctx_fls_deny = ctx_dls
        .clone()
        .with_fls(FlsPolicy::Exclude(vec!["emb".to_owned()]));

    // Fail-closed FLS returns None before any vector I/O.
    assert!(
        seg_reader
            .vector_index(FieldId::new(7), &ctx_fls_deny)
            .is_none()
    );

    let scoped = seg_reader
        .vector_index(FieldId::new(7), &ctx_dls)
        .expect("scoped vector reader");
    assert_eq!(scoped.doc_count_with_vectors(), count);
    assert_eq!(scoped.metric(), Some(DistanceMetric::L2));

    let k = if cfg!(miri) { 3 } else { 5 };
    let params_pre = FilteredSearchParams::new(k)
        .with_ef_search(if cfg!(miri) { 12 } else { 24 })
        .with_brute_force_threshold(0)
        .with_oversample_factor(2.0);
    let (pre_hits, _) = scoped
        .search_filtered(&query, None, &params_pre)
        .expect("pre filter");
    assert!(pre_hits.iter().all(|&(d, _)| d != 0));
    assert!(pre_hits.iter().any(|&(d, _)| d == 2));

    // PostFilter mode MUST STILL exclude DLS-hidden doc 0 even when user_filter explicitly names doc 0.
    let mut user_filter = roaring::RoaringBitmap::new();
    user_filter.insert(0);
    user_filter.insert(2);
    user_filter.insert(3);
    let params_post = FilteredSearchParams::new(k)
        .with_ef_search(if cfg!(miri) { 12 } else { 24 })
        .with_brute_force_threshold(0)
        .with_filter_mode(FilterExecutionMode::PostFilter)
        .with_oversample_factor(1.0);
    let (post_hits, _) = scoped
        .search_filtered(&query, Some(&user_filter), &params_post)
        .expect("post filter");
    assert!(post_hits.iter().all(|&(d, _)| d != 0));
    assert!(post_hits.iter().all(|&(d, _)| user_filter.contains(d)));
    assert_eq!(post_hits[0].0, 2);

    // Rescored search uses exactly 1 read_batch call and never returns doc 0.
    let batch_calls = Arc::new(AtomicUsize::new(0));
    let counting = CountingFile {
        inner: raw_file,
        batch_calls: Arc::clone(&batch_calls),
    };
    let (rescored, _, rstats) = block_on_ready(scoped.search_filtered_rescored(
        &query,
        None,
        &params_pre,
        &counting,
        &pool,
    ))
    .expect("rescored");
    assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(rstats.batch_calls, 1);
    assert_eq!(rescored[0].0, 2);
    assert!(rescored[0].1.abs() < 1.0e-5);
    assert!(rescored.iter().all(|&(d, _)| d != 0));
}

#[test]
fn knn_vector_mapping_validation_immutability_and_roundtrip() {
    use quorix_common::{KnnDataType, KnnEngine, KnnMethodName, KnnSpaceType, KnnVectorMode};
    use quorix_index::{parse_mapping_body, render_mapping_json};

    // Valid lucene, faiss, nmslib, binary/hamming, and on_disk declarations.
    let valid_json = br#"{
        "properties": {
            "v_luc": {
                "type": "knn_vector",
                "dimension": 4,
                "data_type": "byte",
                "space_type": "cosinesimil",
                "method": { "name": "hnsw", "engine": "lucene", "space_type": "cosinesimil", "parameters": { "m": 16, "ef_construction": 128 } }
            },
            "v_fai": {
                "type": "knn_vector",
                "dimension": 8,
                "mode": "on_disk",
                "method": { "name": "hnsw", "engine": "faiss", "space_type": "innerproduct", "parameters": { "m": 32, "ef_search": 64 } }
            },
            "v_nms": {
                "type": "knn_vector",
                "dimension": 4,
                "method": { "name": "hnsw", "engine": "nmslib", "space_type": "l2" }
            },
            "v_bin": {
                "type": "knn_vector",
                "dimension": 32,
                "data_type": "binary",
                "method": { "name": "hnsw", "engine": "faiss" }
            }
        }
    }"#;
    let mapping = parse_mapping_body("idx-knn", valid_json).expect("valid knn mappings");
    let v_luc = mapping.fields["v_luc"].knn.expect("v_luc knn");
    assert_eq!(v_luc.effective_engine(), KnnEngine::Lucene);
    assert_eq!(v_luc.data_type, KnnDataType::Byte);
    assert_eq!(v_luc.space_type, KnnSpaceType::CosineSimil);

    let v_fai = mapping.fields["v_fai"].knn.expect("v_fai knn");
    assert_eq!(v_fai.mode, KnnVectorMode::OnDisk);
    assert_eq!(v_fai.effective_engine(), KnnEngine::Faiss);
    assert_eq!(v_fai.space_type, KnnSpaceType::InnerProduct);
    assert_eq!(v_fai.method.unwrap().name, KnnMethodName::Hnsw);

    let v_nms = mapping.fields["v_nms"].knn.expect("v_nms knn");
    assert_eq!(v_nms.effective_engine(), KnnEngine::Nmslib);
    assert_eq!(v_nms.space_type, KnnSpaceType::L2);

    let v_bin = mapping.fields["v_bin"].knn.expect("v_bin knn");
    assert_eq!(v_bin.data_type, KnnDataType::Binary);
    assert_eq!(v_bin.space_type, KnnSpaceType::Hamming);

    // Round-trip render -> re-parse preserves exact canonical KnnVectorConfig.
    let rendered = render_mapping_json(&mapping).expect("render mapping");
    let reparsed = parse_mapping_body("idx-knn", rendered.as_bytes()).expect("reparse rendered");
    assert_eq!(reparsed.fields["v_luc"].knn, Some(v_luc));
    assert_eq!(reparsed.fields["v_fai"].knn, Some(v_fai));
    assert_eq!(reparsed.fields["v_nms"].knn, Some(v_nms));
    assert_eq!(reparsed.fields["v_bin"].knn, Some(v_bin));

    // Reject invalid combinations matching OpenSearch 3.10.1.
    for bad in [
        r#"{"properties":{"v":{"type":"knn_vector"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":0}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":12,"data_type":"binary"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":4,"space_type":"hamming","data_type":"float"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":32,"space_type":"l2","data_type":"binary"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":4,"space_type":"l2","method":{"name":"hnsw","engine":"faiss","space_type":"cosinesimil"}}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":4,"data_type":"byte","space_type":"cosinesimil","method":{"name":"hnsw","engine":"faiss"}}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":4,"data_type":"byte","method":{"name":"hnsw","engine":"nmslib"}}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":32,"data_type":"binary","space_type":"hamming","method":{"name":"hnsw","engine":"nmslib"}}}}"#,
    ] {
        assert!(
            parse_mapping_body("idx-knn", bad.as_bytes()).is_err(),
            "expected mapping rejection for {bad}"
        );
    }

    // Immutability check against existing mapping.
    let changed = br#"{"properties":{"v_nms":{"type":"knn_vector","dimension":4,"method":{"name":"hnsw","engine":"faiss","space_type":"l2"}}}}"#;
    assert!(
        quorix_index::parse_put_mapping_delta(
            "idx-knn",
            quorix_common::IndexUuid::from_bytes([1u8; 16]),
            &mapping,
            changed,
        )
        .is_err()
    );
}

#[test]
fn section6_score_transform_binary_hamming_and_single_transform_rescore() {
    use quorix_common::{DlsFilter, FieldId, KnnDataType, KnnEngine, KnnSpaceType};
    use quorix_index::{
        FieldInfoEntry, FieldInfosProto, QsegSegmentReader, SectionKind, SegmentReader,
        VectorLayoutKind,
    };
    use quorix_storage::{
        AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
    };
    use quorix_vector::{
        BinaryHammingStore, FilteredSearchParams, HnswConfig, HnswIndex, HnswQuantization,
        RadialConstraint, ScoreTransform,
    };
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::task::{Context, Poll, Waker};

    fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
        let mut pinned = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("unexpected Poll::Pending"),
        }
    }

    struct StaticDls(Arc<FixedBitset>);
    impl quorix_index::DlsBitsetProvider for StaticDls {
        fn dls_bitset(
            &self,
            _seg_ulid: SegmentUlid,
            _sec: &SecurityContext,
        ) -> Option<Arc<FixedBitset>> {
            Some(Arc::clone(&self.0))
        }
    }

    let float_docs: [f32; 20] = [
        1.0, 0.0, 0.0, 0.0, // doc 0
        0.0, 1.0, 0.0, 0.0, // doc 1
        -1.0, 0.0, 0.0, 0.0, // doc 2
        2.0, 2.0, 0.0, 0.0, // doc 3
        0.5, -0.5, 0.5, -0.5, // doc 4
    ];
    let q_float = [1.0_f32, 1.0, 0.0, 0.0];
    let hnsw = HnswIndex::build_from_flat(
        &float_docs,
        4,
        HnswConfig {
            m: 4,
            ef_construction: 16,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 67,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let fai_l2 = ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::L2, KnnDataType::Float)
        .expect("fai l2");

    let bin_rows: [&[i8]; 4] = [
        &[0, 0, 0, 0],
        &[1, 0, 0, 0],
        &[15, 0, 0, 0],
        &[-1, -1, 0, 0],
    ];
    let bin_store = BinaryHammingStore::from_signed_bytes(32, &bin_rows).expect("bin store");
    assert_eq!(VectorLayoutKind::BinaryHamming as u32, 3);

    let mut sec = VectorSectionWriter::new();
    sec.add_hnsw_field_with_transform(
        "emb_fai_l2",
        vec![0, 1, 2, 3, 4],
        hnsw,
        Some(&float_docs),
        fai_l2,
    )
    .expect("add hnsw transform");
    sec.add_binary_hamming_field("emb_bin", vec![0, 1, 2, 3], bin_store, KnnEngine::Lucene)
        .expect("add binary");

    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([67u8; 16]), 5).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "emb_fai_l2".to_owned(),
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
            FieldInfoEntry {
                field_id: 2,
                name: "emb_bin".to_owned(),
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
    sec.write_to_qseg(&mut qseg).expect("write sec6");
    let (bundle, _) = qseg.into_bytes().expect("bundle");

    let sim = SimStorageIo::new();
    let path = PathBuf::from("seg_sec6_transform.qseg");
    let raw_file =
        block_on_ready(sim.open_buffered(&path, OpenFlags::create_truncate())).expect("open");
    let pool = AlignedBufPool::with_capacity(16);
    let mut wbuf = pool.acquire(bundle.len().next_multiple_of(4096));
    wbuf.copy_from_slice(&bundle);
    let (wr, _) = block_on_ready(raw_file.write_at(0, wbuf, SyncMode::Dsync));
    wr.expect("write");

    let mut dls = FixedBitset::new_all_set(5);
    dls.clear(0); // Hide doc 0 in both fields.
    let qseg_arc = Arc::new(QsegReader::open_bytes(bundle).expect("open qseg"));
    let sec_reader = VectorSectionReader::from_qseg(&qseg_arc)
        .expect("read")
        .expect("sec6");
    assert_eq!(sec_reader.len(), 2);
    assert_eq!(
        sec_reader.hnsw_field("emb_fai_l2").unwrap().score_transform,
        Some(fai_l2)
    );
    let bin_field = sec_reader.binary_field("emb_bin").expect("emb_bin");
    assert_eq!(bin_field.score_transform.engine, KnnEngine::Lucene);
    let _ = SectionKind::Vectors;

    let seg = QsegSegmentReader::from_qseg(
        Arc::clone(&qseg_arc),
        None,
        Some(Arc::new(StaticDls(Arc::new(dls)))),
    )
    .expect("seg reader");

    let ctx_dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 67,
        raw_query_json: "{}".to_owned(),
        has_user_substitution: false,
    });
    let ctx_fls_deny = ctx_dls
        .clone()
        .with_fls(FlsPolicy::Exclude(vec!["emb_bin".to_owned()]));
    assert!(seg.vector_index(FieldId::new(2), &ctx_fls_deny).is_none());

    let hnsw_view = seg
        .vector_index(FieldId::new(1), &ctx_dls)
        .expect("hnsw view");
    assert_eq!(hnsw_view.score_transform(), Some(fai_l2));
    let (rescored, _, rstats) = block_on_ready(hnsw_view.search_filtered_rescored(
        &q_float,
        None,
        &FilteredSearchParams::radial_only(RadialConstraint::MaxDistance(2.0)),
        &raw_file,
        &pool,
    ))
    .expect("rescored");
    assert_eq!(rstats.batch_calls, 1);
    // Faiss L2 max_distance=2.0 excludes doc 3 (d^2 == 2.0), DLS excludes doc 0 -> only doc 1.
    assert_eq!(rescored.len(), 1);
    assert_eq!(rescored[0].0, 1);
    assert!((rescored[0].1 - 0.5).abs() < 1e-5);

    let bin_view = seg
        .vector_index(FieldId::new(2), &ctx_dls)
        .expect("bin view");
    let (bin_hits, _) = bin_view
        .search_filtered(
            &[0.0, 0.0, 0.0, 0.0],
            None,
            &FilteredSearchParams::radial_only(RadialConstraint::MaxDistance(4.0)),
        )
        .expect("bin search");
    // DLS hides doc 0; Lucene hamming max_distance=4.0 includes doc 1 (1 bit, 0.5) & doc 2 (4 bits, 0.2).
    assert_eq!(bin_hits.len(), 2);
    assert_eq!(bin_hits[0].0, 1);
    assert!((bin_hits[0].1 - 0.5).abs() < 1e-5);
    assert_eq!(bin_hits[1].0, 2);
    assert!((bin_hits[1].1 - 0.2).abs() < 1e-5);
}

#[test]
fn vector_section_decode_accounts_and_enforces_knn_breaker() {
    use quorix_common::{BreakerKind, BreakerLimits, CircuitBreakerRegistry, QuorixError};
    use quorix_vector::{HnswConfig, HnswIndex, HnswQuantization};

    let dim = 16usize;
    let count = 64usize;
    let flat: Vec<f32> = (0..count * dim).map(|i| (i as f32) * 0.01).collect();
    let doc_ids: Vec<u32> = (0..count as u32).collect();
    let store = FastScanFlatStore::build_from_flat(&flat, dim, RaBitQBits::One, 64, 7).unwrap();
    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 4,
            ef_construction: 16,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ4,
            block_size: 64,
            seed: 9,
            num_threads: 1,
        },
    )
    .unwrap();
    let mut writer = VectorSectionWriter::new();
    writer
        .add_flat_fastscan_field("emb_flat", DistanceMetric::L2, doc_ids.clone(), store)
        .unwrap();
    writer
        .add_hnsw_field("emb_hnsw", doc_ids, hnsw, None)
        .unwrap();
    let encoded = writer.encode().unwrap();

    let uncounted = VectorSectionReader::decode(&encoded).unwrap();
    let expected = uncounted.heap_bytes() as u64;
    assert!(expected > 0);
    // Estimate must stay within actual allocated vector heap (excluding small Vec overhead).
    assert!(
        expected >= (count * dim / 2) as u64 + (count * 4 * 2) as u64,
        "heap estimate {expected} missed per-vector arrays"
    );

    let limits = BreakerLimits {
        parent: expected * 2,
        request: expected,
        in_flight_requests: expected,
        fielddata: expected,
        knn: expected,
        script: expected,
    };
    let reg = CircuitBreakerRegistry::with_batch_size(limits, 0);
    let reader = VectorSectionReader::decode_with_breakers(&encoded, Some(&reg)).unwrap();
    assert_eq!(reg.estimated_bytes(BreakerKind::Knn), expected);
    assert_eq!(reg.estimated_bytes(BreakerKind::Parent), expected);
    drop(reader);
    assert_eq!(reg.estimated_bytes(BreakerKind::Knn), 0);
    assert_eq!(reg.estimated_bytes(BreakerKind::Parent), 0);

    let tight = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            knn: expected - 1,
            ..limits
        },
        0,
    );
    let err = VectorSectionReader::decode_with_breakers(&encoded, Some(&tight)).unwrap_err();
    assert!(matches!(
        err,
        VectorSectionError::CircuitBreaking(QuorixError::CircuitBreaking { .. })
    ));
    assert_eq!(tight.estimated_bytes(BreakerKind::Knn), 0);
}

#[test]
fn rescore_vec_indices_mmap_enforces_live_docs_and_bounds() {
    use quorix_vector::{FilteredSearchParams, HnswConfig, HnswIndex, HnswQuantization};

    let dim = 64;
    let count = 16usize;
    let flat = make_dataset(count, dim, 42);
    let doc_ids: Vec<u32> = (0..count as u32).collect();
    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 8,
            ef_construction: 32,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ1,
            block_size: 64,
            seed: 7,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let mut writer = VectorSectionWriter::new();
    writer
        .add_hnsw_field("v", doc_ids, hnsw, Some(&flat))
        .expect("add hnsw with cold tail");
    let encoded = writer.encode().expect("encode section 6");
    let reader = VectorSectionReader::decode(&encoded).expect("decode section 6");

    // Mask out doc 0 via live-docs bitmap; rescore_vec_indices_mmap must exclude doc 0 and
    // safely ignore out-of-bounds vector ordinal 999.
    let mut del_live = FixedBitset::new_all_set(count as u32);
    del_live.clear(0);
    let live = EffectiveLiveDocs::from_parts(count as u32, Some(del_live.as_view()), None);
    let scoped = reader
        .scoped_vector_reader(
            &SecurityContext::unrestricted(),
            live,
            quorix_common::FieldId::new(1),
            "v",
            Some(0),
        )
        .expect("scoped reader")
        .with_section_bytes(Some(&encoded));
    let query = &flat[0..dim];
    let params = FilteredSearchParams::new(5);
    let rescored = scoped
        .rescore_vec_indices_mmap(query, &[0, 1, 2, 999], &params)
        .expect("rescore");
    let returned_ids: Vec<u32> = rescored.iter().map(|&(d, _)| d).collect();
    assert!(
        !returned_ids.contains(&0),
        "deleted doc 0 must not be returned by rescore"
    );
    assert_eq!(returned_ids, vec![1, 2]);
}

#[test]
fn decode_open_skips_cold_fp32_tail_checksum_while_full_decode_rejects() {
    use quorix_vector::{HnswConfig, HnswIndex, HnswQuantization};
    let dim = 64;
    let count = 16usize;
    let flat = make_dataset(count, dim, 19);
    let doc_ids: Vec<u32> = (0..count as u32).collect();
    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 8,
            ef_construction: 32,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ1,
            block_size: 64,
            seed: 11,
            num_threads: 1,
        },
    )
    .expect("build hnsw");
    let mut writer = VectorSectionWriter::new();
    writer
        .add_hnsw_field("v", doc_ids, hnsw, Some(&flat))
        .expect("add hnsw with cold tail");
    let encoded = writer.encode().expect("encode section 6");

    let decoded = VectorSectionReader::decode(&encoded).expect("clean decode");
    let fp32_off = decoded
        .hnsw_field("v")
        .expect("field")
        .fp32_section_rel_offset
        .expect("cold tail offset") as usize;

    // 1. Flip a byte inside the cold FP32 tail: open succeeds without touching the tail,
    //    while full decode (used by merge/scrub) rejects the checksum mismatch.
    let mut bad_tail = encoded.clone();
    bad_tail[fp32_off + 16] ^= 0xff;
    assert!(
        VectorSectionReader::decode_open_with_breakers(&bad_tail, None).is_ok(),
        "segment open must skip full-section XXH3-64 when a cold FP32 tail is present"
    );
    assert!(matches!(
        VectorSectionReader::decode(&bad_tail),
        Err(VectorSectionError::ChecksumMismatch(_))
    ));

    // 2. Flip a byte in the header CRC region: open MUST still reject.
    let mut bad_header = encoded.clone();
    bad_header[12] ^= 0xff;
    assert!(matches!(
        VectorSectionReader::decode_open_with_breakers(&bad_header, None),
        Err(VectorSectionError::ChecksumMismatch(_))
    ));

    // 3. No cold tail: open MUST still verify the trailing XXH3-64 checksum.
    let hnsw_no_tail = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: 8,
            ef_construction: 32,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 11,
            num_threads: 1,
        },
    )
    .expect("build fp32 hnsw");
    let mut w2 = VectorSectionWriter::new();
    w2.add_hnsw_field("v", (0..count as u32).collect(), hnsw_no_tail, None)
        .expect("add fp32 hnsw");
    let mut no_tail = w2.encode().expect("encode");
    let last = no_tail.len() - 1;
    no_tail[last] ^= 0x01;
    assert!(matches!(
        VectorSectionReader::decode_open_with_breakers(&no_tail, None),
        Err(VectorSectionError::ChecksumMismatch(_))
    ));
}
