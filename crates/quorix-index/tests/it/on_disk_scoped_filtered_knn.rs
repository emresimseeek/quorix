//! Integration tests verifying fail-closed `SecurityContext` FLS + DLS filtering on `on_disk`
//! `.qvec` k-NN search through `ScopedVectorReader::search_on_disk_filtered`.

use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{
    EffectiveLiveDocs, FieldId, FixedBitset, FlsPolicy, KnnCompressionLevel, SecurityContext,
    SegmentUlid,
};
use quorix_index::{OnDiskQvecFieldRef, VectorSectionReader, VectorSectionWriter};
use quorix_storage::{AlignedBufPool, SimStorageIo};
use quorix_vector::{
    DiskAnnSegment, DistanceMetric, FilteredDiskAnnParams, OnDiskFilterPath, QvecReader,
    QvecVectorEncoding, VamanaConfig, write_diskann_segment,
};
use roaring::RoaringBitmap;

fn block_on_sync<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
    }
}

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    }
}

#[test]
fn scoped_vector_reader_enforces_fls_dls_on_both_on_disk_paths() {
    let n = 128usize;
    let dim = 64usize;
    let mut rng = TestRng(0x0CAF_E107);
    let mut flat = vec![0.0_f32; n * dim];
    for v in &mut flat {
        *v = rng.next_signed();
    }
    // Make doc 0 an exact match to the query so it would always win if not blocked by DLS.
    let query: Vec<f32> = flat[0..dim].to_vec();
    let doc_ids: Vec<u32> = (0..n as u32).collect();

    let config = VamanaConfig {
        max_degree: 20,
        search_list_size: 40,
        alpha: 1.2,
        compression_level: KnnCompressionLevel::X32,
        qvec_encoding: QvecVectorEncoding::Fp32,
        metric: DistanceMetric::L2,
        seed: 42,
        ..VamanaConfig::default()
    };

    let io = SimStorageIo::new();
    io.create_dir_all(Path::new("/diskann"))
        .expect("create /diskann");
    let pool = AlignedBufPool::new();
    let qvec_path = Path::new("/diskann/seg_scoped.qvec");
    let ulid = SegmentUlid::from_bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);

    let (_graph, ram_codes, _summary) = block_on_sync(write_diskann_segment(
        &io,
        &pool,
        qvec_path,
        ulid.to_bytes(),
        7,
        doc_ids,
        &flat,
        dim,
        &config,
        None,
    ))
    .expect("write_diskann_segment");

    let qvec_reader =
        Arc::new(block_on_sync(QvecReader::open(&io, pool, qvec_path)).expect("QvecReader::open"));
    let seg = DiskAnnSegment::from_reader(qvec_reader, 0, ram_codes).expect("DiskAnnSegment");

    // Build Section 6 containing only the metadata-only on_disk .qvec field reference.
    let mut writer = VectorSectionWriter::new();
    writer
        .add_on_disk_qvec_field(OnDiskQvecFieldRef::new(
            "embedding",
            "seg_scoped.qvec",
            7,
            QvecVectorEncoding::Fp32,
            DistanceMetric::L2,
            dim as u32,
            n as u32,
            20,
            None,
        ))
        .expect("add_on_disk_qvec_field");
    let sec_bytes = writer.encode().expect("encode Section 6");
    let sec_reader = VectorSectionReader::decode(&sec_bytes).expect("decode Section 6");

    // 1. FLS deny: scoped_vector_reader returns None, and direct call returns empty with 0 IOPS.
    let ctx_fls_deny =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["embedding".to_owned()]));
    assert!(
        sec_reader
            .scoped_vector_reader(
                &ctx_fls_deny,
                EffectiveLiveDocs::from_parts(n as u32, None, None),
                FieldId::new(7),
                "embedding",
                None,
            )
            .is_none()
    );

    let ctx_allow = SecurityContext::unrestricted();

    // 2. DLS blocks even-numbered docs (including exact match doc 0): RAM fast-path (<= 20%).
    let mut dls_bits = FixedBitset::new_empty(n as u32);
    for doc_id in (0..n as u32).filter(|d| d % 2 == 1) {
        dls_bits.set(doc_id);
    }
    let eff_live = EffectiveLiveDocs::from_parts(n as u32, None, Some(dls_bits.as_view()));
    let scoped = sec_reader
        .scoped_vector_reader(&ctx_allow, eff_live, FieldId::new(7), "embedding", None)
        .expect("scoped on_disk reader");

    // Query DSL filter narrows to ~12% of total docs -> RamRabitqFastPath with 0 graph-hop IOPS.
    let mut q_filter = RoaringBitmap::new();
    for doc_id in 0..32u32 {
        q_filter.insert(doc_id);
    }
    let (hits, stats) = block_on_sync(scoped.search_on_disk_filtered(
        "embedding",
        &ctx_allow,
        &seg,
        &query,
        Some(&q_filter),
        &FilteredDiskAnnParams::new(5),
    ))
    .expect("fast-path scoped search");
    assert_eq!(stats.path, OnDiskFilterPath::RamRabitqFastPath);
    assert_eq!(stats.graph_hop_iops, 0);
    assert_eq!(stats.rescore_read_ops, 1);
    assert_eq!(hits.len(), 5);
    for hit in &hits {
        assert_eq!(
            hit.doc_id % 2,
            1,
            "DLS leaked unauthorized doc {}",
            hit.doc_id
        );
        assert!(q_filter.contains(hit.doc_id));
    }

    // 3. DLS-only (50% selectivity > 20%) -> DiskVamanaBeam with zero unauthorized leakage.
    let (hits_beam, stats_beam) = block_on_sync(scoped.search_on_disk_filtered(
        "embedding",
        &ctx_allow,
        &seg,
        &query,
        None,
        &FilteredDiskAnnParams::new(8).with_l_search(32),
    ))
    .expect("beam scoped search");
    assert_eq!(stats_beam.path, OnDiskFilterPath::DiskVamanaBeam);
    assert!(stats_beam.graph_hop_iops > 0);
    assert_eq!(hits_beam.len(), 8);
    for hit in &hits_beam {
        assert_eq!(
            hit.doc_id % 2,
            1,
            "DLS leaked unauthorized doc {} on beam path",
            hit.doc_id
        );
    }

    // 4. Calling search_on_disk_filtered directly with FLS-denied SecurityContext fails closed.
    let (hits_denied, stats_denied) = block_on_sync(scoped.search_on_disk_filtered(
        "embedding",
        &ctx_fls_deny,
        &seg,
        &query,
        None,
        &FilteredDiskAnnParams::new(5),
    ))
    .expect("fls denied fails closed");
    assert!(hits_denied.is_empty());
    assert_eq!(stats_denied.path, OnDiskFilterPath::Empty);
    assert_eq!(stats_denied.graph_hop_iops, 0);
    assert_eq!(stats_denied.rescore_read_ops, 0);

    // 5. Disjoint query filter & DLS -> Empty path, 0 IOPS.
    let mut only_even = RoaringBitmap::new();
    for doc_id in (0..n as u32).step_by(2) {
        only_even.insert(doc_id);
    }
    let (hits_empty, stats_empty) = block_on_sync(scoped.search_on_disk_filtered(
        "embedding",
        &ctx_allow,
        &seg,
        &query,
        Some(&only_even),
        &FilteredDiskAnnParams::new(5),
    ))
    .expect("disjoint filter");
    assert!(hits_empty.is_empty());
    assert_eq!(stats_empty.path, OnDiskFilterPath::Empty);
    assert_eq!(stats_empty.graph_hop_iops, 0);
    assert_eq!(stats_empty.rescore_read_ops, 0);
}
