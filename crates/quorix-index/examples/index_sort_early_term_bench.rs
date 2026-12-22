//! Release benchmark verifying `>= 5x` latency reduction from prefix-compatible index-sort
//! early termination (`scan_sorted_top_k`) versus a full segment scan.
//!
//! Run with:
//! `cargo run --release -p quorix-index --example index_sort_early_term_bench`

use std::collections::BinaryHeap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::index_sort::IndexSortField;
use quorix_index::{
    CODEC_FLAG_SORTED, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, IndexSortSpec,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};

const DOC_COUNT: u32 = 200_000;
const FROM: usize = 0;
const SIZE: usize = 10;
const ITERS: usize = 200;

fn main() {
    let spec = IndexSortSpec::new(vec![IndexSortField::desc("@timestamp")]).expect("spec");
    let timestamps: Vec<Option<i64>> = (0..DOC_COUNT).rev().map(|i| Some(i64::from(i))).collect();

    let mut dv_writer = DocValuesSectionWriter::new(DOC_COUNT).expect("dv writer");
    dv_writer
        .add_i64_column(FieldId::new(1), &timestamps)
        .expect("add @timestamp dv");
    let (dv_bytes, _) = dv_writer.finish().expect("encode dv");

    let mut writer = QsegWriter::new(SegmentUlid::from_bytes([0xAB; 16]), DOC_COUNT).expect("qseg");
    writer.set_codec_flags(CODEC_FLAG_SORTED);
    writer.set_index_sort_spec(spec.to_proto());
    writer
        .add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "@timestamp".to_owned(),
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
        })
        .expect("field infos");
    writer
        .add_section(SectionKind::DocValues, dv_bytes)
        .expect("dv section");

    let (raw, _) = writer.to_bytes().expect("encode qseg");
    let qseg = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    let reader = QsegSegmentReader::from_qseg(qseg, None, None).expect("segment reader");
    let sec = SecurityContext::unrestricted();
    let query_sort = [IndexSortField::desc("@timestamp")];

    // Baseline: full scan of all DOC_COUNT documents maintaining a top-k heap.
    let dv_scoped = reader.doc_values(FieldId::new(1), &sec).expect("dv scoped");
    let full_start = Instant::now();
    let mut full_top = Vec::new();
    for _ in 0..ITERS {
        let mut heap: BinaryHeap<(std::cmp::Reverse<i64>, u32)> =
            BinaryHeap::with_capacity(FROM + SIZE + 1);
        for doc_id in 0..DOC_COUNT {
            if let Some(val) = dv_scoped
                .iter_doc_values_i64(doc_id)
                .expect("iter_doc_values_i64")
                .next()
            {
                heap.push((std::cmp::Reverse(val), doc_id));
                if heap.len() > FROM + SIZE {
                    heap.pop();
                }
            }
        }
        full_top = heap
            .into_sorted_vec()
            .into_iter()
            .skip(FROM)
            .take(SIZE)
            .map(|(_, d)| d)
            .collect();
        black_box(&full_top);
    }
    let full_elapsed = full_start.elapsed();

    // Early termination: stops immediately after FROM + SIZE live docs.
    let early_start = Instant::now();
    let mut early_top = Vec::new();
    let mut docs_scanned = 0u32;
    for _ in 0..ITERS {
        let res = reader
            .scan_sorted_top_k(&query_sort, FROM, SIZE, &sec)
            .expect("prefix compatible early term");
        assert!(res.terminated_early);
        docs_scanned = res.docs_scanned;
        early_top = res.doc_ids;
        black_box(&early_top);
    }
    let early_elapsed = early_start.elapsed();

    assert_eq!(early_top, full_top, "early-term top-k must match full scan");

    let full_us = full_elapsed.as_secs_f64() * 1_000_000.0 / ITERS as f64;
    let early_us = early_elapsed.as_secs_f64() * 1_000_000.0 / ITERS as f64;
    let speedup = full_elapsed.as_secs_f64() / early_elapsed.as_secs_f64().max(1e-12);

    println!(
        "index_sort_early_term_bench (docs={DOC_COUNT}, from={FROM}, size={SIZE}, iters={ITERS}):"
    );
    println!("  full_scan_avg:   {full_us:.2} us ({DOC_COUNT} docs scanned)");
    println!("  early_term_avg:  {early_us:.2} us ({docs_scanned} docs scanned)");
    println!("  speedup:         {speedup:.1}x");

    assert!(
        speedup >= 5.0,
        "expected >= 5.0x speedup from index-sort early termination, got {speedup:.2}x"
    );
}
