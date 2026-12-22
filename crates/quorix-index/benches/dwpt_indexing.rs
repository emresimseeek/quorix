//! Baseline Criterion benchmark for lock-free DWPT multi-field document ingestion and tokenization.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_common::{FieldId, PrimaryTerm, SegmentUlid, SeqNo};
use quorix_index::dwpt::{ConcurrencyCheck, DocOpType, DwptBuffer, DwptDocument, DwptFieldValue};
use quorix_index::id_index::DocumentId;

fn bench_dwpt_indexing(c: &mut Criterion) {
    const DOCS_PER_ITER: u64 = 64;

    let raw_source = br#"{"title":"Quorix high performance Rust search engine","body":"Vectorized execution with Lucene 10 BM25 parity and SIMD-BP128 postings compression across immutable segments.","category":"search","latency_ms":12,"score":98.5,"active":true,"ts":1766100000000}"#;
    let fields = [
        (
            FieldId::new(1),
            "title",
            DwptFieldValue::Text("Quorix high performance Rust search engine"),
        ),
        (
            FieldId::new(2),
            "body",
            DwptFieldValue::Text(
                "Vectorized execution with Lucene 10 BM25 parity and SIMD-BP128 postings compression across immutable segments.",
            ),
        ),
        (
            FieldId::new(3),
            "category",
            DwptFieldValue::Keyword("search"),
        ),
        (FieldId::new(4), "latency_ms", DwptFieldValue::Long(12)),
        (FieldId::new(5), "score", DwptFieldValue::Double(98.5)),
        (FieldId::new(6), "active", DwptFieldValue::Boolean(true)),
        (
            FieldId::new(7),
            "ts",
            DwptFieldValue::DateEpochMillis(1_766_100_000_000),
        ),
    ];

    let doc_ids: Vec<DocumentId> = (0..DOCS_PER_ITER)
        .map(|i| DocumentId::user_provided(format!("doc-{i:04}")).expect("valid doc id"))
        .collect();
    let term = PrimaryTerm::new(1);

    let mut group = c.benchmark_group("dwpt_indexing");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(30);

    group.bench_function("ingest_64_multifield_docs", |b| {
        b.iter(|| {
            let mut buffer = DwptBuffer::new(SegmentUlid::from_bytes([1u8; 16]));
            let mut last_doc = 0u32;
            for (i, id) in doc_ids.iter().enumerate() {
                let doc = DwptDocument {
                    id: id.clone(),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: term,
                    fields: &fields,
                    raw_source,
                };
                let seq = SeqNo::new(i as u64).expect("valid seq");
                last_doc = buffer
                    .index_document(black_box(&doc), seq, 1)
                    .expect("index document");
            }
            black_box((last_doc, buffer.estimated_bytes()))
        });
    });

    group.finish();
}

criterion_group!(benches, bench_dwpt_indexing);
criterion_main!(benches);
