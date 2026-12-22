//! Integration tests for script fields and sort in `quorix-search`:
//! `script_fields` evaluation on winning top-K hits and `_script` sort (`number` & `string`,
//! `asc` & `desc`).

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{CancellationToken, FieldId, SecurityContext, SegmentUlid, ThreadPoolRegistry};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::{AnalyzerRegistry, Query, ScriptParam, ScriptSpec};
use quorix_search::{
    FieldValue, LocalSearchCoordinator, ScriptSortSpec, ScriptSortType, SearchRequest, SortField,
    SortOrder, SortSpec, SortValue,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn build_segment(rows: &[(f64, &str)]) -> Arc<dyn SegmentReader> {
    let doc_count = rows.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(203_900), doc_count).expect("QsegWriter::new");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "price".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "label".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field_infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let prices: Vec<Option<f64>> = rows.iter().map(|(p, _)| Some(*p)).collect();
    dv.add_f64_column(FieldId::new(1), &prices).expect("prices");

    let labels: Vec<Option<&[u8]>> = rows.iter().map(|(_, l)| Some(l.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(2), &labels)
        .expect("labels");

    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

#[test]
fn script_fields_emitted_on_top_k_hits() {
    let seg = build_segment(&[(10.0, "alpha"), (25.0, "beta")]);
    let analyzers = AnalyzerRegistry::with_builtins();
    let mut req = SearchRequest::new("products", Query::match_all());
    req.script_fields.insert(
        "discounted".to_owned(),
        ScriptSpec::painless("doc['price'].value * params.factor")
            .with_param("factor", ScriptParam::Float(0.8)),
    );

    let coord = LocalSearchCoordinator::new(Arc::new(
        ThreadPoolRegistry::with_default_for_cores(2).expect("pools"),
    ));
    let resp = coord
        .search(
            &[seg],
            &req,
            &analyzers,
            &SecurityContext::unrestricted(),
            CancellationToken::new(),
        )
        .expect("search");

    assert_eq!(resp.hits.len(), 2);
    assert_eq!(
        resp.hits[0].fields.get("discounted"),
        Some(&vec![FieldValue::F64(8.0)])
    );
    assert_eq!(
        resp.hits[1].fields.get("discounted"),
        Some(&vec![FieldValue::F64(20.0)])
    );
}

#[test]
fn script_sort_numeric_and_string_asc_desc() {
    let seg = build_segment(&[(30.0, "charlie"), (10.0, "alpha"), (20.0, "beta")]);
    let analyzers = AnalyzerRegistry::with_builtins();

    let coord = LocalSearchCoordinator::new(Arc::new(
        ThreadPoolRegistry::with_default_for_cores(2).expect("pools"),
    ));

    // Numeric descending
    let mut req = SearchRequest::new("products", Query::match_all());
    req.sort = vec![
        SortSpec::new(SortField::Script(ScriptSortSpec::new(
            ScriptSpec::painless("doc['price'].value * 2.0"),
            ScriptSortType::Number,
        )))
        .with_order(SortOrder::Desc),
    ];
    let resp = coord
        .search(
            &[Arc::clone(&seg)],
            &req,
            &analyzers,
            &SecurityContext::unrestricted(),
            CancellationToken::new(),
        )
        .expect("num desc");
    let nums: Vec<SortValue> = resp.hits.iter().map(|h| h.sort[0].clone()).collect();
    assert_eq!(
        nums,
        vec![
            SortValue::F64(60.0),
            SortValue::F64(40.0),
            SortValue::F64(20.0)
        ]
    );

    // String ascending
    let mut sreq = SearchRequest::new("products", Query::match_all());
    sreq.sort = vec![
        SortSpec::new(SortField::Script(ScriptSortSpec::new(
            ScriptSpec::painless("doc['label'].value"),
            ScriptSortType::String,
        )))
        .with_order(SortOrder::Asc),
    ];
    let sresp = coord
        .search(
            &[seg],
            &sreq,
            &analyzers,
            &SecurityContext::unrestricted(),
            CancellationToken::new(),
        )
        .expect("str asc");
    let strs: Vec<SortValue> = sresp.hits.iter().map(|h| h.sort[0].clone()).collect();
    assert_eq!(
        strs,
        vec![
            SortValue::Keyword("alpha".to_owned()),
            SortValue::Keyword("beta".to_owned()),
            SortValue::Keyword("charlie".to_owned()),
        ]
    );
}
