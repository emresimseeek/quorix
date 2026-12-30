//! A masked field shows its masked value in doc values, as it does in `_source`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_agg::{AggResult, execute_aggs, parse_aggs};
use quorix_common::{
    FieldId, FieldMaskingRule, MaskingAlgorithm, Principal, SecurityContext, SegmentUlid, Tenant,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SegmentReader, StoredFieldsWriter,
};
use quorix_search::RestrictedSegment;

const EMAIL: FieldId = FieldId::new(1);
const AMOUNT: FieldId = FieldId::new(2);
const CITY: FieldId = FieldId::new(3);

fn segment() -> QsegSegmentReader {
    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([0x5A; 16]), 2).expect("writer");
    let field = |id: u32, name: &str, kind: &str| FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: kind.to_owned(),
        doc_values: true,
        ..Default::default()
    };
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field(1, "email", "keyword"),
            field(2, "amount", "long"),
            field(3, "city", "keyword"),
        ],
    })
    .expect("field infos");
    let mut stored = StoredFieldsWriter::with_defaults();
    stored
        .append_raw_utf8(br#"{"email":"pub@example.com","amount":10,"city":"Paris"}"#)
        .expect("doc 0");
    stored
        .append_raw_utf8(br#"{"email":"sec@example.com","amount":20,"city":"Berlin"}"#)
        .expect("doc 1");
    stored.finish_into_qseg(&mut qseg).expect("stored fields");
    let mut dv = DocValuesSectionWriter::new(2).expect("doc values");
    dv.add_sorted_keyword_column(
        EMAIL,
        &[
            Some(b"pub@example.com".as_slice()),
            Some(b"sec@example.com".as_slice()),
        ],
    )
    .expect("email");
    dv.add_i64_column(AMOUNT, &[Some(10), Some(20)])
        .expect("amount");
    dv.add_sorted_keyword_column(
        CITY,
        &[Some(b"Paris".as_slice()), Some(b"Berlin".as_slice())],
    )
    .expect("city");
    dv.write_to_qseg(&mut qseg).expect("write doc values");
    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("segment")
}

fn rules() -> Arc<SecurityContext> {
    Arc::new(
        SecurityContext::new(Principal::new("masked_user"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Sha256Hash))
            .with_masking_rule(FieldMaskingRule::new(
                "amount",
                MaskingAlgorithm::Sha256Hash,
            ))
            .with_masking_rule(FieldMaskingRule::new(
                "city",
                MaskingAlgorithm::RegexReplace {
                    pattern: "[aeiou]".to_owned(),
                    replacement: "*".to_owned(),
                },
            )),
    )
}

#[test]
fn keyword_doc_values_show_the_masked_value() {
    let raw = segment();
    let restricted = RestrictedSegment::new(&raw, rules(), None);
    let sec = SecurityContext::unrestricted();

    for values in [
        restricted.doc_values(EMAIL, &sec).expect("masked column"),
        restricted
            .agg_doc_values(EMAIL, &sec)
            .expect("masked column"),
    ] {
        assert_eq!(
            values.doc_terms(0).unwrap(),
            vec![b"086aa1221b6b845b2fadf2857af98471e6840c1ea50a83d4a0ec27fe7ffa0096".to_vec()]
        );
        let mut decoded = Vec::new();
        let mut ords = Vec::new();
        values.doc_ordinals(1, &mut ords).unwrap();
        assert!(values.decode_ord_into(ords[0], &mut decoded).unwrap());
        assert!(
            !decoded.starts_with(b"sec@"),
            "stored text must not leave the column"
        );
        assert_ne!(
            values.get_term_owned(ords[0]).unwrap().unwrap(),
            b"sec@example.com"
        );
        // The stored text cannot be used to find a document.
        assert_eq!(values.lookup_term(b"pub@example.com").unwrap(), None);
    }

    let city = restricted.doc_values(CITY, &sec).expect("masked column");
    assert_eq!(city.doc_terms(0).unwrap(), vec![b"P*r*s".to_vec()]);
}

#[test]
fn masked_numbers_stay_hidden_and_other_fields_unchanged() {
    let raw = segment();
    let sec = SecurityContext::unrestricted();
    assert!(
        RestrictedSegment::new(&raw, rules(), None)
            .doc_values(AMOUNT, &sec)
            .is_none()
    );

    let only_email = Arc::new(
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact)),
    );
    let restricted = RestrictedSegment::new(&raw, only_email, None);
    let city = restricted.doc_values(CITY, &sec).expect("plain column");
    assert_eq!(city.doc_terms(1).unwrap(), vec![b"Berlin".to_vec()]);
    assert!(restricted.doc_values(AMOUNT, &sec).is_some());
    let email = restricted.doc_values(EMAIL, &sec).expect("masked column");
    assert_eq!(email.doc_terms(0).unwrap(), vec![b"[REDACTED]".to_vec()]);
}

#[test]
fn masked_keyword_columns_have_no_dense_dictionary() {
    let raw = segment();
    let only_email = Arc::new(
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact)),
    );
    let restricted = RestrictedSegment::new(&raw, only_email, None);
    let sec = SecurityContext::unrestricted();
    assert_eq!(
        restricted
            .doc_values(EMAIL, &sec)
            .unwrap()
            .term_count()
            .unwrap(),
        None
    );
    assert!(
        restricted
            .doc_values(CITY, &sec)
            .unwrap()
            .term_count()
            .unwrap()
            .is_some()
    );
}

#[test]
fn terms_buckets_of_a_masked_field_merge_equal_masked_values() {
    let raw = segment();
    let only_email = Arc::new(
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact)),
    );
    let segments: Vec<Arc<dyn SegmentReader>> =
        vec![Arc::new(RestrictedSegment::new(&raw, only_email, None))];
    let tree = parse_aggs(r#"{"by_email": {"terms": {"field": "email"}}}"#).expect("parse");
    let sec = SecurityContext::unrestricted();
    let results = execute_aggs(&tree, &segments, &sec, None).expect("terms");
    let Some(AggResult::Terms(terms)) = results.get("by_email") else {
        panic!("terms result expected");
    };
    assert_eq!(terms.buckets.len(), 1, "one bucket per masked value");
    assert_eq!(terms.buckets[0].doc_count, 2);
    assert_eq!(
        terms.buckets[0].key.as_filter_string().as_ref(),
        "[REDACTED]"
    );
}

#[test]
fn multi_valued_masked_keyword_orders_and_deduplicates_in_scoped_doc_values() {
    let cards = FieldId::new(4);
    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([0x5B; 16]), 2).expect("writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 4,
            name: "cards".to_owned(),
            field_type: "keyword".to_owned(),
            doc_values: true,
            ..Default::default()
        }],
    })
    .expect("field infos");
    let mut dv = DocValuesSectionWriter::new(2).expect("doc values");
    let doc0 = [b"4111-2222".as_slice(), b"5555-6666".as_slice()];
    let doc1 = [b"9999-0000".as_slice()];
    dv.add_sorted_keyword_multi_column(cards, &[doc0.as_slice(), doc1.as_slice()])
        .expect("cards");
    dv.write_to_qseg(&mut qseg).expect("write dv");
    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let raw =
        QsegSegmentReader::from_qseg(Arc::new(QsegReader::open_bytes(bytes).unwrap()), None, None)
            .expect("segment");
    let sec = SecurityContext::unrestricted();

    // SHA-256 flips lexical order: sha256("5555-6666") < sha256("4111-2222").
    let sha_rules = Arc::new(
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("cards", MaskingAlgorithm::Sha256Hash)),
    );
    let sha_seg = RestrictedSegment::new(&raw, sha_rules, None);
    let sha_dv = sha_seg.doc_values(cards, &sec).expect("sha dv");
    let terms = sha_dv.doc_terms(0).expect("doc_terms");
    assert_eq!(terms.len(), 2);
    assert!(terms[0] < terms[1], "masked terms must be sorted ascending");
    assert!(
        terms[0].starts_with(b"0c22"),
        "expected sha256(5555-6666) first, got {:?}",
        String::from_utf8_lossy(&terms[0])
    );
    let mut ords = Vec::new();
    sha_dv.doc_ordinals(0, &mut ords).expect("doc_ordinals");
    assert_eq!(ords.len(), 2);
    assert!(ords[0] < ords[1]);
    let mut decoded = Vec::new();
    assert!(
        sha_dv
            .decode_ord_into(ords[0], &mut decoded)
            .expect("decode")
    );
    assert_eq!(decoded, terms[0]);
    assert!(
        sha_dv
            .decode_dict_ord_into(ords[0], &mut decoded)
            .expect("decode_dict")
    );
    assert_eq!(decoded, terms[0]);
    let mut visited = Vec::new();
    let mask = [u64::MAX; 16];
    sha_dv
        .for_each_batch_1024_ordinals(0, &mask, |d, o| visited.push((d, o)))
        .expect("batch");
    let d0: Vec<u32> = visited
        .iter()
        .filter(|(d, _)| *d == 0)
        .map(|(_, o)| *o)
        .collect();
    assert_eq!(d0, ords);

    // Redact collapses distinct raw values into a single masked ordinal and value.
    let redact_rules = Arc::new(
        SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_masking_rule(FieldMaskingRule::new("cards", MaskingAlgorithm::Redact)),
    );
    let red_seg = RestrictedSegment::new(&raw, redact_rules, None);
    let red_dv = red_seg.doc_values(cards, &sec).expect("redact dv");
    assert_eq!(red_dv.doc_terms(0).unwrap(), vec![b"[REDACTED]".to_vec()]);
    red_dv.doc_ordinals(0, &mut ords).unwrap();
    assert_eq!(ords.len(), 1, "duplicate masked ordinals must deduplicate");
    visited.clear();
    red_dv
        .for_each_batch_1024_ordinals(0, &mask, |d, o| visited.push((d, o)))
        .unwrap();
    assert_eq!(visited.len(), 2, "one entry per live doc");
    assert_eq!(visited[0].1, visited[1].1);
    assert_eq!(red_dv.term_count().unwrap(), None);
    assert_eq!(red_dv.lookup_term(b"4111-2222").unwrap(), None);
}

#[test]
fn fetch_inner_hits_projects_source_for_script_fields() {
    use quorix_common::FlsPolicy;
    use quorix_query::{AnalyzerRegistry, Query, ScriptSpec};
    use quorix_search::{FieldValue, SearchRequest, SortCandidate, fetch_inner_hits};
    use std::collections::BTreeMap;

    let raw = segment();
    let segments: Vec<Arc<dyn SegmentReader>> = vec![Arc::new(raw)];
    let sec = SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
        .with_fls(FlsPolicy::Exclude(vec!["email".to_owned()]))
        .with_masking_rule(FieldMaskingRule::new("city", MaskingAlgorithm::Redact));
    let mut script_fields = BTreeMap::new();
    script_fields.insert(
        "city_seen".to_owned(),
        ScriptSpec {
            lang: "painless".to_owned(),
            source: "params._source.city".to_owned(),
            params: BTreeMap::new(),
        },
    );
    script_fields.insert(
        "has_email".to_owned(),
        ScriptSpec {
            lang: "painless".to_owned(),
            source: "params._source.containsKey('email')".to_owned(),
            params: BTreeMap::new(),
        },
    );
    let mut request = SearchRequest::new(
        "idx",
        Query::MatchAll(quorix_query::MatchAllQuery { boost: 1.0 }),
    );
    request.script_fields = script_fields;
    let winners = vec![SortCandidate {
        segment_index: 0,
        doc_id: 0,
        score: 1.0,
        sort_keys: Vec::new(),
        rescore_trace: None,
    }];
    let hits = fetch_inner_hits(
        &segments,
        &request,
        winners,
        None,
        None,
        &AnalyzerRegistry::with_builtins(),
        &sec,
    )
    .expect("fetch_inner_hits");
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].fields.get("city_seen"),
        Some(&vec![FieldValue::Keyword("[REDACTED]".to_owned())])
    );
    assert_eq!(
        hits[0].fields.get("has_email"),
        Some(&vec![FieldValue::Bool(false)])
    );
}
