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
