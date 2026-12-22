//! Adversarial 7-channel FGAC regression suite for `FgacPolicyGate` and scoped segment readers.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use quorix_common::{
    DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy, InternalSystemPrivilege,
    MaskingAlgorithm, Principal, SecurityContext, SegmentUlid, Tenant,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdRangeQuery, BkdSectionWriter, DEFAULT_STAR_TREE_NAME,
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, StarTreeBuilder, StarTreeConfig, StarTreeDimValueRef,
    StarTreeDimensionSpec, StarTreeMetricSpec, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_security::{FgacPolicyGate, IdfSecurityMode};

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

fn build_multitenant_segment() -> Arc<dyn SegmentReader> {
    let ulid = SegmentUlid::from_bytes([0x75; 16]);
    let mut qseg = QsegWriter::new(ulid, 2).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tenant".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 2,
                name: "secret".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 3,
                name: "amount".to_owned(),
                field_type: "long".to_owned(),
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 4,
                name: "category".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 5,
                name: "email".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 6,
                name: "embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 7,
                name: "secret_embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");
    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
        FieldBm25Stats {
            field_id: 2,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
    ]);

    // Postings + TermDict for tenant (1), secret (2), category (4).
    let mut pw = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut field_terms: BTreeMap<u32, BTreeMap<&str, Vec<PostingInput>>> = BTreeMap::new();
    field_terms.entry(1).or_default().insert(
        "public",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(1).or_default().insert(
        "top_secret",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "pub-ok",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "nuclear-launch-code-999",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "open",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "classified_only",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    // Shared term present in both docs to verify StrictDls live_doc_freq == 1 vs raw doc_freq == 2.
    field_terms.entry(4).or_default().insert(
        "shared_tag",
        vec![
            PostingInput {
                doc_id: 0,
                freq: 1,
                norm: 1,
            },
            PostingInput {
                doc_id: 1,
                freq: 1,
                norm: 1,
            },
        ],
    );

    for (fid, terms) in field_terms {
        let mut entries = Vec::new();
        for (term, list) in terms {
            let pmeta = pw.write_term(&list, true).expect("write_term");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        td.write_field(fid, 2, entries.iter().map(|(k, v)| (k.as_slice(), *v)))
            .expect("write_field");
    }
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("add postings");
    let (td_bytes, _) = td.finish().expect("term_dict");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add term_dict");

    // Norms
    let mut nw = NormsWriter::new(2).expect("NormsWriter::new");
    let norms = vec![int_to_byte4(1), int_to_byte4(1)];
    nw.add_field(FieldId::new(1), norms.clone())
        .expect("norms 1");
    nw.add_field(FieldId::new(2), norms).expect("norms 2");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    // DocValues
    let mut dv = DocValuesSectionWriter::new(2).expect("dv writer");
    dv.add_sorted_keyword_column(
        FieldId::new(1),
        &[Some(b"public".as_slice()), Some(b"top_secret".as_slice())],
    )
    .expect("dv tenant");
    dv.add_sorted_keyword_column(
        FieldId::new(2),
        &[
            Some(b"pub-ok".as_slice()),
            Some(b"nuclear-launch-code-999".as_slice()),
        ],
    )
    .expect("dv secret");
    dv.add_i64_column(FieldId::new(3), &[Some(10), Some(999_999)])
        .expect("dv amount");
    dv.add_sorted_keyword_column(
        FieldId::new(4),
        &[
            Some(b"open".as_slice()),
            Some(b"classified_only".as_slice()),
        ],
    )
    .expect("dv category");
    dv.add_sorted_keyword_column(
        FieldId::new(5),
        &[
            Some(b"pub@example.com".as_slice()),
            Some(b"sec@example.com".as_slice()),
        ],
    )
    .expect("dv email");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    // BKD 1D on amount (field_id = 3)
    let mut bkd_builder = BkdFieldBuilder::new(FieldId::new(3), BkdKeyKind::I64);
    bkd_builder.add_i64(0, 10).expect("bkd doc0");
    bkd_builder.add_i64(1, 999_999).expect("bkd doc1");
    let mut bkd_sec = BkdSectionWriter::new();
    bkd_sec.add_field_builder(bkd_builder).expect("bkd add");
    let bkd_bytes = bkd_sec.finish().expect("bkd finish");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("write bkd");

    // STAR_TREE on category -> sum/max(amount)
    let st_cfg = StarTreeConfig::new(
        vec![StarTreeDimensionSpec::keyword("category")],
        vec![StarTreeMetricSpec::all_for("amount")],
    );
    let mut st_builder = StarTreeBuilder::new(st_cfg).expect("StarTreeBuilder");
    st_builder
        .push_row_borrowed(&[StarTreeDimValueRef::Keyword("open")], &[Some(10.0)])
        .expect("st doc0");
    st_builder
        .push_row_borrowed(
            &[StarTreeDimValueRef::Keyword("classified_only")],
            &[Some(999_999.0)],
        )
        .expect("st doc1");
    let st_out = st_builder.finish().expect("st finish");
    qseg.add_section(SectionKind::StarTree, st_out.section_bytes)
        .expect("add star_tree");

    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));

    let mut dls_bits = FixedBitset::new_empty(2);
    dls_bits.set(0); // Only doc 0 ("public") is allowed.
    let seg =
        QsegSegmentReader::from_qseg(reader, None, Some(Arc::new(StaticDls(Arc::new(dls_bits)))))
            .expect("open segment reader");
    Arc::new(seg)
}

fn restricted_sec(strict_dls_idf: bool) -> SecurityContext {
    SecurityContext::new(Principal::new("public_reader"), Tenant::Global, 1)
        .with_dls(DlsFilter::Predicate {
            expr_hash: 0xC0DE,
            raw_query_json: r#"{"term":{"tenant":"public"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec![
            "secret".to_owned(),
            "secret_embedding".to_owned(),
        ]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
        .with_strict_dls_idf(strict_dls_idf)
}

#[test]
fn fgac_policy_gate_and_scoped_readers_close_all_seven_channels() {
    let seg = build_multitenant_segment();
    let sec_strict = restricted_sec(true);
    let gate = FgacPolicyGate::new(&sec_strict);

    // Verify all 7 channel flags in FgacChannelAudit.
    let audit = gate.audit_channels();
    assert!(audit.all_dls_channels_hardened());
    assert_eq!(gate.idf_mode(), IdfSecurityMode::StrictDls);
    assert!(!gate.can_use_dfs_query_then_fetch());
    assert!(!gate.can_use_datafusion_metadata_pushdown());
    assert!(!gate.can_use_completion_fst_shortcut());
    assert!(!gate.can_use_min_doc_count_zero());
    assert!(!gate.can_use_star_tree());
    assert!(gate.requires_knn_mandatory_live_filter());

    // Channel 1: scoped doc_count, BKD min/max & point_count shortcuts, StrictDls doc_freq.
    assert_eq!(gate.scoped_doc_count(seg.as_ref()), 1);
    let priv_tok = InternalSystemPrivilege::acquire_audited_internal("test_verify_raw_count");
    assert_eq!(seg.doc_count_internal(&priv_tok), 2);

    let bkd = seg
        .bkd_tree(FieldId::new(3), &sec_strict)
        .expect("bkd amount");
    assert_eq!(bkd.min_packed(), None);
    assert_eq!(bkd.max_packed(), None);
    assert_eq!(bkd.point_count_shortcut(), None);
    assert_eq!(bkd.doc_count_shortcut(), None);
    let hi_range = BkdRangeQuery::from_i64(Bound::Included(999_000), Bound::Unbounded);
    assert_eq!(bkd.count_range(&hi_range).expect("count_range"), 0);

    let cat_dict = seg
        .term_dict(FieldId::new(4), &sec_strict)
        .expect("term_dict category");
    assert!(!cat_dict.can_use_min_doc_count_zero());
    assert_eq!(cat_dict.stats(), None);
    assert_eq!(
        cat_dict
            .seek_exact(b"classified_only")
            .expect("seek classified_only"),
        None
    );
    let shared_meta = cat_dict
        .seek_exact(b"shared_tag")
        .expect("seek shared_tag")
        .expect("shared_tag visible in doc 0");
    assert_eq!(shared_meta.doc_freq, 2);
    assert_eq!(
        gate.scoped_term_doc_freq(&cat_dict, &shared_meta)
            .expect("strict doc_freq"),
        1
    );

    // Channel 2: STAR_TREE disabled under DLS.
    assert!(seg.star_tree_default(&sec_strict).is_none());
    assert!(seg.star_tree(DEFAULT_STAR_TREE_NAME, &sec_strict).is_none());

    // Channel 6: FLS-excluded vector field fails closed via SegmentReader + FgacPolicyGate.
    assert!(
        seg.vector_index(FieldId::new(7), &sec_strict).is_none(),
        "FLS-excluded vector field must return None"
    );
    assert!(!gate.can_access_vector_field("secret_embedding"));
    assert!(gate.can_access_vector_field("embedding"));

    // FLS-excluded field readers fail closed.
    assert!(seg.term_dict(FieldId::new(2), &sec_strict).is_none());
    assert!(seg.doc_values(FieldId::new(2), &sec_strict).is_none());
    assert!(seg.norms(FieldId::new(2), &sec_strict).is_none());
}
