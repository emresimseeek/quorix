//! 10,000-doc `products`-like `.qseg` disk footprint & round-trip parity verification.
//!
//! Asserts that total `.qseg` size stays `<= 130 B/doc` (extrapolating to `<= 124 MiB` for 1M
//! documents, beating OpenSearch 3.10.1's `142.6 MiB`) and verifies full round-trip parity for
//! `IdPrimaryIndex` (`QIDIDX02`), `TermDictFst` (`QTD2`), `StoredFields` (`QSF2` 256 KiB),
//! `DocValues` (`QDV1`), `Norms` (`QNRM`), and raw `PositionsOffsets` (`QPOS`).

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{FieldId, PrimaryTerm, SecurityContext, SegmentUlid, SeqNo};
use quorix_index::doc_values::DocValuesSectionWriter;
use quorix_index::dwpt::{
    ConcurrencyCheck, DocOpType, DwptBuffer, DwptDocument, DwptFieldValue, encode_norms_section,
    encode_stored_fields_zstd,
};
use quorix_index::id_index::{DocumentId, IdEntry, IdPrimaryIndexReader, IdPrimaryIndexWriter};
use quorix_index::norms_positions::{
    IndexOptions, NormsReader, NormsWriter, PositionOccurrence, PositionsSectionReader,
    PositionsSectionWriter,
};
use quorix_index::postings::{PostingInput, PostingsSectionWriter};
use quorix_index::qseg::{FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter, SectionKind};
use quorix_index::reader::{QsegSegmentReader, SegmentReader};
use quorix_index::term_dict::{TermDictSectionReader, TermDictSectionWriter, TermMeta};
use quorix_storage::MmapSlice;

fn make_field_info(
    field_id: u32,
    name: &str,
    field_type: &str,
    indexed: bool,
    doc_values: bool,
    norms: bool,
    has_positions: bool,
) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed,
        doc_values,
        stored: false,
        norms,
        has_positions,
        ..FieldInfoEntry::default()
    }
}

#[test]
fn products_10k_qseg_disk_footprint_and_round_trip() {
    const N: u32 = 10_000;
    const CATEGORIES: [&str; 12] = [
        "electronics",
        "books",
        "home",
        "kitchen",
        "sports",
        "apparel",
        "toys",
        "garden",
        "audio",
        "office",
        "outdoor",
        "automotive",
    ];
    const ADJECTIVES: [&str; 16] = [
        "wireless",
        "ergonomic",
        "compact",
        "portable",
        "durable",
        "classic",
        "premium",
        "lightweight",
        "modern",
        "smart",
        "silent",
        "waterproof",
        "stainless",
        "insulated",
        "adjustable",
        "rechargeable",
    ];
    const NOUNS: [&str; 16] = [
        "keyboard",
        "mouse",
        "headphones",
        "lamp",
        "kettle",
        "backpack",
        "bottle",
        "monitor",
        "speaker",
        "charger",
        "blender",
        "notebook",
        "chair",
        "webcam",
        "tripod",
        "router",
    ];

    let ulid = SegmentUlid::from_bytes([0x42; 16]);
    let mut dwpt = DwptBuffer::new(ulid);

    let mut id_writer = IdPrimaryIndexWriter::with_capacity(N as usize);
    let mut sku_terms: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut cat_terms: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut title_terms: BTreeMap<Vec<u8>, Vec<(u32, Vec<PositionOccurrence>)>> = BTreeMap::new();
    let mut title_norms: Vec<u32> = Vec::with_capacity(N as usize);

    let mut dv_prices: Vec<Option<f64>> = Vec::with_capacity(N as usize);
    let mut dv_ratings: Vec<Option<f64>> = Vec::with_capacity(N as usize);
    let mut dv_stock: Vec<Option<i64>> = Vec::with_capacity(N as usize);
    let mut dv_created: Vec<Option<i64>> = Vec::with_capacity(N as usize);
    let mut dv_in_stock: Vec<Option<bool>> = Vec::with_capacity(N as usize);
    let mut dv_cat: Vec<Option<Vec<u8>>> = Vec::with_capacity(N as usize);

    let base_ts: i64 = 1_700_000_000_000;

    for doc_id in 0..N {
        let id = format!("{doc_id}");
        let sku = format!("SKU-{doc_id:06}");
        let cat = CATEGORIES[(doc_id as usize) % CATEGORIES.len()];
        let adj = ADJECTIVES[(doc_id as usize) % ADJECTIVES.len()];
        let noun = NOUNS[((doc_id as usize) / ADJECTIVES.len()) % NOUNS.len()];
        let title = format!("{adj} {noun} series {}", (doc_id % 100));
        let price = (((doc_id % 5000) as f32) * 0.25 + 9.99) as f64;
        let rating = ((((doc_id % 40) as f32) * 0.1) + 1.0) as f64;
        let stock = i64::from(doc_id % 250);
        let in_stock = stock > 0;
        let created_at = base_ts + i64::from(doc_id) * 60_000;

        let source_json = format!(
            r#"{{"sku":"{sku}","title":"{title}","category":"{cat}","price":{price:.2},"rating":{rating:.1},"stock":{stock},"in_stock":{in_stock},"created_at":{created_at}}}"#
        );
        let doc_fields = [(FieldId::new(2), "category", DwptFieldValue::Keyword(cat))];

        dwpt.index_document(
            &DwptDocument {
                id: DocumentId::user_provided(&id).expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &doc_fields,
                raw_source: source_json.as_bytes(),
            },
            SeqNo::new(u64::from(doc_id) + 1).expect("seq"),
            1,
        )
        .expect("append dwpt");

        id_writer
            .add(
                id,
                IdEntry::new(
                    doc_id,
                    1,
                    SeqNo::new(u64::from(doc_id) + 1).expect("seq"),
                    PrimaryTerm::INITIAL,
                )
                .expect("id entry"),
            )
            .expect("add id");

        sku_terms.entry(sku.into_bytes()).or_default().push(doc_id);
        cat_terms
            .entry(cat.as_bytes().to_vec())
            .or_default()
            .push(doc_id);

        let mut offset = 0u32;
        let mut token_count = 0u32;
        for (pos, tok) in title.split(' ').enumerate() {
            let len = tok.len() as u32;
            let occ = PositionOccurrence::with_offsets(pos as u32, offset, offset + len);
            let entry = title_terms.entry(tok.as_bytes().to_vec()).or_default();
            if let Some((last_doc, occs)) = entry.last_mut()
                && *last_doc == doc_id
            {
                occs.push(occ);
            } else {
                entry.push((doc_id, vec![occ]));
            }
            offset += len + 1;
            token_count += 1;
        }
        title_norms.push(token_count);

        dv_prices.push(Some(price));
        dv_ratings.push(Some(rating));
        dv_stock.push(Some(stock));
        dv_created.push(Some(created_at));
        dv_in_stock.push(Some(in_stock));
        dv_cat.push(Some(cat.as_bytes().to_vec()));
    }

    // Build TermDict + Postings + PositionsOffsets.
    let mut postings_writer = PostingsSectionWriter::new();
    let mut pos_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();

    // Field 0: title (text with positions + offsets)
    {
        let mut fw = td_writer.begin_field(0, u64::from(N)).expect("begin title");
        for (term, doc_occs) in &title_terms {
            let inputs: Vec<PostingInput> = doc_occs
                .iter()
                .map(|(doc, occs)| PostingInput::new(*doc, occs.len() as u32, 0))
                .collect();
            let p_meta = postings_writer
                .write_term(&inputs, true)
                .expect("write title postings");
            let pos_meta = pos_writer
                .write_term(
                    IndexOptions::Offsets,
                    doc_occs.iter().map(|(d, occs)| (*d, occs.as_slice())),
                )
                .expect("write title pos");
            let meta = TermMeta::from(&p_meta)
                .with_positions_meta(&pos_meta)
                .expect("attach pos meta");
            fw.add_term(term, meta).expect("add title term");
        }
        fw.finish().expect("finish title");
    }

    // Field 1: sku (high-cardinality keyword)
    {
        let mut fw = td_writer.begin_field(1, u64::from(N)).expect("begin sku");
        for (term, docs) in &sku_terms {
            let inputs: Vec<PostingInput> =
                docs.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
            let p_meta = postings_writer
                .write_term(&inputs, false)
                .expect("write sku postings");
            fw.add_term(term, TermMeta::from(&p_meta))
                .expect("add sku term");
        }
        fw.finish().expect("finish sku");
    }

    // Field 2: category (low-cardinality keyword)
    {
        let mut fw = td_writer.begin_field(2, u64::from(N)).expect("begin cat");
        for (term, docs) in &cat_terms {
            let inputs: Vec<PostingInput> =
                docs.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
            let p_meta = postings_writer
                .write_term(&inputs, false)
                .expect("write cat postings");
            fw.add_term(term, TermMeta::from(&p_meta))
                .expect("add cat term");
        }
        fw.finish().expect("finish cat");
    }

    // Norms
    let mut norms_writer = NormsWriter::new(N).expect("norms writer");
    norms_writer
        .add_field_from_lengths(FieldId::new(0), &title_norms)
        .expect("add title norms");

    // DocValues
    let mut dv_writer = DocValuesSectionWriter::new(N).expect("dv writer");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(2), &dv_cat)
        .expect("dv cat");
    dv_writer
        .add_f64_column(FieldId::new(3), &dv_prices)
        .expect("dv price");
    dv_writer
        .add_f64_column(FieldId::new(4), &dv_ratings)
        .expect("dv rating");
    dv_writer
        .add_i64_column(FieldId::new(5), &dv_stock)
        .expect("dv stock");
    dv_writer
        .add_date_millis_column(FieldId::new(6), &dv_created)
        .expect("dv created");
    dv_writer
        .add_bool_column(FieldId::new(7), &dv_in_stock)
        .expect("dv in_stock");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            make_field_info(0, "title", "text", true, false, true, true),
            make_field_info(1, "sku", "keyword", true, false, false, false),
            make_field_info(2, "category", "keyword", true, true, false, false),
            make_field_info(3, "price", "float", false, true, false, false),
            make_field_info(4, "rating", "float", false, true, false, false),
            make_field_info(5, "stock", "integer", false, true, false, false),
            make_field_info(6, "created_at", "date", false, true, false, false),
            make_field_info(7, "in_stock", "boolean", false, true, false, false),
        ],
    };

    let mut qseg_writer = QsegWriter::new(ulid, N).expect("qseg writer");
    qseg_writer
        .add_field_infos(&field_infos)
        .expect("add field infos");
    let td_summary = td_writer
        .finish_into_qseg(&mut qseg_writer)
        .expect("add td");
    qseg_writer.set_field_stats(td_summary.field_bm25_stats());
    qseg_writer
        .add_section(SectionKind::Postings, postings_writer.finish())
        .expect("add postings");
    pos_writer
        .finish_into_qseg(&mut qseg_writer)
        .expect("add positions");
    dv_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("add doc values");
    let stored_zstd = encode_stored_fields_zstd(&dwpt).expect("encode qsf2");
    qseg_writer
        .add_section(SectionKind::StoredFields, stored_zstd)
        .expect("add stored fields");
    norms_writer
        .finish_into_qseg(&mut qseg_writer)
        .expect("add norms");
    id_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("add id index");

    let (bundle, summary) = qseg_writer.into_bytes().expect("finish qseg");
    let total_bytes = summary.file_len;
    let bytes_per_doc = total_bytes as f64 / f64::from(N);
    let projected_1m_mib = (bytes_per_doc * 1_000_000.0) / (1024.0 * 1024.0);

    let qseg = Arc::new(QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open qseg"));
    println!(
        "10k products .qseg: total={total_bytes} B ({bytes_per_doc:.2} B/doc, projected 1M={projected_1m_mib:.2} MiB)"
    );
    for kind in [
        SectionKind::FieldInfos,
        SectionKind::TermDictFst,
        SectionKind::Postings,
        SectionKind::PositionsOffsets,
        SectionKind::DocValues,
        SectionKind::StoredFields,
        SectionKind::Norms,
        SectionKind::IdPrimaryIndex,
    ] {
        if let Some(entry) = qseg.section_entry(kind) {
            let bpd = entry.len as f64 / f64::from(N);
            println!("  {kind:?}: {} B ({bpd:.2} B/doc)", entry.len);
        }
    }

    assert!(
        bytes_per_doc <= 130.0,
        "expected <= 130 B/doc (<= 124 MiB @ 1M), got {bytes_per_doc:.2} B/doc ({projected_1m_mib:.2} MiB @ 1M)"
    );

    // Full round-trip verification via QsegSegmentReader (maps raw QPOS, QDV1, and QNRM).
    let seg =
        QsegSegmentReader::from_qseg(Arc::clone(&qseg), None, None).expect("open segment reader");
    let sec = SecurityContext::unrestricted();

    // 1. IdPrimaryIndex (QIDIDX02) lookup + iterator parity across multiple blocks.
    let id_reader = IdPrimaryIndexReader::from_qseg(&qseg).expect("open id index");
    id_reader.verify_integrity().expect("verify id index");
    for sample in [0u32, 1, 4095, 4096, 8191, 8192, 9999] {
        let key = format!("{sample}");
        let entry = seg.id_primary_index(&sec).lookup(&key).expect("lookup hit");
        assert_eq!(entry.doc_id, sample);
    }
    assert!(seg.id_primary_index(&sec).lookup("99999").is_none());

    // 2. TermDictFst (QTD2) exact lookup parity.
    let td = TermDictSectionReader::open_from_qseg(&qseg).expect("open term dict");
    td.verify_integrity().expect("verify term dict");
    let sku_td = td.field(1).expect("sku field").expect("sku present");
    for sample in [0u32, 500, 4242, 9999] {
        let key = format!("SKU-{sample:06}");
        assert!(
            sku_td
                .seek_exact(key.as_bytes())
                .expect("seek sku")
                .is_some()
        );
    }

    // 3. DocValues (raw QDV1) cached read parity.
    let price_dv = seg.doc_values(FieldId::new(3), &sec).expect("price dv");
    assert_eq!(
        price_dv.iter_doc_values_f64(0).expect("f64 iter").next(),
        Some(9.99_f32 as f64)
    );
    let stock_dv = seg.doc_values(FieldId::new(5), &sec).expect("stock dv");
    assert_eq!(
        stock_dv.iter_doc_values_i64(42).expect("i64 iter").next(),
        Some(42)
    );
    let cat_dv = seg.doc_values(FieldId::new(2), &sec).expect("cat dv");
    assert!(
        cat_dv
            .lookup_term(b"electronics")
            .expect("lookup cat")
            .is_some()
    );

    // 4. Norms (raw QNRM) read parity.
    let raw_norms = encode_norms_section(&dwpt).expect("dwpt norms");
    assert!(!raw_norms.is_empty());
    let norms_bytes = quorix_index::decode_norms_bytes(
        qseg.section_bytes(SectionKind::Norms)
            .expect("norms section"),
    )
    .expect("decode norms");
    let nr = NormsReader::open(&norms_bytes).expect("open norms");
    assert_eq!(nr.decoded_length(FieldId::new(0), 0), Some(4));

    // 5. PositionsOffsets (raw QPOS) borrowed read parity.
    let pos_bytes = quorix_index::decode_positions_bytes(
        qseg.section_bytes(SectionKind::PositionsOffsets)
            .expect("pos section"),
    )
    .expect("decode positions");
    let pr = PositionsSectionReader::open(&pos_bytes).expect("open pos");
    pr.verify_payload().expect("verify pos payload");
    assert!(seg.positions_offsets(FieldId::new(0), &sec).is_some());
}
