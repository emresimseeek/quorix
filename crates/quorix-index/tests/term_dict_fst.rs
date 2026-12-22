//! Integration tests for `.qseg` Section 1 (`TERM_DICT_FST`) prefix FST and 64B-aligned
//! BlockTree suffix blocks.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::path::PathBuf;
use std::task::{Context, Poll, Waker};

use quorix_common::SegmentUlid;
use quorix_index::{
    CONTAINER_MODE_DENSE_BITSET, CONTAINER_MODE_POSTINGS, FieldBm25Stats, IndexOptions,
    NO_MORE_DOCS, PositionOccurrence, PositionsSectionReader, PositionsSectionWriter, PostingInput,
    PostingsSectionReader, PostingsSectionWriter, QsegReader, QsegWriter, SectionKind,
    TERM_DICT_BLOCK_ALIGN, TERM_DICT_DIR_ENTRY_LEN, TERM_DICT_HEADER_LEN, TERM_FLAG_HAS_FREQS,
    TERM_FLAG_HAS_OFFSETS, TERM_FLAG_HAS_POSITIONS, TermDictConfig, TermDictError,
    TermDictFieldDirEntry, TermDictHeader, TermDictSectionReader, TermDictSectionWriter, TermMeta,
    qseg_filename,
};
use quorix_storage::{AlignedBufPool, MmapSlice, SimStorageIo};
use xxhash_rust::xxh3::xxh3_64;

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("SimStorageIo futures always complete immediately"),
    }
}

fn sample_ulid(seed: u8) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    for (idx, slot) in bytes.iter_mut().enumerate() {
        *slot = seed.wrapping_add((idx as u8).wrapping_mul(13));
    }
    SegmentUlid::from_bytes(bytes)
}

fn synthetic_meta(idx: u32) -> TermMeta {
    let doc_freq = (idx % 512) + 1;
    let has_freqs = !idx.is_multiple_of(5);
    let total_term_freq = if has_freqs {
        u64::from(doc_freq) + u64::from(idx % 37)
    } else {
        u64::from(doc_freq)
    };
    let has_positions = idx.is_multiple_of(7);
    let has_offsets = idx.is_multiple_of(14);
    let mut flags = 0_u8;
    if has_freqs {
        flags |= TERM_FLAG_HAS_FREQS;
    }
    if has_positions {
        flags |= TERM_FLAG_HAS_POSITIONS;
    }
    if has_offsets {
        flags |= TERM_FLAG_HAS_OFFSETS;
    }
    let container_mode = if doc_freq > 400 {
        CONTAINER_MODE_DENSE_BITSET
    } else {
        CONTAINER_MODE_POSTINGS
    };
    TermMeta {
        doc_freq,
        total_term_freq,
        postings_offset: u64::from(idx) * 64 + 4096,
        skip_offset: if doc_freq >= 128 {
            u64::from(idx) * 64 + 4224
        } else {
            0
        },
        postings_len: if idx.is_multiple_of(3) {
            (idx % 1024) + 32
        } else {
            0
        },
        block_count: doc_freq.div_ceil(128),
        container_mode,
        flags,
        pos_offset: if has_positions {
            u64::from(idx) * 32 + 32
        } else {
            0
        },
        pos_len: if has_positions { (idx % 256) + 16 } else { 0 },
        start_offsets_offset: if has_offsets {
            u64::from(idx) * 32 + 128
        } else {
            0
        },
        start_offsets_len: if has_offsets { (idx % 128) + 8 } else { 0 },
        len_offsets_offset: if has_offsets {
            u64::from(idx) * 32 + 256
        } else {
            0
        },
        len_offsets_len: if has_offsets { (idx % 64) + 4 } else { 0 },
    }
}

fn bare_meta(idx: u32) -> TermMeta {
    TermMeta {
        doc_freq: idx + 1,
        total_term_freq: u64::from(idx + 1),
        postings_offset: u64::from(idx) * 64,
        skip_offset: 0,
        postings_len: 0,
        block_count: (idx + 1).div_ceil(128),
        container_mode: CONTAINER_MODE_POSTINGS,
        flags: 0,
        pos_offset: 0,
        pos_len: 0,
        start_offsets_offset: 0,
        start_offsets_len: 0,
        len_offsets_offset: 0,
        len_offsets_len: 0,
    }
}

fn build_mixed_corpus(target: usize) -> BTreeMap<Vec<u8>, TermMeta> {
    const ENGLISH: &[&str] = &[
        "accelerator",
        "aggregation",
        "benchmark",
        "cardinality",
        "checkpoint",
        "cluster",
        "compression",
        "coordinator",
        "dictionary",
        "distributed",
        "document",
        "engine",
        "execution",
        "filesystem",
        "highlighter",
        "histogram",
        "immutable",
        "indexing",
        "latency",
        "mapping",
        "metadata",
        "optimizer",
        "pagination",
        "partition",
        "pipeline",
        "postings",
        "replication",
        "retrieval",
        "scheduler",
        "segment",
        "sharding",
        "snapshot",
        "tokenizer",
        "transducer",
        "vectorized",
        "wildcard",
    ];
    const URL_PREFIXES: &[&str] = &[
        "https://api.quorix.io/v1/indices/",
        "https://docs.quorix.io/guide/search/",
        "https://cdn.example.org/assets/2026/",
        "/var/log/quorix/nodes/shard-",
    ];
    const DOTTED_ROOTS: &[&str] = &[
        "org.quorix.index.term_dict.",
        "com.example.telemetry.metrics.",
        "service.http.request.headers.",
        "node.storage.iouring.reactor.",
    ];
    const TURKISH_UTF8: &[&str] = &[
        "İstanbul",
        "ısparta",
        "çağlayan",
        "güneşli",
        "öğrenci",
        "şirket",
        "üretim",
        "bölüm",
        "değerlendirme",
        "ölçüm",
        "süreç",
        "türkçe",
        "東京",
        "日本語",
        "Ελληνικά",
    ];

    let mut map = BTreeMap::new();
    let mut seq = 0_u32;

    // 1. English word combinations (25% of target)
    let eng_target = target / 4;
    let mut i = 0_usize;
    while map.len() < eng_target {
        let w1 = ENGLISH[i % ENGLISH.len()];
        let w2 = ENGLISH[(i / ENGLISH.len()) % ENGLISH.len()];
        let term = format!("{w1}_{w2}_{i:06}").into_bytes();
        map.entry(term).or_insert_with(|| synthetic_meta(seq));
        seq = seq.wrapping_add(1);
        i += 1;
    }

    // 2. URLs and filesystem paths (25% of target)
    let url_target = target / 2;
    i = 0;
    while map.len() < url_target {
        let base = URL_PREFIXES[i % URL_PREFIXES.len()];
        let term = format!("{base}p{:02}/item-{i:06}.json", i % 64).into_bytes();
        map.entry(term).or_insert_with(|| synthetic_meta(seq));
        seq = seq.wrapping_add(1);
        i += 1;
    }

    // 3. Dotted identifiers (20% of target)
    let dot_target = url_target + target / 5;
    i = 0;
    while map.len() < dot_target {
        let root = DOTTED_ROOTS[i % DOTTED_ROOTS.len()];
        let term = format!("{root}sub{}.metric_{i:06}", i % 32).into_bytes();
        map.entry(term).or_insert_with(|| synthetic_meta(seq));
        seq = seq.wrapping_add(1);
        i += 1;
    }

    // 4. UTF-8 / Turkish / multilingual terms (10% of target)
    let utf8_target = dot_target + target / 10;
    i = 0;
    while map.len() < utf8_target {
        let base = TURKISH_UTF8[i % TURKISH_UTF8.len()];
        let term = format!("{base}-{:02}-{i:06}", i % 19).into_bytes();
        map.entry(term).or_insert_with(|| synthetic_meta(seq));
        seq = seq.wrapping_add(1);
        i += 1;
    }

    // 5. Dense shared-prefix numeric series (remainder up to exact target)
    i = 0;
    while map.len() < target {
        let term = format!("shared_prefix_series/ns_{:03}/key_{i:07}", i % 128).into_bytes();
        map.entry(term).or_insert_with(|| synthetic_meta(seq));
        seq = seq.wrapping_add(1);
        i += 1;
    }

    assert_eq!(map.len(), target);
    map
}

fn rewrite_field_checksum(bytes: &mut [u8], field_idx: usize) {
    let entry_start = TERM_DICT_HEADER_LEN + field_idx * TERM_DICT_DIR_ENTRY_LEN;
    let entry_raw: &[u8; TERM_DICT_DIR_ENTRY_LEN] = bytes
        [entry_start..entry_start + TERM_DICT_DIR_ENTRY_LEN]
        .try_into()
        .expect("entry slice");
    let mut entry = TermDictFieldDirEntry::decode(entry_raw);
    let new_hash = xxh3_64(entry.expected_payload_hash_input(bytes));
    entry.field_xxh3_64 = new_hash;
    bytes[entry_start..entry_start + TERM_DICT_DIR_ENTRY_LEN].copy_from_slice(&entry.to_le_bytes());
}

#[test]
fn term_dict_scale_fst_footprint_and_btreemap_parity() {
    #[cfg(miri)]
    const TARGET_TERMS: usize = 400;
    #[cfg(not(miri))]
    const TARGET_TERMS: usize = 1_000_000;

    let truth = build_mixed_corpus(TARGET_TERMS);
    let raw_term_bytes: u64 = truth.keys().map(|k| k.len() as u64).sum();

    let mut writer = TermDictSectionWriter::new().with_legacy_v1();
    let mut fw = writer
        .begin_field(1, TARGET_TERMS as u64)
        .expect("begin field");
    for (term, &meta) in &truth {
        fw.add_term(term, meta).expect("add term");
    }
    let write_summary = fw.finish().expect("finish field");
    let (section_bytes, section_summary) = writer.finish().expect("finish section");

    let fst_bytes = write_summary.fst_len;
    let fst_pct = (fst_bytes as f64 / raw_term_bytes as f64) * 100.0;
    println!(
        "TERM_DICT_FST scale: terms={TARGET_TERMS}, blocks={}, raw_term_bytes={raw_term_bytes}, fst_bytes={fst_bytes}, fst_ratio={fst_pct:.4}%, section_len={}",
        write_summary.block_count, section_summary.section_len
    );
    assert!(
        fst_bytes * 100 < raw_term_bytes * 5,
        "FST footprint {fst_pct:.4}% exceeded 5% cap ({fst_bytes} / {raw_term_bytes})"
    );
    assert_eq!(write_summary.raw_term_bytes, raw_term_bytes);

    let reader = TermDictSectionReader::open(&section_bytes).expect("open section");
    let field = reader.field(1).expect("open field").expect("field present");
    assert_eq!(field.fst_bytes_len() as u64, fst_bytes);
    assert_eq!(field.stats().term_count, TARGET_TERMS as u64);
    assert_eq!(field.stats().doc_count, TARGET_TERMS as u64);

    // Verify 64B alignment of every suffix block relative to Section 1 start.
    for block_idx in 0..field.block_count() {
        let off = field.block_section_offset(block_idx).expect("block offset");
        assert!(
            off.is_multiple_of(TERM_DICT_BLOCK_ALIGN as u64),
            "block {block_idx} offset {off} is not 64B-aligned"
        );
    }

    // 1. Exhaustive full enumeration parity with BTreeMap (all 1M / 2.5K terms!).
    let mut iter = field.iter_all();
    let mut count = 0_usize;
    let mut sampled_present: Vec<(&[u8], TermMeta)> = Vec::new();
    #[cfg(miri)]
    let stride = (TARGET_TERMS / 32).max(1);
    #[cfg(not(miri))]
    let stride = (TARGET_TERMS / 2_000).max(1);
    for (expected_term, &expected_meta) in &truth {
        let (actual_term, actual_meta) = iter
            .next_ref()
            .expect("iter_all ok")
            .expect("expected term present");
        assert_eq!(actual_term, expected_term.as_slice());
        assert_eq!(actual_meta, expected_meta);
        if count == 0 || count == TARGET_TERMS - 1 || count.is_multiple_of(stride) {
            sampled_present.push((expected_term.as_slice(), expected_meta));
        }
        count += 1;
    }
    assert_eq!(count, TARGET_TERMS);
    assert!(iter.next_ref().expect("iter_all end ok").is_none());

    // 2. seek_exact & seek_ceil parity on present keys (first, last, strided across blocks).
    for &(term, expected_meta) in &sampled_present {
        assert_eq!(
            field.seek_exact(term).expect("seek_exact present"),
            Some(expected_meta)
        );
        let ceil = field
            .seek_ceil(term)
            .expect("seek_ceil present")
            .expect("ceil present");
        assert_eq!(ceil.0.as_slice(), term);
        assert_eq!(ceil.1, expected_meta);
    }

    // 3. seek_exact & seek_ceil parity on absent / boundary / gap keys.
    let first_key = truth.keys().next().expect("first key");
    let last_key = truth.keys().next_back().expect("last key");
    let mut absent_probes: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x00],
        {
            let mut k = first_key.clone();
            k.pop();
            k
        },
        {
            let mut k = last_key.clone();
            k.push(0x00);
            k
        },
        vec![0xFF; 16],
        b"https://api.quorix.io/v1/indices/zzz_missing".to_vec(),
        b"shared_prefix_series/ns_000/".to_vec(),
        "İstanbul-99-missing".as_bytes().to_vec(),
    ];
    for &(term, _) in sampled_present.iter().step_by(4) {
        let mut with_nul = term.to_vec();
        with_nul.push(0x00);
        absent_probes.push(with_nul);

        let mut with_ff = term.to_vec();
        with_ff.push(0xFF);
        absent_probes.push(with_ff);

        if term.len() > 2 {
            absent_probes.push(term[..term.len() / 2].to_vec());
        }
    }

    for probe in &absent_probes {
        let expected_exact = truth.get(probe).copied();
        assert_eq!(
            field.seek_exact(probe).expect("seek_exact absent"),
            expected_exact
        );

        let expected_ceil = truth
            .range(probe.clone()..)
            .next()
            .map(|(k, &v)| (k.clone(), v));
        assert_eq!(
            field.seek_ceil(probe).expect("seek_ceil absent"),
            expected_ceil
        );
    }

    // 4. prefix_iter parity across every category + empty + non-matching prefixes.
    let prefixes: &[&[u8]] = &[
        b"",
        b"accelerator_accelerator_",
        b"https://api.quorix.io/v1/indices/p03/",
        b"org.quorix.index.term_dict.sub0.",
        "İstanbul-00-".as_bytes(),
        "çağlayan-".as_bytes(),
        "東京-".as_bytes(),
        b"shared_prefix_series/ns_017/",
        b"zzz_no_such_prefix/",
    ];
    for &prefix in prefixes {
        let expected_iter = truth
            .range(prefix.to_vec()..)
            .take_while(|(k, _)| k.starts_with(prefix));
        let mut actual_iter = field.prefix_iter(prefix);
        if prefix.is_empty() {
            // Count only for empty prefix to avoid duplicating full comparison above.
            let mut n = 0_usize;
            while actual_iter.next_ref().expect("empty prefix ok").is_some() {
                n += 1;
            }
            assert_eq!(n, TARGET_TERMS);
            continue;
        }
        for (ek, &ev) in expected_iter {
            let (ak, av) = actual_iter
                .next_ref()
                .expect("prefix ok")
                .expect("prefix term");
            assert_eq!(ak, ek.as_slice());
            assert_eq!(av, ev);
        }
        assert!(actual_iter.next_ref().expect("prefix end ok").is_none());
    }

    #[cfg(not(miri))]
    reader.verify_integrity().expect("verify 1M section");
}

#[test]
fn term_dict_edge_cases_boundaries_binary_and_long_prefixes() {
    // 1. 0-term field.
    {
        let mut w = TermDictSectionWriter::new();
        let s = w
            .write_field(0, 0, Vec::<(Vec<u8>, TermMeta)>::new())
            .expect("empty field");
        assert_eq!(s.block_count, 0);
        assert_eq!(s.fst_len, 0);
        assert_eq!(s.stats.term_count, 0);
        let (bytes, _) = w.finish().expect("finish empty");
        let r = TermDictSectionReader::open(&bytes).expect("open empty");
        r.verify_integrity().expect("verify empty");
        let f = r.field(0).expect("open f0").expect("f0 exists");
        assert_eq!(f.block_count(), 0);
        assert_eq!(f.seek_exact(b"").expect("seek empty"), None);
        assert_eq!(f.seek_ceil(b"").expect("ceil empty"), None);
        assert!(f.iter_all().next().is_none());
        assert!(f.prefix_iter(b"a").next().is_none());
        assert!(r.field(99).expect("absent field").is_none());
    }

    // 2. Empty byte string b"" alone.
    {
        let mut w = TermDictSectionWriter::new();
        let meta = bare_meta(0);
        w.write_field(2, 1, vec![(Vec::new(), meta)])
            .expect("empty term alone");
        let (bytes, _) = w.finish().expect("finish");
        let r = TermDictSectionReader::open(&bytes).expect("open");
        r.verify_integrity().expect("verify");
        let f = r.field(2).expect("field").expect("exists");
        assert_eq!(f.seek_exact(b"").expect("exact empty"), Some(meta));
        assert_eq!(f.seek_exact(b"\x00").expect("exact nul"), None);
        assert_eq!(
            f.seek_ceil(b"").expect("ceil empty"),
            Some((Vec::new(), meta))
        );
        assert_eq!(f.seek_ceil(b"\x00").expect("ceil past empty"), None);
        assert_eq!(
            f.prefix_iter(b"a")
                .collect::<Result<Vec<_>, _>>()
                .expect("prefix"),
            vec![]
        );
    }

    // 3. Exact boundary sizes: 1, 24, 25, 48, 49, 50, 96, 97.
    for count in [1usize, 24, 25, 48, 49, 50, 96, 97] {
        let mut w = TermDictSectionWriter::new().with_legacy_v1();
        let mut truth = BTreeMap::new();
        for i in 0..count {
            let key = if i == 0 && count > 1 {
                Vec::new()
            } else {
                format!("k_{i:04}").into_bytes()
            };
            truth.insert(key, synthetic_meta(i as u32));
        }
        w.write_field(5, count as u64, truth.clone())
            .expect("write boundary field");
        let (bytes, _) = w.finish().expect("finish boundary");
        let r = TermDictSectionReader::open(&bytes).expect("open boundary");
        r.verify_integrity().expect("verify boundary");
        let f = r.field(5).expect("field").expect("exists");

        for b in 0..f.block_count() {
            assert!(
                f.block_section_offset(b)
                    .expect("offset")
                    .is_multiple_of(TERM_DICT_BLOCK_ALIGN as u64)
            );
        }
        let got: BTreeMap<Vec<u8>, TermMeta> = f.iter_all().map(|res| res.expect("item")).collect();
        assert_eq!(got, truth, "mismatch at count={count}");
        for (k, &v) in &truth {
            assert_eq!(f.seek_exact(k).expect("exact"), Some(v));
        }
    }

    // 4. Non-UTF-8 binary keys + 200-byte shared prefixes (> 100 terms).
    {
        let mut truth = BTreeMap::new();
        let mut seq = 0_u32;
        for b0 in [0x00_u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
            for b1 in [0x00_u8, 0x42, 0x80, 0xFE, 0xFF] {
                truth.insert(vec![b0, b1, seq as u8, 0xFF], bare_meta(seq));
                seq += 1;
            }
        }
        let long_prefix = vec![b'P'; 200];
        for i in 0..120_u32 {
            let mut k = long_prefix.clone();
            k.extend_from_slice(format!("_suffix_{i:04}").as_bytes());
            truth.insert(k, synthetic_meta(seq));
            seq += 1;
        }

        let mut w = TermDictSectionWriter::new();
        w.write_field(9, 250, truth.clone())
            .expect("write binary + long prefix");
        let (bytes, _) = w.finish().expect("finish");
        let r = TermDictSectionReader::open(&bytes).expect("open");
        r.verify_integrity().expect("verify");
        let f = r.field(9).expect("field").expect("exists");

        for (k, &v) in &truth {
            assert_eq!(f.seek_exact(k).expect("exact binary/long"), Some(v));
            assert_eq!(
                f.seek_ceil(k).expect("ceil binary/long"),
                Some((k.clone(), v))
            );
        }
        let long_hits: Vec<_> = f
            .prefix_iter(&long_prefix)
            .map(|res| res.expect("item").0)
            .collect();
        assert_eq!(long_hits.len(), 120);
        assert_eq!(f.seek_exact(&long_prefix).expect("prefix not a term"), None);
    }

    // 5. Unsorted, duplicate term, duplicate field, and invalid config rejections.
    {
        let mut w = TermDictSectionWriter::new();
        let mut fw = w.begin_field(10, 5).expect("begin");
        fw.add_term(b"beta", bare_meta(0)).expect("beta");
        assert_eq!(
            fw.add_term(b"beta", bare_meta(1)),
            Err(TermDictError::UnsortedOrDuplicateTerm)
        );
        assert_eq!(
            fw.add_term(b"alpha", bare_meta(1)),
            Err(TermDictError::UnsortedOrDuplicateTerm)
        );
        fw.add_term(b"gamma", bare_meta(2)).expect("gamma");
        fw.finish().expect("finish after rejected inputs");

        assert_eq!(
            w.begin_field(10, 1).err(),
            Some(TermDictError::DuplicateField { field_id: 10 })
        );

        assert!(matches!(
            TermDictSectionWriter::with_config(TermDictConfig {
                min_block_terms: 0,
                max_block_terms: 48,
            }),
            Err(TermDictError::InvalidBlockConfig { .. })
        ));
        assert!(matches!(
            TermDictSectionWriter::with_config(TermDictConfig {
                min_block_terms: 50,
                max_block_terms: 48,
            }),
            Err(TermDictError::InvalidBlockConfig { .. })
        ));
    }

    // 6. Out-of-order multi-field insertion sorted by field_id in directory.
    {
        let mut w = TermDictSectionWriter::new();
        w.write_field(42, 10, vec![(b"zeta".to_vec(), bare_meta(1))])
            .expect("field 42");
        w.write_field(3, 5, vec![(b"alpha".to_vec(), bare_meta(2))])
            .expect("field 3");
        w.write_field(17, 0, Vec::<(Vec<u8>, TermMeta)>::new())
            .expect("field 17 empty");
        let (bytes, summary) = w.finish().expect("finish multi");
        assert_eq!(summary.field_count, 3);
        let ids: Vec<u32> = summary.fields.iter().map(|f| f.stats.field_id).collect();
        assert_eq!(ids, vec![3, 17, 42]);

        let r = TermDictSectionReader::open(&bytes).expect("open multi");
        r.verify_integrity().expect("verify multi");
        assert_eq!(
            r.field(3)
                .expect("f3")
                .expect("exists")
                .seek_exact(b"alpha")
                .expect("alpha"),
            Some(bare_meta(2))
        );
        assert_eq!(
            r.field(17)
                .expect("f17")
                .expect("exists")
                .stats()
                .term_count,
            0
        );
        assert_eq!(
            r.field(42)
                .expect("f42")
                .expect("exists")
                .seek_exact(b"zeta")
                .expect("zeta"),
            Some(bare_meta(1))
        );
    }
}

type TermFixture = (
    Vec<u8>,
    IndexOptions,
    Vec<PostingInput>,
    Vec<Vec<PositionOccurrence>>,
);

fn build_full_qseg_bundle(ulid: SegmentUlid) -> (Vec<u8>, Vec<TermFixture>, Vec<FieldBm25Stats>) {
    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();

    let terms: Vec<TermFixture> = vec![
        (
            b"alpha_docs_only".to_vec(),
            IndexOptions::Docs,
            vec![PostingInput::new(0, 1, 10), PostingInput::new(3, 1, 12)],
            vec![],
        ),
        (
            b"beta_freqs".to_vec(),
            IndexOptions::Freqs,
            vec![
                PostingInput::new(1, 2, 11),
                PostingInput::new(2, 5, 9),
                PostingInput::new(7, 1, 15),
            ],
            vec![],
        ),
        (
            b"gamma_positions".to_vec(),
            IndexOptions::Positions,
            vec![PostingInput::new(0, 2, 8), PostingInput::new(4, 3, 7)],
            vec![
                vec![
                    PositionOccurrence::position_only(0),
                    PositionOccurrence::position_only(5),
                ],
                vec![
                    PositionOccurrence::position_only(1),
                    PositionOccurrence::position_only(1), // pos_inc == 0 synonym
                    PositionOccurrence::position_only(9),
                ],
            ],
        ),
        (
            b"delta_offsets".to_vec(),
            IndexOptions::Offsets,
            (0..140_u32)
                .map(|d| PostingInput::new(d * 2, 1 + (d % 2), 10))
                .collect(),
            (0..140_u32)
                .map(|d| {
                    let tf = 1 + (d % 2);
                    (0..tf)
                        .map(|j| PositionOccurrence::with_offsets(j * 3, j * 10, j * 10 + 5))
                        .collect()
                })
                .collect(),
        ),
    ];

    // Sort strictly ascending before writing to Section 1.
    let mut sorted = terms;
    sorted.sort_by(|a, b| a.0.cmp(&b.0));

    let mut fw = term_dict_writer.begin_field(0, 280).expect("begin field 0");
    for (term, index_options, postings, occs_per_doc) in &sorted {
        let has_freqs = !matches!(index_options, IndexOptions::Docs);
        let p_meta = postings_writer
            .write_term(postings, has_freqs)
            .expect("write postings");
        let mut t_meta = TermMeta::from(&p_meta);

        if index_options.has_positions() {
            let doc_occs = postings
                .iter()
                .zip(occs_per_doc.iter())
                .map(|(p, occs)| (p.doc_id, occs.as_slice()));
            let pos_meta = positions_writer
                .write_term(*index_options, doc_occs)
                .expect("write positions");
            t_meta = t_meta
                .with_positions_meta(&pos_meta)
                .expect("attach positions meta");
        }

        fw.add_term(term, t_meta).expect("add term");
    }
    let f0_summary = fw.finish().expect("finish field 0");
    let expected_bm25 = vec![f0_summary.stats.to_field_bm25_stats()];

    let mut qseg = QsegWriter::new(ulid, 280).expect("qseg writer");
    let td_summary = term_dict_writer
        .finish_into_qseg(&mut qseg)
        .expect("section 1");
    assert_eq!(td_summary.field_bm25_stats(), expected_bm25);
    qseg.add_section(SectionKind::Postings, postings_writer.finish())
        .expect("section 2");
    positions_writer
        .finish_into_qseg(&mut qseg)
        .expect("section 3");
    qseg.set_field_stats(expected_bm25.clone());

    let (bundle, _) = qseg.to_bytes().expect("serialize qseg");
    (bundle, sorted, expected_bm25)
}

fn verify_full_qseg_reader(
    qseg: &QsegReader,
    expected_terms: &[TermFixture],
    expected_bm25: &[FieldBm25Stats],
) {
    assert_eq!(qseg.footer().field_stats, expected_bm25);

    let td = TermDictSectionReader::open_from_qseg(qseg).expect("open section 1");
    td.verify_integrity().expect("verify section 1");
    assert_eq!(td.field_bm25_stats(), expected_bm25);
    let field = td.field(0).expect("open f0").expect("f0 exists");

    let postings = PostingsSectionReader::from_qseg(qseg).expect("open section 2");
    let pos_decoded = quorix_index::decode_positions_bytes(
        qseg.section_bytes(SectionKind::PositionsOffsets)
            .expect("pos bytes"),
    )
    .expect("decode pos");
    let positions = PositionsSectionReader::open(&pos_decoded).expect("open section 3");
    positions.verify_payload().expect("verify section 3");

    for (term, index_options, expected_postings, expected_occs) in expected_terms {
        let meta = field
            .seek_exact(term)
            .expect("seek_exact")
            .expect("term present");
        let p_meta = meta.to_term_posting_meta();
        assert_eq!(
            p_meta.has_freqs,
            !matches!(index_options, IndexOptions::Docs)
        );

        let mut cursor = postings.open_cursor(p_meta).expect("open postings cursor");
        let mut got_docs = Vec::new();
        while cursor.next_doc() != NO_MORE_DOCS {
            got_docs.push((cursor.doc(), cursor.freq()));
        }
        let exp_docs: Vec<(u32, u32)> = expected_postings
            .iter()
            .map(|p| (p.doc_id, p.freq))
            .collect();
        assert_eq!(got_docs, exp_docs);

        if index_options.has_positions() {
            let pos_meta = meta.to_term_positions_meta();
            assert_eq!(pos_meta.index_options, *index_options);
            let mut pr = positions.open_term(&pos_meta).expect("open positions");
            for (p, exp_doc_occs) in expected_postings.iter().zip(expected_occs.iter()) {
                pr.begin_doc(p.freq);
                let mut got_occs = Vec::new();
                while let Some(occ) = pr.next_occurrence().expect("next occ") {
                    got_occs.push(occ);
                }
                assert_eq!(&got_occs, exp_doc_occs);
            }
            assert_eq!(pr.remaining_total(), 0);
        }
    }
}

#[test]
fn term_dict_full_qseg_sim_storage_end_to_end() {
    let ulid = sample_ulid(7);
    let (bundle, terms, bm25) = build_full_qseg_bundle(ulid);

    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(8);
    let dir = PathBuf::from("/shard");
    io.create_dir_all(&dir).expect("create /shard");
    let path = dir.join(qseg_filename(ulid));

    // Write via QsegWriter::write_to_storage and reopen via SimStorageIo MmapSlice.
    let mut qseg_w = QsegWriter::new(ulid, 280).expect("writer");
    let qr_mem = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open mem");
    for kind in [
        SectionKind::TermDictFst,
        SectionKind::Postings,
        SectionKind::PositionsOffsets,
    ] {
        qseg_w
            .add_section(kind, qr_mem.section_bytes(kind).expect("section").to_vec())
            .expect("copy section");
    }
    qseg_w.set_field_stats(bm25.clone());
    block_on(qseg_w.write_to_storage(&io, &pool, &path)).expect("write to sim storage");

    let qseg_r = block_on(QsegReader::open_from_storage(&io, &path)).expect("open from sim");
    verify_full_qseg_reader(&qseg_r, &terms, &bm25);
}

#[cfg(not(miri))]
#[tokio::test]
async fn term_dict_full_qseg_native_storage_mmap_end_to_end() {
    use quorix_storage::{NativeStorageIo, ReactorConfig};

    let ulid = sample_ulid(19);
    let (bundle, terms, bm25) = build_full_qseg_bundle(ulid);

    let tmp_dir = std::env::temp_dir().join(format!(
        "quorix_term_dict_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let path = tmp_dir.join(qseg_filename(ulid));

    let io = NativeStorageIo::new(ReactorConfig::default()).expect("native io");
    let pool = AlignedBufPool::with_capacity(8);

    let mut qseg_w = QsegWriter::new(ulid, 280).expect("writer");
    let qr_mem = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open mem");
    for kind in [
        SectionKind::TermDictFst,
        SectionKind::Postings,
        SectionKind::PositionsOffsets,
    ] {
        qseg_w
            .add_section(kind, qr_mem.section_bytes(kind).expect("section").to_vec())
            .expect("copy section");
    }
    qseg_w.set_field_stats(bm25.clone());
    qseg_w
        .write_to_storage(&io, &pool, &path)
        .await
        .expect("write native");

    let qseg_r = QsegReader::open_from_storage(&io, &path)
        .await
        .expect("open native");
    assert!(qseg_r.is_mmap());
    verify_full_qseg_reader(&qseg_r, &terms, &bm25);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn term_dict_corruption_detection_comprehensive() {
    let mut writer = TermDictSectionWriter::new().with_legacy_v1();
    let mut fw = writer.begin_field(0, 100).expect("begin");
    for i in 0..80_u32 {
        fw.add_term(format!("word_{i:04}").as_bytes(), synthetic_meta(i))
            .expect("add");
    }
    fw.finish().expect("finish field");
    let (valid, _) = writer.finish().expect("finish section");

    let dir_raw: &[u8; TERM_DICT_DIR_ENTRY_LEN] = valid
        [TERM_DICT_HEADER_LEN..TERM_DICT_HEADER_LEN + TERM_DICT_DIR_ENTRY_LEN]
        .try_into()
        .expect("dir");
    let entry = TermDictFieldDirEntry::decode(dir_raw);

    // 1. Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'Z';
    assert!(matches!(
        TermDictSectionReader::open(&bad_magic),
        Err(TermDictError::BadMagic { .. })
    ));

    // 2. Unsupported version.
    let mut bad_ver = valid.clone();
    bad_ver[4..6].copy_from_slice(&9_u16.to_le_bytes());
    assert!(matches!(
        TermDictSectionReader::open(&bad_ver),
        Err(TermDictError::UnsupportedVersion { version: 9 })
    ));

    // 3. Non-zero reserved header field with recomputed CRC32C.
    let mut bad_res = valid.clone();
    bad_res[6..8].copy_from_slice(&1_u16.to_le_bytes());
    let new_crc = quorix_storage::crc32c(&bad_res[..24]);
    bad_res[24..28].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        TermDictSectionReader::open(&bad_res),
        Err(TermDictError::NonZeroReserved { .. })
    ));

    // 4. Corrupted header CRC32C.
    let mut bad_crc = valid.clone();
    bad_crc[8] ^= 0x01;
    assert!(matches!(
        TermDictSectionReader::open(&bad_crc),
        Err(TermDictError::HeaderCrcMismatch { .. })
    ));

    // 5. Misaligned blocks_offset rejected on open().
    let mut misaligned = valid.clone();
    let mut bad_entry = entry;
    bad_entry.blocks_offset += 16;
    misaligned[TERM_DICT_HEADER_LEN..TERM_DICT_HEADER_LEN + TERM_DICT_DIR_ENTRY_LEN]
        .copy_from_slice(&bad_entry.to_le_bytes());
    assert!(matches!(
        TermDictSectionReader::open(&misaligned),
        Err(TermDictError::UnalignedBlocksOffset { field_id: 0, .. })
    ));

    // 6. Bit-flip in suffix block triggers FieldChecksumMismatch.
    let mut bad_xxh3 = valid.clone();
    bad_xxh3[entry.blocks_offset as usize + 4] ^= 0x80;
    let r = TermDictSectionReader::open(&bad_xxh3).expect("O(1) open skips payload hash");
    assert!(matches!(
        r.verify_integrity(),
        Err(TermDictError::FieldChecksumMismatch { field_id: 0, .. })
    ));

    // 7. Corrupted FST bytes (both original checksum and recomputed checksum proving fst.verify()).
    let mut bad_fst = valid.clone();
    bad_fst[entry.fst_offset as usize + 20] ^= 0xFF;
    let r_fst_orig = TermDictSectionReader::open(&bad_fst).expect("open bad fst");
    assert!(matches!(
        r_fst_orig.verify_integrity(),
        Err(TermDictError::FieldChecksumMismatch { field_id: 0, .. })
    ));
    rewrite_field_checksum(&mut bad_fst, 0);
    let r_fst_crc = TermDictSectionReader::open(&bad_fst).expect("open bad fst crc");
    assert!(matches!(
        r_fst_crc.verify_integrity(),
        Err(TermDictError::CorruptFst { .. })
    ));

    // 8. Truncated FST version header rejected cleanly on field().
    let mut bad_fst_ver = valid.clone();
    bad_fst_ver[entry.fst_offset as usize..entry.fst_offset as usize + 8]
        .copy_from_slice(&2_u64.to_le_bytes());
    let r_bad_ver = TermDictSectionReader::open(&bad_fst_ver).expect("open");
    assert!(matches!(
        r_bad_ver.field(0),
        Err(TermDictError::CorruptFst { .. })
    ));

    // 9. Truncated suffix block rejected on open().
    let truncated = &valid[..valid.len() - 10];
    assert!(matches!(
        TermDictSectionReader::open(truncated),
        Err(TermDictError::InvalidDirectory { .. })
    ));

    // 10. Truncated header rejected cleanly.
    let tiny = &valid[..TERM_DICT_HEADER_LEN - 1];
    assert!(matches!(
        TermDictSectionReader::open(tiny),
        Err(TermDictError::SectionTooShort { .. })
    ));
    let header_only = TermDictHeader::new(1, TERM_DICT_HEADER_LEN as u64).to_le_bytes();
    assert!(matches!(
        TermDictSectionReader::open(&header_only),
        Err(TermDictError::SectionTooShort { .. })
    ));

    // 11. Truncated suffix block via shrunk blocks_len with recomputed field checksum.
    let mut shrunk_blk = valid.clone();
    let mut shrunk_entry = entry;
    shrunk_entry.blocks_len -= 1;
    let entry_start = TERM_DICT_HEADER_LEN;
    shrunk_blk[entry_start..entry_start + TERM_DICT_DIR_ENTRY_LEN]
        .copy_from_slice(&shrunk_entry.to_le_bytes());
    rewrite_field_checksum(&mut shrunk_blk, 0);
    let r_shrunk = TermDictSectionReader::open(&shrunk_blk).expect("open shrunk");
    assert!(matches!(
        r_shrunk.verify_integrity(),
        Err(TermDictError::CorruptBlockOffsets { .. })
    ));
}
