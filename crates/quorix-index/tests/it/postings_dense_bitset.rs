//! Integration tests for `DENSE_BITSET` 4096-docID chunk container mode.

#![deny(unsafe_code)]

use pulp::Arch;
use quorix_common::{QuorixRng, SELECTION_MASK_WORDS, SegmentUlid, SimRng, SimdCaps};
use quorix_index::{
    BLOCK_LEN, CONTAINER_MODE_DENSE_BITSET, CONTAINER_MODE_POSTINGS, DENSE_BITSET_HEADER_LEN,
    DENSE_CHUNK_BYTES, DENSE_CHUNK_DIR_ENTRY_LEN, DENSE_CHUNK_DOCS, DENSE_WINDOW_DOCS,
    DenseBitsetConfig, DenseBitsetHeader, DenseBitsetReader, MAX_DOC_ID, NO_MORE_DOCS,
    POSTINGS_BLOCK_ALIGN, PostingInput, PostingsError, PostingsSectionReader,
    PostingsSectionWriter, QSEG_SECTION_ALIGN, QsegReader, QsegWriter, SectionKind,
    TermPostingCursor,
};
use quorix_storage::{MmapSlice, crc32c};

const FIVE_GIB: u64 = 5_368_709_120;

#[derive(Clone, Copy, Debug)]
enum TfMode {
    Scoreless,
    AllOnes,
    Varying,
}

impl TfMode {
    const fn has_freqs(self) -> bool {
        !matches!(self, Self::Scoreless)
    }

    fn freq_for(self, idx: usize, rng: &mut SimRng) -> u32 {
        match self {
            Self::Scoreless | Self::AllOnes => 1,
            Self::Varying => {
                // Mix all-one 128-doc blocks, small values, large values, and u32::MAX.
                let block_idx = idx / BLOCK_LEN;
                if block_idx.is_multiple_of(3) {
                    1
                } else if idx % BLOCK_LEN == 5 && block_idx % 5 == 2 {
                    u32::MAX
                } else if block_idx.is_multiple_of(2) {
                    (rng.next_u32() % 15) + 1
                } else {
                    (rng.next_u32() % 4096) + 1
                }
            }
        }
    }
}

fn build_density_postings(
    num_docs: u32,
    density_per_mille: u32,
    tf_mode: TfMode,
    seed: u64,
) -> Vec<PostingInput> {
    let mut rng = SimRng::from_seed(seed);
    let mut out = Vec::new();
    for doc_id in 0..num_docs {
        let matched = if density_per_mille >= 1000 {
            true
        } else {
            (rng.next_u32() % 1000) < density_per_mille
        };
        if matched {
            let freq = tf_mode.freq_for(out.len(), &mut rng);
            let norm = (rng.next_u32() % 256) as u8;
            out.push(PostingInput::new(doc_id, freq, norm));
        }
    }
    if out.is_empty() {
        let freq = tf_mode.freq_for(0, &mut rng);
        out.push(PostingInput::new(0, freq, 42));
    }
    out
}

fn scalar_and_window(
    a: &[u64; SELECTION_MASK_WORDS],
    b: &[u64; SELECTION_MASK_WORDS],
) -> ([u64; SELECTION_MASK_WORDS], u32) {
    let mut out = [0_u64; SELECTION_MASK_WORDS];
    let mut count = 0_u32;
    for i in 0..SELECTION_MASK_WORDS {
        let w = a[i] & b[i];
        out[i] = w;
        count += w.count_ones();
    }
    (out, count)
}

fn scalar_or_window(
    a: &[u64; SELECTION_MASK_WORDS],
    b: &[u64; SELECTION_MASK_WORDS],
) -> ([u64; SELECTION_MASK_WORDS], u32) {
    let mut out = [0_u64; SELECTION_MASK_WORDS];
    let mut count = 0_u32;
    for i in 0..SELECTION_MASK_WORDS {
        let w = a[i] | b[i];
        out[i] = w;
        count += w.count_ones();
    }
    (out, count)
}

fn patch_header_crc(bytes: &mut [u8]) {
    let crc = crc32c(&bytes[..60]);
    bytes[60..64].copy_from_slice(&crc.to_le_bytes());
}

fn verify_dense_against_bp128(
    postings: &[PostingInput],
    has_freqs: bool,
    num_docs: u32,
    seed: u64,
) {
    let mut writer = PostingsSectionWriter::new();
    let meta_bp128 = writer.write_term(postings, has_freqs).expect("write bp128");
    let meta_dense = writer
        .write_term_dense_bitset(postings, has_freqs)
        .expect("write dense");
    assert_eq!(meta_dense.container_mode, CONTAINER_MODE_DENSE_BITSET);
    assert!(meta_dense.is_dense_bitset());
    assert!(!meta_dense.has_skip_list());
    assert_eq!(meta_dense.skip_offset, 0);
    assert_eq!(meta_dense.posting_offset % POSTINGS_BLOCK_ALIGN as u64, 0);
    assert_eq!(meta_dense.doc_freq, meta_bp128.doc_freq);
    assert_eq!(meta_dense.total_term_freq, meta_bp128.total_term_freq);
    assert_eq!(meta_dense.has_freqs, meta_bp128.has_freqs);

    let reader = PostingsSectionReader::new(writer.as_bytes());
    let dense = reader.open_dense_bitset(meta_dense).expect("open dense");
    let mut bp_cur = reader.open_cursor(meta_bp128).expect("open bp128 cursor");
    let mut dn_cur = reader
        .open_dense_cursor(meta_dense)
        .expect("open dense cursor");

    // 1. Verify chunk upper bounds (max_tf, min_norm) against source postings.
    let mut start = 0usize;
    let mut c_idx = 0usize;
    while start < postings.len() {
        let chunk_id = postings[start].doc_id >> 12;
        let mut end = start + 1;
        while end < postings.len() && (postings[end].doc_id >> 12) == chunk_id {
            end += 1;
        }
        let slice = &postings[start..end];
        let entry = dense.chunk_entry(c_idx).expect("dir entry");
        assert_eq!(entry.chunk_id, chunk_id);
        assert_eq!(entry.chunk_doc_count as usize, slice.len());
        let expected_max_tf = if dense.header().has_tf_stream() {
            slice.iter().map(|p| p.freq).max().unwrap()
        } else {
            1
        };
        let expected_min_norm = slice.iter().map(|p| p.norm).min().unwrap();
        assert_eq!(entry.chunk_max_tf, expected_max_tf);
        assert_eq!(entry.chunk_min_norm, expected_min_norm);
        assert_eq!(entry.is_all_set(), slice.len() == DENSE_CHUNK_DOCS);
        start = end;
        c_idx += 1;
    }
    assert_eq!(c_idx, dense.chunk_count());

    // 2. Full sequential next_doc() parity.
    assert_eq!(dn_cur.doc(), bp_cur.doc());
    assert_eq!(dn_cur.freq(), bp_cur.freq());
    for p in postings {
        let b_doc = bp_cur.next_doc();
        let d_doc = dn_cur.next_doc();
        assert_eq!(d_doc, b_doc);
        assert_eq!(d_doc, p.doc_id);
        assert_eq!(dn_cur.freq(), bp_cur.freq());
        assert_eq!(dn_cur.freq(), if has_freqs { p.freq } else { 1 });
    }
    assert_eq!(dn_cur.next_doc(), NO_MORE_DOCS);
    assert_eq!(bp_cur.next_doc(), NO_MORE_DOCS);
    assert_eq!(dn_cur.doc(), NO_MORE_DOCS);
    assert_eq!(dn_cur.freq(), 0);
    assert_eq!(dn_cur.error(), None);
    assert_eq!(bp_cur.error(), None);

    // 3. Window mask, SIMD AND/OR, and extract_window_tfs_1024 parity across all windows.
    let mut rng = SimRng::from_seed(seed ^ 0xA5A5_5A5A);
    let mut base_doc = 0_u32;
    let mut post_pos = 0usize;
    while base_doc < num_docs.saturating_add(1024) {
        let mut expected_mask = [0_u64; SELECTION_MASK_WORDS];
        let mut expected_tfs = [0_u32; DENSE_WINDOW_DOCS];
        while post_pos < postings.len() && postings[post_pos].doc_id < base_doc + 1024 {
            let rel = (postings[post_pos].doc_id - base_doc) as usize;
            expected_mask[rel >> 6] |= 1_u64 << (rel & 63);
            expected_tfs[rel] = if has_freqs {
                postings[post_pos].freq
            } else {
                1
            };
            post_pos += 1;
        }
        let expected_opt = if expected_mask.iter().all(|&w| w == 0) {
            None
        } else {
            Some(expected_mask)
        };
        assert_eq!(dense.window_mask_1024(base_doc), expected_opt);

        let mut live = [0_u64; SELECTION_MASK_WORDS];
        for slot in &mut live {
            *slot = rng.next_u64();
        }
        let mut and_buf = live;
        let (exp_and, exp_and_pop) = scalar_and_window(&live, &expected_mask);
        assert_eq!(
            dense.intersect_window_1024(base_doc, &mut and_buf),
            exp_and_pop
        );
        assert_eq!(and_buf, exp_and);

        let mut or_buf = live;
        let (exp_or, exp_or_pop) = scalar_or_window(&live, &expected_mask);
        assert_eq!(dense.union_window_1024(base_doc, &mut or_buf), exp_or_pop);
        assert_eq!(or_buf, exp_or);

        let mut ext_mask = [0_u64; SELECTION_MASK_WORDS];
        let mut ext_tfs = [0_u32; DENSE_WINDOW_DOCS];
        let ext_pop = dense
            .extract_window_tfs_1024(base_doc, &live, &mut ext_mask, &mut ext_tfs)
            .expect("extract window tfs");
        assert_eq!(ext_pop, exp_and_pop);
        assert_eq!(ext_mask, exp_and);
        for (wi, &word) in ext_mask.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let bit = m.trailing_zeros();
                m &= m - 1;
                let off = wi * 64 + bit as usize;
                assert_eq!(ext_tfs[off], expected_tfs[off]);
            }
        }

        base_doc += 1024;
    }

    // 4. Random advance(target) parity (including hits, misses, duplicates, EOF, NO_MORE_DOCS).
    let max_doc = postings[postings.len() - 1].doc_id;
    let mut bp_adv = reader.open_cursor(meta_bp128).expect("bp adv");
    let mut dn_adv = reader.open_dense_cursor(meta_dense).expect("dn adv");
    let mut targets = vec![0_u32];
    let mut cursor_pos = 0_u32;
    while cursor_pos <= max_doc {
        let stride = match rng.next_u32() % 5 {
            0 => 0,
            1 => 1,
            2 => (rng.next_u32() % 65) + 1,
            3 => (rng.next_u32() % 1500) + 1,
            _ => {
                let hit = postings[rng.next_u32() as usize % postings.len()].doc_id;
                hit.saturating_sub(cursor_pos)
            }
        };
        let Some(next) = cursor_pos.checked_add(stride) else {
            break;
        };
        targets.push(next);
        if next > max_doc {
            break;
        }
        cursor_pos = if stride == 0 {
            cursor_pos.saturating_add(1)
        } else {
            next
        };
    }
    targets.push(max_doc);
    targets.push(max_doc.saturating_add(1));
    targets.push(NO_MORE_DOCS);

    for target in targets {
        let b = bp_adv.advance(target);
        let d = dn_adv.advance(target);
        assert_eq!(d, b, "advance({target}) mismatch");
        assert_eq!(dn_adv.freq(), bp_adv.freq(), "freq after advance({target})");
    }
    assert_eq!(dn_adv.error(), None);
    assert_eq!(bp_adv.error(), None);

    // Verify cursor-cached lookup does not disturb iterator state before/mid iteration.
    let mut mixed_cur = reader.open_dense_cursor(meta_dense).expect("mixed cursor");
    let last_base = max_doc & !1023;
    let mut scratch_mask = [u64::MAX; SELECTION_MASK_WORDS];
    let _ = mixed_cur.intersect_window_1024(last_base, &mut scratch_mask);
    assert_eq!(mixed_cur.next_doc(), postings[0].doc_id);
    assert_eq!(
        mixed_cur.freq(),
        if has_freqs { postings[0].freq } else { 1 }
    );
    if postings.len() > 1 {
        assert!(mixed_cur.window_mask_1024(last_base).is_some());
        assert_eq!(mixed_cur.next_doc(), postings[1].doc_id);
        assert_eq!(
            mixed_cur.freq(),
            if has_freqs { postings[1].freq } else { 1 }
        );
    }
}

#[test]
fn dense_bitset_parity_across_densities_and_tf_modes() {
    let densities = [1_u32, 50, 200, 500, 950, 1000];
    let tf_modes = [TfMode::Scoreless, TfMode::AllOnes, TfMode::Varying];

    for (d_idx, &density) in densities.iter().enumerate() {
        let num_docs = if cfg!(miri) {
            if density == 1 { 8192 } else { 4096 }
        } else if density == 1000 {
            12_288
        } else {
            16_384
        };

        for (t_idx, &tf_mode) in tf_modes.iter().enumerate() {
            let seed = 0xD00D_0000 + (d_idx as u64) * 100 + (t_idx as u64) * 7;
            let postings = build_density_postings(num_docs, density, tf_mode, seed);
            verify_dense_against_bp128(&postings, tf_mode.has_freqs(), num_docs, seed);

            // Check 0-byte bitset for ALL_SET chunks and 0-byte tf stream for scoreless/all_tf_one.
            let mut writer = PostingsSectionWriter::new();
            let meta = writer
                .write_term_dense_bitset(&postings, tf_mode.has_freqs())
                .expect("write");
            let reader = PostingsSectionReader::new(writer.as_bytes());
            let dense = reader.open_dense_bitset(meta).expect("open");

            if density == 1000 {
                let dir_end = (DENSE_BITSET_HEADER_LEN
                    + dense.chunk_count() * DENSE_CHUNK_DIR_ENTRY_LEN)
                    as u64;
                assert_eq!(dense.header().chunks_offset, dir_end.next_multiple_of(64));
                if !matches!(tf_mode, TfMode::Varying) {
                    assert_eq!(dense.header().tf_offset, 0);
                    assert_eq!(dense.header().total_bytes, dense.header().chunks_offset);
                } else {
                    assert_eq!(dense.header().tf_offset, dense.header().chunks_offset);
                }
            } else if !matches!(tf_mode, TfMode::Varying) {
                assert_eq!(dense.header().tf_offset, 0);
                let expected_end = dense.header().chunks_offset
                    + (dense.chunk_count() as u64) * (DENSE_CHUNK_BYTES as u64);
                assert_eq!(dense.header().total_bytes, expected_end);
            }
        }
    }
}

#[test]
fn dense_bitset_non_contiguous_chunks_and_extreme_doc_ids() {
    let mut postings = Vec::new();
    let chunk_ids = [0_u32, 3, 17, 1024, (MAX_DOC_ID >> 12)];
    for &cid in &chunk_ids {
        let base = cid << 12;
        let offsets: &[u32] = if cid == (MAX_DOC_ID >> 12) {
            &[0, 1, 63, 64, 1023, 1024, 2047, MAX_DOC_ID & 4095]
        } else {
            &[0, 1, 63, 64, 511, 1023, 1024, 2048, 4095]
        };
        for &off in offsets {
            postings.push(PostingInput::new(
                base + off,
                (off % 9) + 1,
                (off % 200) as u8,
            ));
        }
    }

    let mut writer = PostingsSectionWriter::with_virtual_base_offset(FIVE_GIB);
    let meta = writer
        .write_term_dense_bitset(&postings, true)
        .expect("write 5 GiB gapped");
    assert!(meta.posting_offset >= FIVE_GIB);
    assert_eq!(meta.posting_offset % POSTINGS_BLOCK_ALIGN as u64, 0);

    let reader = PostingsSectionReader::with_virtual_base_offset(writer.as_bytes(), FIVE_GIB);
    let dense = reader.open_dense_bitset(meta).expect("open 5 GiB dense");
    assert!(!dense.has_contiguous_chunks());
    assert_eq!(dense.chunk_count(), chunk_ids.len());
    assert!(dense.find_chunk(1).is_none());
    assert!(dense.find_chunk(18).is_none());
    assert!(dense.find_chunk(1024).is_some());

    // Advance across large empty chunk gaps and confirm exact hits.
    let mut cursor = dense.cursor();
    assert_eq!(cursor.advance(10_000), 3 << 12);
    assert_eq!(cursor.advance((17 << 12) + 500), (17 << 12) + 511);
    assert_eq!(cursor.advance(MAX_DOC_ID), MAX_DOC_ID);
    assert_eq!(cursor.freq(), ((MAX_DOC_ID & 4095) % 9) + 1);
    assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
    assert_eq!(cursor.error(), None);
}

#[test]
fn dense_bitset_simd_vs_scalar_parity_and_unaligned_slices() {
    let num_docs = if cfg!(miri) { 4096 } else { 8192 };
    let postings = build_density_postings(num_docs, 450, TfMode::Varying, 0xCAFE_BABE);
    let mut writer = PostingsSectionWriter::new();
    let meta = writer
        .write_term_dense_bitset(&postings, true)
        .expect("write dense");
    let raw = writer.finish();

    // Shift raw container by 1 byte to exercise unaligned byte-slice fallback.
    let mut padded = vec![0xEE_u8; raw.len() + 1];
    padded[1..].copy_from_slice(&raw);
    let unaligned_slice = &padded[1 + meta.posting_offset as usize..];

    let simd_reader = DenseBitsetReader::open_with_arch(
        &raw[meta.posting_offset as usize..],
        SimdCaps::detect().arch(),
    )
    .expect("simd reader");
    let scalar_reader =
        DenseBitsetReader::open_with_arch(&raw[meta.posting_offset as usize..], Arch::Scalar)
            .expect("scalar reader");
    let unaligned_reader =
        DenseBitsetReader::open_with_arch(unaligned_slice, SimdCaps::detect().arch())
            .expect("unaligned reader");

    let mut rng = SimRng::from_seed(0x1357_2468);
    // Test both 1024-aligned and arbitrary unaligned base_doc values.
    let mut bases = vec![0_u32, 1, 63, 64, 65, 513, 1023, 1024, 1025, 2047, 4095];
    if num_docs > 4096 {
        bases.extend([4096, 4097, 7167, 7500]);
    }
    bases.push(MAX_DOC_ID - 5);
    bases.push(MAX_DOC_ID);
    bases.push(u32::MAX);

    for base_doc in bases {
        let m_simd = simd_reader.window_mask_1024(base_doc);
        let m_scalar = scalar_reader.window_mask_1024(base_doc);
        let m_unaligned = unaligned_reader.window_mask_1024(base_doc);
        assert_eq!(m_simd, m_scalar, "mask parity at base_doc={base_doc}");
        assert_eq!(
            m_simd, m_unaligned,
            "unaligned slice parity at base_doc={base_doc}"
        );

        let mut live = [0_u64; SELECTION_MASK_WORDS];
        for slot in &mut live {
            *slot = rng.next_u64();
        }
        let mut and_simd = live;
        let mut and_scalar = live;
        let mut and_unaligned = live;
        assert_eq!(
            simd_reader.intersect_window_1024(base_doc, &mut and_simd),
            scalar_reader.intersect_window_1024(base_doc, &mut and_scalar)
        );
        assert_eq!(and_simd, and_scalar);
        let mut scalar_copy = live;
        assert_eq!(
            unaligned_reader.intersect_window_1024(base_doc, &mut and_unaligned),
            scalar_reader.intersect_window_1024(base_doc, &mut scalar_copy)
        );
        assert_eq!(and_unaligned, and_scalar);

        let mut or_simd = live;
        let mut or_scalar = live;
        assert_eq!(
            simd_reader.union_window_1024(base_doc, &mut or_simd),
            scalar_reader.union_window_1024(base_doc, &mut or_scalar)
        );
        assert_eq!(or_simd, or_scalar);

        let mut ext_mask_simd = [0_u64; SELECTION_MASK_WORDS];
        let mut ext_mask_scalar = [0_u64; SELECTION_MASK_WORDS];
        let mut ext_tfs_simd = [0_u32; DENSE_WINDOW_DOCS];
        let mut ext_tfs_scalar = [0_u32; DENSE_WINDOW_DOCS];
        let p_simd = simd_reader
            .extract_window_tfs_1024(base_doc, &live, &mut ext_mask_simd, &mut ext_tfs_simd)
            .expect("simd extract");
        let p_scalar = scalar_reader
            .extract_window_tfs_1024(base_doc, &live, &mut ext_mask_scalar, &mut ext_tfs_scalar)
            .expect("scalar extract");
        assert_eq!(p_simd, p_scalar);
        assert_eq!(ext_mask_simd, ext_mask_scalar);
        assert_eq!(ext_tfs_simd, ext_tfs_scalar);
    }
}

#[test]
fn dense_bitset_write_term_auto_threshold_selection() {
    let cfg = DenseBitsetConfig::default();
    let mut writer = PostingsSectionWriter::new();

    // Invalid input leaves buffer completely untouched.
    assert_eq!(
        writer.write_term_auto(&[], true, 4096, cfg),
        Err(PostingsError::EmptyPostings)
    );
    assert!(writer.is_empty());
    assert_eq!(
        writer.write_term_auto(&[PostingInput::new(0, 0, 1)], true, 4096, cfg),
        Err(PostingsError::InvalidFrequency { freq: 0 })
    );
    assert!(writer.is_empty());

    let sparse: Vec<PostingInput> = (0..511).map(|i| PostingInput::new(i, 1, 10)).collect();
    let dense: Vec<PostingInput> = (0..512).map(|i| PostingInput::new(i, 2, 10)).collect();
    let custom_cfg = DenseBitsetConfig::new()
        .with_chunk_min_docs(256)
        .with_min_doc_freq(256)
        .with_min_segment_density(0.2);

    let meta_sparse = writer
        .write_term_auto(&sparse, true, 4096, cfg)
        .expect("auto sparse");
    let meta_dense = writer
        .write_term_auto(&dense, true, 4096, cfg)
        .expect("auto dense");
    let meta_density_reject = writer
        .write_term_auto(&dense, true, 4096, custom_cfg)
        .expect("auto density reject");
    let meta_density_accept = writer
        .write_term_auto(&dense, true, 2048, custom_cfg)
        .expect("auto density accept");

    assert_eq!(meta_sparse.container_mode, CONTAINER_MODE_POSTINGS);
    assert_eq!(meta_dense.container_mode, CONTAINER_MODE_DENSE_BITSET);
    assert_eq!(meta_density_reject.container_mode, CONTAINER_MODE_POSTINGS);
    assert_eq!(
        meta_density_accept.container_mode,
        CONTAINER_MODE_DENSE_BITSET
    );

    let reader = PostingsSectionReader::new(writer.as_bytes());
    for (meta, expected) in [
        (meta_sparse, &sparse),
        (meta_dense, &dense),
        (meta_density_reject, &dense),
        (meta_density_accept, &dense),
    ] {
        let mut cursor = reader.open_term_cursor(meta).expect("open unified cursor");
        match meta.container_mode {
            CONTAINER_MODE_POSTINGS => assert!(matches!(cursor, TermPostingCursor::Postings(_))),
            CONTAINER_MODE_DENSE_BITSET => {
                assert!(matches!(cursor, TermPostingCursor::DenseBitset(_)));
            }
            _ => unreachable!(),
        }
        for p in expected {
            assert_eq!(cursor.next_doc(), p.doc_id);
            assert_eq!(cursor.freq(), p.freq);
        }
        assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
        assert_eq!(cursor.error(), None);
    }
}

#[test]
fn dense_bitset_qseg_v1_2_mixed_section2_round_trip() {
    let short_tail = build_density_postings(256, 200, TfMode::Varying, 0x101);
    let bp128_term = build_density_postings(4096, 100, TfMode::Varying, 0x202);
    let dense_scoreless = build_density_postings(4096, 500, TfMode::Scoreless, 0x303);
    let dense_all_set = build_density_postings(4096, 1000, TfMode::AllOnes, 0x404);
    let dense_varying = build_density_postings(4096, 650, TfMode::Varying, 0x505);

    let mut postings_writer = PostingsSectionWriter::new();
    let m_tail = postings_writer
        .write_term(&short_tail, true)
        .expect("vint tail");
    let m_bp = postings_writer
        .write_term(&bp128_term, true)
        .expect("bp128");
    let m_sc = postings_writer
        .write_term_dense_bitset(&dense_scoreless, false)
        .expect("dense scoreless");
    let m_all = postings_writer
        .write_term_dense_bitset(&dense_all_set, true)
        .expect("dense all_set");
    let m_var = postings_writer
        .write_term_dense_bitset(&dense_varying, true)
        .expect("dense varying");

    let ulid = SegmentUlid::from_bytes([0xCD; 16]);
    let mut seg_writer = QsegWriter::new(ulid, 4096).expect("qseg writer");
    seg_writer
        .add_section(SectionKind::Postings, postings_writer.finish())
        .expect("add SectionKind::Postings");
    let (bundle, summary) = seg_writer.into_bytes().expect("finish qseg");

    let qseg = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open qseg");
    let entry = qseg
        .section_entry(SectionKind::Postings)
        .expect("postings entry");
    assert_eq!(entry.offset % QSEG_SECTION_ALIGN as u64, 0);
    assert_eq!(entry.offset % POSTINGS_BLOCK_ALIGN as u64, 0);
    assert_eq!(
        qseg.verify_full_file_xxh3_128().expect("file hash"),
        summary.file_xxh3_128
    );

    let reader = PostingsSectionReader::from_qseg(&qseg).expect("reader from qseg");
    // Container-mode mismatch rejection preserved.
    assert_eq!(
        reader.open_cursor(m_var).unwrap_err(),
        PostingsError::UnsupportedContainerMode {
            mode: CONTAINER_MODE_DENSE_BITSET
        }
    );
    assert_eq!(
        reader.open_skip_list(m_var).unwrap_err(),
        PostingsError::UnsupportedContainerMode {
            mode: CONTAINER_MODE_DENSE_BITSET
        }
    );
    assert_eq!(
        reader.open_dense_bitset(m_bp).unwrap_err(),
        PostingsError::UnsupportedContainerMode {
            mode: CONTAINER_MODE_POSTINGS
        }
    );

    for (meta, expected, has_freqs) in [
        (m_tail, &short_tail, true),
        (m_bp, &bp128_term, true),
        (m_sc, &dense_scoreless, false),
        (m_all, &dense_all_set, true),
        (m_var, &dense_varying, true),
    ] {
        let mut cur = reader.open_term_cursor(meta).expect("open term cursor");
        for p in expected {
            assert_eq!(cur.next_doc(), p.doc_id);
            assert_eq!(cur.freq(), if has_freqs { p.freq } else { 1 });
        }
        assert_eq!(cur.next_doc(), NO_MORE_DOCS);
        assert_eq!(cur.error(), None);
    }
}

#[test]
fn dense_bitset_corruption_rejection() {
    let postings = build_density_postings(8192, 600, TfMode::Varying, 0xBAD0_C0DE);
    let mut writer = PostingsSectionWriter::new();
    let meta = writer
        .write_term_dense_bitset(&postings, true)
        .expect("write dense");
    let valid = writer.finish();
    let base = &valid[meta.posting_offset as usize..];
    let header = DenseBitsetHeader::decode_slice(base).expect("decode header");

    // 1. Bad magic.
    let mut bad = base.to_vec();
    bad[0] = b'X';
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 2. Unsupported version.
    let mut bad = base.to_vec();
    bad[4..6].copy_from_slice(&2_u16.to_le_bytes());
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 3. Bad header CRC32C.
    let mut bad = base.to_vec();
    bad[60] ^= 0xFF;
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 4. Unknown flags & non-zero reserved bytes.
    let mut bad = base.to_vec();
    bad[6] |= 0x80;
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());

    let mut bad = base.to_vec();
    bad[7] = 1;
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 5. Non-monotonic / duplicate chunk_id.
    let mut bad = base.to_vec();
    let first_cid = u32::from_le_bytes(bad[64..68].try_into().unwrap());
    let second_dir = 64 + DENSE_CHUNK_DIR_ENTRY_LEN;
    bad[second_dir..second_dir + 4].copy_from_slice(&first_cid.to_le_bytes());
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 6. Unaligned chunks_offset / bitset_rel_offset / tf_offset.
    let mut bad = base.to_vec();
    bad[32..40].copy_from_slice(&(header.chunks_offset + 8).to_le_bytes());
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());

    let mut bad = base.to_vec();
    bad[64 + 8..64 + 16].copy_from_slice(&8_u64.to_le_bytes());
    assert!(DenseBitsetReader::open(&bad).is_err());

    let mut bad = base.to_vec();
    bad[40..48].copy_from_slice(&(header.tf_offset + 8).to_le_bytes());
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());

    // 7. Truncated bitset & truncated tf stream (both raw truncation and CRC-patched inner truncation).
    let trunc_bitset = &base[..header.chunks_offset as usize + 128];
    assert!(DenseBitsetReader::open(trunc_bitset).is_err());

    let trunc_tf = &base[..base.len() - 4];
    assert!(DenseBitsetReader::open(trunc_tf).is_err());

    let mut crc_patched_tf_trunc = base[..header.tf_offset as usize + 16].to_vec();
    let new_total = crc_patched_tf_trunc.len() as u64;
    crc_patched_tf_trunc[48..56].copy_from_slice(&new_total.to_le_bytes());
    // Clear window_tf_offsets to [0, 0, 0, 0] so open() must either reject or extract/cursor catches it.
    let tf_start = header.tf_offset as usize;
    crc_patched_tf_trunc[tf_start..tf_start + 16].fill(0);
    patch_header_crc(&mut crc_patched_tf_trunc);
    if let Ok(r) = DenseBitsetReader::open(&crc_patched_tf_trunc) {
        let mut out_mask = [0_u64; SELECTION_MASK_WORDS];
        let mut out_tfs = [0_u32; DENSE_WINDOW_DOCS];
        assert!(
            r.extract_window_tfs_1024(
                0,
                &[u64::MAX; SELECTION_MASK_WORDS],
                &mut out_mask,
                &mut out_tfs
            )
            .is_err()
        );
        let mut c = r.cursor();
        assert_eq!(c.next_doc(), NO_MORE_DOCS);
        assert!(c.error().is_some());
    }

    // 8. TermPostingMeta mismatch rejected by PostingsSectionReader::open_dense_bitset.
    let section_reader = PostingsSectionReader::new(&valid);
    let mut bad_meta = meta;
    bad_meta.doc_freq += 1;
    assert!(section_reader.open_dense_bitset(bad_meta).is_err());

    let mut bad_meta = meta;
    bad_meta.skip_offset = 64;
    assert!(section_reader.open_dense_bitset(bad_meta).is_err());

    let mut bad_meta = meta;
    bad_meta.posting_offset += 1;
    assert!(section_reader.open_dense_bitset(bad_meta).is_err());

    // 9. ALL_SET chunk with invalid chunk_doc_count rejected.
    let all_set_postings: Vec<PostingInput> =
        (0..4096).map(|i| PostingInput::new(i, 1, 10)).collect();
    let mut all_w = PostingsSectionWriter::new();
    let all_m = all_w
        .write_term_dense_bitset(&all_set_postings, false)
        .expect("write all_set");
    let mut bad_all = all_w.finish()[all_m.posting_offset as usize..].to_vec();
    bad_all[64 + 4..64 + 6].copy_from_slice(&4095_u16.to_le_bytes());
    assert!(DenseBitsetReader::open(&bad_all).is_err());

    // 10. Invalid zero tf block inside a valid CRC header caught by extract & cursor.
    let mut zero_tf_postings = Vec::with_capacity(512);
    for i in 0..512 {
        zero_tf_postings.push(PostingInput::new(i, if i < 128 { 3 } else { 1 }, 5));
    }
    let mut zw = PostingsSectionWriter::new();
    let zm = zw
        .write_term_dense_bitset(&zero_tf_postings, true)
        .expect("write ztf");
    let mut zbytes = zw.finish()[zm.posting_offset as usize..].to_vec();
    let zhdr = DenseBitsetHeader::decode_slice(&zbytes).expect("decode zhdr");
    // Corrupt first full block's tag byte to invalid value 0x7F (> MAX_BIT_WIDTH and != 0x80).
    let z_tf_start = zhdr.tf_offset as usize + 16;
    zbytes[z_tf_start] = 0x7F;
    let zr = DenseBitsetReader::open(&zbytes).expect("open zbytes");
    let mut out_mask = [0_u64; SELECTION_MASK_WORDS];
    let mut out_tfs = [0_u32; DENSE_WINDOW_DOCS];
    assert!(
        zr.extract_window_tfs_1024(
            0,
            &[u64::MAX; SELECTION_MASK_WORDS],
            &mut out_mask,
            &mut out_tfs
        )
        .is_err()
    );
    let mut zcur = zr.cursor();
    let d = zcur.next_doc();
    assert_eq!(d, 0);
    let _ = zcur.freq();
    assert!(matches!(
        zcur.error(),
        Some(PostingsError::CorruptBlock { .. })
    ));

    // 11. Header doc_freq sum mismatch rejected.
    let mut bad = base.to_vec();
    bad[8..12].copy_from_slice(&(header.doc_freq - 1).to_le_bytes());
    patch_header_crc(&mut bad);
    assert!(DenseBitsetReader::open(&bad).is_err());
}

#[cfg(not(miri))]
#[test]
fn dense_bitset_stress_100k_parity() {
    let num_docs = 100_000_u32;
    for (density, tf_mode, seed) in [
        (250_u32, TfMode::Varying, 0x25_0000_u64),
        (500_u32, TfMode::AllOnes, 0x50_0000_u64),
    ] {
        let postings = build_density_postings(num_docs, density, tf_mode, seed);
        verify_dense_against_bp128(&postings, tf_mode.has_freqs(), num_docs, seed);
    }
}
