//! Integration and property tests for `SIMD-BP128` postings, `VINT_TAIL`, Pareto impact
//! frontiers, overflow-proof 2-level BMW skip-lists, and `.qseg` Section 2.

#![deny(unsafe_code)]

use quorix_common::{QuorixRng, SegmentUlid, SimRng};
use quorix_index::{
    BLOCK_LEN, Bp128Codec, Impact, ImpactFrontier, L1_SUPERBLOCK_BLOCKS, L1_SUPERBLOCK_DOCS,
    MAX_DOC_ID, MAX_ENCODED_BYTES, NO_MORE_DOCS, POSTINGS_BLOCK_ALIGN, PostingInput,
    PostingsSectionReader, PostingsSectionWriter, QSEG_SECTION_ALIGN, QsegReader, QsegWriter,
    SectionKind, TermPostingMeta, encoded_bytes,
};
use quorix_storage::MmapSlice;

const FIVE_GIB: u64 = 5_368_709_120; // 5 * 1024^3

fn build_mixed_postings(count: usize, seed: u64, has_freqs: bool) -> Vec<PostingInput> {
    let mut rng = SimRng::from_seed(seed);
    let mut out = Vec::with_capacity(count);
    let mut doc = if seed.is_multiple_of(2) { 0_u32 } else { 3_u32 };

    for idx in 0..count {
        let block_idx = idx / BLOCK_LEN;
        let step = if idx == 0 {
            0
        } else {
            match block_idx % 5 {
                0 => 1,
                1 => (rng.next_u32() % 4) + 1,
                2 => (rng.next_u32() % 64) + 1,
                3 => (rng.next_u32() % 2048) + 1,
                _ => (rng.next_u32() % 16) + 1,
            }
        };
        if idx > 0 {
            let remaining = (count - 1 - idx) as u32;
            let max_allowed = MAX_DOC_ID - remaining - doc;
            doc += step.min(max_allowed.max(1));
        }

        let freq = if !has_freqs || block_idx.is_multiple_of(2) {
            1
        } else if idx % BLOCK_LEN == 7 && block_idx % 7 == 3 {
            // Exercise high bit widths (including bw = 32 on raw tf).
            u32::MAX
        } else if block_idx % 3 == 1 {
            (rng.next_u32() % 15) + 1
        } else {
            (rng.next_u32() % 4096) + 1
        };
        let norm = (rng.next_u32() % 256) as u8;
        out.push(PostingInput::new(doc, freq, norm));
    }

    out
}

fn verify_term_round_trip(
    reader: &PostingsSectionReader<'_>,
    meta: TermPostingMeta,
    expected: &[PostingInput],
) {
    assert_eq!(meta.doc_freq as usize, expected.len());
    let expected_ttf: u64 = expected
        .iter()
        .map(|p| u64::from(if meta.has_freqs { p.freq } else { 1 }))
        .sum();
    assert_eq!(meta.total_term_freq, expected_ttf);
    assert_eq!(meta.has_skip_list(), expected.len() >= BLOCK_LEN);
    assert_eq!(meta.total_block_count(), expected.len().div_ceil(BLOCK_LEN));

    if meta.has_skip_list() {
        assert_eq!(meta.posting_offset % POSTINGS_BLOCK_ALIGN as u64, 0);
    }

    // 1. Sequential next_doc() scan.
    let mut seq = reader.open_cursor(meta).expect("open seq cursor");
    assert_eq!(seq.doc(), NO_MORE_DOCS);
    assert_eq!(seq.freq(), 0);
    for p in expected {
        assert_eq!(seq.next_doc(), p.doc_id);
        assert_eq!(seq.doc(), p.doc_id);
        assert_eq!(seq.freq(), if meta.has_freqs { p.freq } else { 1 });
    }
    assert_eq!(seq.next_doc(), NO_MORE_DOCS);
    assert_eq!(seq.doc(), NO_MORE_DOCS);
    assert_eq!(seq.freq(), 0);
    assert_eq!(seq.next_doc(), NO_MORE_DOCS);
    assert_eq!(seq.error(), None);

    // 2. Pure bulk decode_current_block() loop.
    let mut bulk = reader.open_cursor(meta).expect("open bulk cursor");
    let mut doc_out = [0_u32; BLOCK_LEN];
    let mut tf_out = [0_u32; BLOCK_LEN];
    let mut seen = 0usize;
    loop {
        let n = bulk.decode_current_block(&mut doc_out, &mut tf_out);
        if n == 0 {
            break;
        }
        assert!(n <= BLOCK_LEN);
        for i in 0..n {
            let p = expected[seen + i];
            assert_eq!(doc_out[i], p.doc_id);
            assert_eq!(tf_out[i], if meta.has_freqs { p.freq } else { 1 });
        }
        seen += n;
    }
    assert_eq!(seen, expected.len());
    assert_eq!(bulk.error(), None);

    // 3. advance_shallow + bulk decode_current_block directly into caller buffers.
    let mut shallow_bulk = reader.open_cursor(meta).expect("open shallow bulk cursor");
    let mut sb_seen = 0usize;
    let mut target = 0_u32;
    loop {
        let up_to = shallow_bulk.advance_shallow(target);
        if up_to == NO_MORE_DOCS {
            break;
        }
        let n = shallow_bulk.decode_current_block(&mut doc_out, &mut tf_out);
        assert!(n > 0);
        for i in 0..n {
            let p = expected[sb_seen + i];
            assert_eq!(doc_out[i], p.doc_id);
            assert_eq!(tf_out[i], if meta.has_freqs { p.freq } else { 1 });
        }
        assert_eq!(doc_out[n - 1], up_to);
        sb_seen += n;
        target = up_to + 1;
    }
    assert_eq!(sb_seen, expected.len());
    assert_eq!(shallow_bulk.error(), None);
}

fn verify_impacts_strict_pareto_and_dominate(
    impacts: &[Impact],
    block: &[PostingInput],
    has_freqs: bool,
) {
    assert!(!impacts.is_empty(), "non-empty block must have impacts");
    assert!(impacts.len() <= 256);
    for pair in impacts.windows(2) {
        assert!(
            pair[0].freq < pair[1].freq,
            "freq must be strictly ascending"
        );
        assert!(
            pair[0].norm < pair[1].norm,
            "norm must be strictly ascending"
        );
    }
    for p in block {
        let eff_tf = if has_freqs { p.freq } else { 1 };
        let dominated = impacts
            .iter()
            .any(|imp| imp.freq >= eff_tf && imp.norm <= p.norm);
        assert!(
            dominated,
            "posting (doc={}, tf={}, norm={}) not dominated by {:?}",
            p.doc_id, eff_tf, p.norm, impacts
        );
    }
}

#[test]
fn bp128_codec_exhaustive_bit_widths_0_to_32() {
    let codec = Bp128Codec::new();
    let scalar = Bp128Codec::scalar();
    let mut rng = SimRng::from_seed(0x0102_0304_0506_0708);
    let mut buf = [0_u8; MAX_ENCODED_BYTES];

    for bw in 0..=32_u8 {
        let mask = if bw == 0 {
            0
        } else if bw == 32 {
            u32::MAX
        } else {
            (1_u32 << bw) - 1
        };
        let mut vals = [0_u32; BLOCK_LEN];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = rng.next_u32() & mask;
            if bw > 0 && i == bw as usize {
                *slot |= 1_u32 << (bw - 1);
            }
        }
        let (packed_bw, written) = codec.pack_raw(&vals, &mut buf).expect("pack");
        assert_eq!(packed_bw, bw);
        assert_eq!(written, encoded_bytes(bw));

        let mut dec = [0_u32; BLOCK_LEN];
        let mut dec_scalar = [0_u32; BLOCK_LEN];
        assert_eq!(
            codec.unpack_raw(packed_bw, &buf[..written], &mut dec),
            Ok(written)
        );
        assert_eq!(
            scalar.unpack_raw(packed_bw, &buf[..written], &mut dec_scalar),
            Ok(written)
        );
        assert_eq!(dec, vals);
        assert_eq!(dec_scalar, vals);
    }
}

#[test]
fn round_trip_lengths_mixed_blocks_and_vint_tail_miri_subset() {
    let lengths = [1usize, 2, 127, 128, 129, 255, 256, 4095, 4096, 4097, 4200];
    let mut writer = PostingsSectionWriter::new();
    let mut cases = Vec::new();

    for (idx, &len) in lengths.iter().enumerate() {
        let has_freqs = idx % 3 != 2;
        let postings = build_mixed_postings(len, 0xBEEF_0000 + idx as u64 * 17, has_freqs);
        let meta = writer.write_term(&postings, has_freqs).expect("write term");
        cases.push((meta, postings));
    }

    // Explicitly verify 0-byte all_tf_one payload shrinks encoded size vs variable tf.
    let all_ones: Vec<PostingInput> = (0..512)
        .map(|i| PostingInput::new(i as u32 * 3, 1, (i % 64) as u8))
        .collect();
    let variable: Vec<PostingInput> = (0..512)
        .map(|i| PostingInput::new(i as u32 * 3, (i as u32 % 120) + 1, (i % 64) as u8))
        .collect();
    let mut w_one = PostingsSectionWriter::new();
    let m_one = w_one.write_term(&all_ones, true).expect("all_tf_one");
    let mut w_var = PostingsSectionWriter::new();
    let m_var = w_var.write_term(&variable, true).expect("variable tf");
    assert!(w_one.len() < w_var.len());

    let reader = PostingsSectionReader::new(writer.as_bytes());
    for (meta, postings) in &cases {
        verify_term_round_trip(&reader, *meta, postings);
    }

    let r_one = PostingsSectionReader::new(w_one.as_bytes());
    verify_term_round_trip(&r_one, m_one, &all_ones);
    let r_var = PostingsSectionReader::new(w_var.as_bytes());
    verify_term_round_trip(&r_var, m_var, &variable);
}

#[cfg(not(miri))]
#[test]
fn round_trip_stress_10k_and_500k_postings() {
    for (count, seed) in [(10_000usize, 0x10_0001_u64), (500_000usize, 0x50_0002_u64)] {
        let postings = build_mixed_postings(count, seed, true);
        let mut writer = PostingsSectionWriter::new();
        let meta = writer.write_term(&postings, true).expect("write stress");
        let reader = PostingsSectionReader::new(writer.as_bytes());

        let skip = reader.open_skip_list(meta).expect("open skip");
        assert_eq!(skip.total_blocks(), count.div_ceil(BLOCK_LEN));
        assert_eq!(skip.l1_entries().len(), count.div_ceil(L1_SUPERBLOCK_DOCS));
        assert_eq!(skip.decoded_l0_superblock_count(), 0);

        verify_term_round_trip(&reader, meta, &postings);

        // Spot-check random skip jumps across all superblocks.
        let mut rng = SimRng::from_seed(seed ^ 0xDEAD_BEEF);
        let mut cursor = reader.open_cursor(meta).expect("cursor");
        let mut linear_idx = 0usize;
        for _ in 0..512 {
            let jump = (rng.next_u32() as usize % (count / 128).max(1)) + 1;
            linear_idx = (linear_idx + jump).min(count - 1);
            let target = postings[linear_idx].doc_id;
            assert_eq!(cursor.advance(target), target);
            assert_eq!(cursor.freq(), postings[linear_idx].freq);
            if linear_idx == count - 1 {
                break;
            }
        }
        assert_eq!(cursor.error(), None);
    }
}

#[test]
fn simulated_5gib_virtual_offset_multi_superblock_no_overflow() {
    let counts: &[usize] = if cfg!(miri) {
        &[4_200]
    } else {
        &[4_200, 10_000]
    };

    for &count in counts {
        let postings = build_mixed_postings(count, 0x5F00_0000 + count as u64, true);
        let mut writer = PostingsSectionWriter::with_virtual_base_offset(FIVE_GIB);
        let meta = writer.write_term(&postings, true).expect("write at 5 GiB");

        assert!(meta.posting_offset >= FIVE_GIB);
        assert!(meta.skip_offset > meta.posting_offset);
        assert_eq!(meta.posting_offset % POSTINGS_BLOCK_ALIGN as u64, 0);

        let reader = PostingsSectionReader::with_virtual_base_offset(writer.as_bytes(), FIVE_GIB);
        let mut skip = reader.open_skip_list(meta).expect("open 5 GiB skip list");
        let expected_l1 = count.div_ceil(L1_SUPERBLOCK_DOCS);
        assert_eq!(skip.l1_entries().len(), expected_l1);
        assert!(expected_l1 >= 2);

        for l1_idx in 0..expected_l1 {
            let posting_base_offset = skip.l1_entries()[l1_idx].posting_base_offset;
            assert!(
                posting_base_offset >= FIVE_GIB,
                "L1[{l1_idx}] base offset fell below 5 GiB"
            );
            let l0_entries = skip.l0_entries_for_superblock(l1_idx).expect("decode L0");
            assert!(l0_entries.len() <= L1_SUPERBLOCK_BLOCKS);
            for l0 in l0_entries {
                assert!(
                    l0.rel_block_offset < 1024 * 1024,
                    "unexpectedly huge relative offset {}",
                    l0.rel_block_offset
                );
                let abs = posting_base_offset
                    .checked_add(u64::from(l0.rel_block_offset))
                    .expect("no u64 overflow");
                assert!(abs >= FIVE_GIB);
                assert!(abs < meta.skip_offset);
            }
        }

        verify_term_round_trip(&reader, meta, &postings);

        // Exercise advance jumping across superblock boundaries above 5 GiB.
        let mut cursor = reader.open_cursor(meta).expect("cursor at 5 GiB");
        for idx in [0usize, 127, 128, 4095, 4096, count - 1] {
            let expected_doc = postings[idx].doc_id;
            assert_eq!(cursor.advance(expected_doc), expected_doc);
            assert_eq!(cursor.freq(), postings[idx].freq);
        }
        assert_eq!(cursor.advance(postings[count - 1].doc_id + 1), NO_MORE_DOCS);
        assert_eq!(cursor.error(), None);
    }
}

#[test]
fn exhaustive_advance_and_advance_shallow_parity_and_pareto_dominance() {
    let lengths = [1usize, 127, 128, 129, 4095, 4096, 4097, 4200];

    for (case_idx, &len) in lengths.iter().enumerate() {
        let has_freqs = case_idx != 3;
        let postings = build_mixed_postings(len, 0xFACE_0000 + case_idx as u64, has_freqs);
        let mut writer = PostingsSectionWriter::new();
        let meta = writer.write_term(&postings, has_freqs).expect("write");
        let reader = PostingsSectionReader::new(writer.as_bytes());

        // A. Pure L1 coarse sweep (zero L0 decode) and pure L0 shallow sweep (zero block decode).
        if meta.has_skip_list() {
            let skip = reader.open_skip_list(meta).expect("open skip");
            for (sb_idx, sb_chunk) in postings.chunks(L1_SUPERBLOCK_DOCS).enumerate() {
                let first_doc = sb_chunk[0].doc_id;
                let last_doc = sb_chunk[sb_chunk.len() - 1].doc_id;
                let sb_win = skip.superblock_window_for(first_doc).expect("sb window");
                assert_eq!(sb_win.superblock_index, sb_idx);
                assert_eq!(sb_win.up_to, last_doc);
                verify_impacts_strict_pareto_and_dominate(sb_win.impacts, sb_chunk, has_freqs);
            }
            assert_eq!(skip.decoded_l0_superblock_count(), 0);
        }

        let mut shallow_cursor = reader.open_cursor(meta).expect("open shallow cursor");
        let baseline_decodes = shallow_cursor.decoded_block_count();
        if meta.has_skip_list() {
            assert_eq!(baseline_decodes, 0);
        }
        // Check initial impacts before first advance_shallow.
        assert!(!shallow_cursor.impacts().is_empty());

        for block in postings.chunks(BLOCK_LEN) {
            let first = block[0].doc_id;
            let mid = block[block.len() / 2].doc_id;
            let last = block[block.len() - 1].doc_id;
            for probe in [first, mid, last] {
                assert_eq!(shallow_cursor.advance_shallow(probe), last);
                verify_impacts_strict_pareto_and_dominate(
                    shallow_cursor.impacts(),
                    block,
                    has_freqs,
                );
                assert_eq!(
                    shallow_cursor.decoded_block_count(),
                    baseline_decodes,
                    "advance_shallow must never decode posting blocks"
                );
            }
        }
        let max_doc = postings[len - 1].doc_id;
        assert_eq!(shallow_cursor.advance_shallow(max_doc + 1), NO_MORE_DOCS);
        assert!(shallow_cursor.impacts().is_empty());
        assert_eq!(shallow_cursor.advance_shallow(NO_MORE_DOCS), NO_MORE_DOCS);
        assert_eq!(shallow_cursor.decoded_block_count(), baseline_decodes);

        // B. Randomized stride advance(target) parity against linear scan (exact hits, misses,
        // duplicates, 0, max_doc, max_doc + 1, NO_MORE_DOCS).
        let mut rng = SimRng::from_seed(0x9999_8888_7777_0000 + case_idx as u64);
        let mut targets = vec![0_u32];
        let mut cursor_pos = 0_u32;
        while cursor_pos <= max_doc {
            let stride = match rng.next_u32() % 5 {
                0 => 0, // duplicate target tests idempotency
                1 => 1,
                2 => (rng.next_u32() % 13) + 1,
                3 => (rng.next_u32() % 200) + 1,
                _ => {
                    let hit_idx = rng.next_u32() as usize % len;
                    let hit_doc = postings[hit_idx].doc_id;
                    if hit_doc >= cursor_pos {
                        hit_doc - cursor_pos
                    } else {
                        1
                    }
                }
            };
            let Some(next) = cursor_pos.checked_add(stride) else {
                break;
            };
            targets.push(next);
            if next > max_doc {
                break;
            }
            if stride == 0 {
                cursor_pos = cursor_pos.saturating_add(1);
            } else {
                cursor_pos = next;
            }
        }
        targets.push(max_doc);
        targets.push(max_doc + 1);
        targets.push(NO_MORE_DOCS);

        let mut adv_cursor = reader.open_cursor(meta).expect("open advance cursor");
        let mut lin_idx = 0usize;
        let mut lin_doc = NO_MORE_DOCS;
        for target in targets {
            // Linear reference: forward-only >= target.
            if lin_doc != NO_MORE_DOCS && target <= lin_doc {
                // Keep lin_doc unchanged.
            } else if target == NO_MORE_DOCS {
                lin_doc = NO_MORE_DOCS;
                lin_idx = len;
            } else {
                while lin_idx < len && postings[lin_idx].doc_id < target {
                    lin_idx += 1;
                }
                lin_doc = if lin_idx < len {
                    postings[lin_idx].doc_id
                } else {
                    NO_MORE_DOCS
                };
            }

            let got_doc = adv_cursor.advance(target);
            assert_eq!(got_doc, lin_doc, "len={len} target={target}");
            if lin_doc != NO_MORE_DOCS {
                let expected_tf = if has_freqs { postings[lin_idx].freq } else { 1 };
                assert_eq!(adv_cursor.freq(), expected_tf);
            } else {
                assert_eq!(adv_cursor.freq(), 0);
            }
        }
        assert_eq!(adv_cursor.error(), None);

        // C. advance(target) followed by decode_current_block() continuation.
        let mid_idx = len / 2;
        let mid_target = postings[mid_idx].doc_id;
        let mut mixed_cursor = reader.open_cursor(meta).expect("open mixed cursor");
        assert_eq!(mixed_cursor.advance(mid_target), mid_target);
        let block_start = (mid_idx / BLOCK_LEN) * BLOCK_LEN;
        let mut doc_out = [0_u32; BLOCK_LEN];
        let mut tf_out = [0_u32; BLOCK_LEN];
        let mut pos = block_start;
        loop {
            let n = mixed_cursor.decode_current_block(&mut doc_out, &mut tf_out);
            if n == 0 {
                break;
            }
            for i in 0..n {
                assert_eq!(doc_out[i], postings[pos + i].doc_id);
                assert_eq!(
                    tf_out[i],
                    if has_freqs { postings[pos + i].freq } else { 1 }
                );
            }
            pos += n;
        }
        assert_eq!(pos, len);
        assert_eq!(mixed_cursor.error(), None);
    }
}

#[test]
fn qseg_section_2_full_bundle_round_trip() {
    let short_tail = build_mixed_postings(37, 0x1111, true);
    let exact_one_block = build_mixed_postings(128, 0x2222, true);
    let multi_superblock = build_mixed_postings(4_097, 0x3333, true);
    let no_freqs = build_mixed_postings(513, 0x4444, false);

    let mut postings_writer = PostingsSectionWriter::new();
    let meta_short = postings_writer
        .write_term(&short_tail, true)
        .expect("short tail");
    let meta_exact = postings_writer
        .write_term(&exact_one_block, true)
        .expect("exact 128");
    let meta_multi = postings_writer
        .write_term(&multi_superblock, true)
        .expect("multi 4097");
    let meta_nofreq = postings_writer
        .write_term(&no_freqs, false)
        .expect("no freqs");

    let ulid = SegmentUlid::from_bytes([0xAB; 16]);
    let mut seg_writer = QsegWriter::new(ulid, 50_000).expect("qseg writer");
    seg_writer
        .add_section(SectionKind::Postings, postings_writer.finish())
        .expect("add SectionKind::Postings");
    let (bundle_bytes, summary) = seg_writer.into_bytes().expect("serialize qseg");

    let qseg = QsegReader::open_slice(MmapSlice::from_bytes(bundle_bytes)).expect("open qseg");
    let entry = qseg
        .section_entry(SectionKind::Postings)
        .expect("postings entry");
    assert_eq!(entry.offset % QSEG_SECTION_ALIGN as u64, 0);
    assert_eq!(entry.offset % POSTINGS_BLOCK_ALIGN as u64, 0);
    let verified = qseg
        .verify_section(SectionKind::Postings)
        .expect("verify postings xxh3");
    assert_eq!(verified.len() as u64, entry.len);
    assert_eq!(
        qseg.verify_full_file_xxh3_128().expect("verify file hash"),
        summary.file_xxh3_128
    );

    let reader = PostingsSectionReader::from_qseg(&qseg).expect("postings reader from qseg");
    for (meta, expected) in [
        (meta_short, &short_tail),
        (meta_exact, &exact_one_block),
        (meta_multi, &multi_superblock),
        (meta_nofreq, &no_freqs),
    ] {
        verify_term_round_trip(&reader, meta, expected);
    }

    // Verify superblock pruning & advance on the multi-superblock term inside .qseg.
    let mut cursor = reader.open_cursor(meta_multi).expect("multi cursor");
    let (sb0_up_to, sb0_impacts) = cursor.superblock_impacts(0).expect("sb0");
    assert_eq!(sb0_up_to, multi_superblock[L1_SUPERBLOCK_DOCS - 1].doc_id);
    verify_impacts_strict_pareto_and_dominate(
        sb0_impacts,
        &multi_superblock[..L1_SUPERBLOCK_DOCS],
        true,
    );
    let target_last = multi_superblock[4_096].doc_id;
    assert_eq!(cursor.advance(target_last), target_last);
    assert_eq!(cursor.freq(), multi_superblock[4_096].freq);
    assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
    assert_eq!(cursor.error(), None);

    // Ensure ImpactFrontier type re-export works cleanly from crate root.
    let mut check = ImpactFrontier::new();
    check.push(3, 10);
    assert!(check.dominates(2, 12));
}
