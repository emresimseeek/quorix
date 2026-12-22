//! Integration, corruption, continuation-atomicity, and large-payload tests for `quorix-storage::wal`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::io::{self, Cursor, Read};
use std::task::{Context, Poll, Waker};

use quorix_common::{PrimaryTerm, QuorixError, QuorixResult, QuorixRng, SeqNo, SimRng};
use quorix_storage::{
    AlignedBuf, AlignedBufPool, ContinuationKind, DEFAULT_WAL_SEGMENT_SIZE, EncodedWalFrame,
    FLAG_COMP, FLAG_CONT_END, FLAG_CONT_MID, FLAG_CONT_START, FLAG_NONE, RandomReadWrite,
    SOURCE_CODEC_RAW_UTF8, SyncMode, TruncationReason, WAL_BLOCK_SIZE, WAL_FRAME_HEADER_LEN,
    WAL_TRAILER_LEN, WalCodecError, WalFrameContext, WalFrameHeader, WalFrameLayout, WalFrameMeta,
    WalOpType, WalRecord, WalReplayError, WalReplayOptions, WalReplayReader, WalWriteCursor,
    decode_frame, encode_frame_to_vec, encode_records, replay_slices,
};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("MockWalFile futures always complete immediately"),
    }
}

struct MockWalFile {
    bytes: Vec<u8>,
}

impl RandomReadWrite for MockWalFile {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        mut buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        let start = offset as usize;
        if start >= self.bytes.len() {
            buf.clear();
            return (Ok(0), buf);
        }
        let available = self.bytes.len() - start;
        let to_read = len.min(available).min(buf.cap());
        buf.copy_from_slice(&self.bytes[start..start + to_read]);
        (Ok(to_read), buf)
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        let mut out = Vec::with_capacity(ops.len());
        for (offset, len, buf) in ops {
            out.push(self.read_at(offset, len, buf).await);
        }
        out
    }

    async fn write_at(
        &self,
        _offset: u64,
        buf: AlignedBuf,
        _sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        (
            Err(QuorixError::IllegalArgument {
                reason: "read-only mock WAL file".to_owned(),
            }),
            buf,
        )
    }

    async fn fsync(&self) -> QuorixResult<()> {
        Ok(())
    }

    async fn len(&self) -> QuorixResult<u64> {
        Ok(self.bytes.len() as u64)
    }
}

struct PartialReader<'a> {
    data: &'a [u8],
    pos: usize,
    chunk_size: usize,
}

impl<'a> PartialReader<'a> {
    fn new(data: &'a [u8], chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_size,
        }
    }
}

impl Read for PartialReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf
            .len()
            .min(self.chunk_size)
            .min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn assemble_segments(
    frames: &[EncodedWalFrame],
    segment_size: Option<usize>,
) -> BTreeMap<u64, Vec<u8>> {
    let mut segs: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for frame in frames {
        let wal_gen = frame.plan.ctx.wal_gen;
        let offset = frame.plan.ctx.frame_offset as usize;
        let end = offset + frame.bytes.len();
        let buf = segs.entry(wal_gen).or_default();
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[offset..end].copy_from_slice(&frame.bytes);
    }
    if let Some(target_len) = segment_size {
        for buf in segs.values_mut() {
            if buf.len() < target_len {
                buf.resize(target_len, 0);
            }
        }
    }
    segs
}

fn deterministic_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 8)) as u8))
        .collect()
}

fn assert_payload_roundtrip(payload_len: usize, seed: u8) {
    let shard = [0x42; 16];
    let payload = deterministic_bytes(payload_len, seed);
    let ctx = WalFrameContext {
        shard_uuid: shard,
        wal_gen: 3,
        frame_offset: (WAL_BLOCK_SIZE * 2) as u64,
    };
    let meta = WalFrameMeta {
        flags: FLAG_NONE,
        record_count: 1,
        lsn: 17,
        term: 4,
    };

    let expected_layout = WalFrameLayout::compute(payload_len).expect("layout");
    let frame = encode_frame_to_vec(ctx, meta, &payload).expect("encode");
    assert_eq!(frame.len(), expected_layout.frame_bytes);
    assert!(frame.len().is_multiple_of(WAL_BLOCK_SIZE));
    assert!(
        frame[expected_layout.padding_range()]
            .iter()
            .all(|&b| b == 0)
    );

    let decoded = decode_frame(&frame, ctx, true).expect("decode");
    assert_eq!(decoded.layout, expected_layout);
    assert_eq!(decoded.payload, payload.as_slice());
    assert_eq!(decoded.header.lsn, 17);
    assert_eq!(decoded.header.term, 4);
    assert_eq!(decoded.header.record_count, 1);
    assert_eq!(decoded.header.flags, FLAG_NONE);
}

#[test]
fn roundtrip_payloads_1b_4kib_64kib() {
    for (len, seed) in [(1usize, 0x11u8), (4 * 1024, 0x22), (64 * 1024, 0x33)] {
        assert_payload_roundtrip(len, seed);
    }
}

#[cfg(not(miri))]
#[test]
fn roundtrip_payload_1mib() {
    assert_payload_roundtrip(1024 * 1024, 0x44);
}

#[test]
fn continuation_chains_cross_wal_gen_all_three_replay_paths() {
    let shard = [0xAB; 16];
    let segment_size = (WAL_BLOCK_SIZE * 2) as u64; // 8 KiB segments force rapid rotation
    let mut cursor = WalWriteCursor::new(shard, 1, 1, segment_size)
        .expect("cursor")
        .with_max_frame_bytes(WAL_BLOCK_SIZE)
        .expect("max frame 4 KiB");

    let lead = WalRecord::index(
        SeqNo::new(0).expect("seq 0"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "lead",
        b"lead-doc".to_vec(),
    );
    // 2-frame chain: CONT_START -> CONT_END across gen 1 -> gen 2
    let two_frame_src = deterministic_bytes(5_000, 0x5A);
    let two_frame = WalRecord::create(
        SeqNo::new(1).expect("seq 1"),
        PrimaryTerm::INITIAL,
        1,
        Some("r1".to_owned()),
        "two-frame",
        two_frame_src,
    );
    // 4-frame chain: CONT_START -> CONT_MID -> CONT_MID -> CONT_END spanning gen 2 -> gen 3 -> gen 4
    let four_frame_src = deterministic_bytes(13_500, 0xC3);
    let four_frame = WalRecord::index(
        SeqNo::new(2).expect("seq 2"),
        PrimaryTerm::INITIAL,
        2,
        Some("r2".to_owned()),
        "four-frame",
        four_frame_src,
    );
    let tail = WalRecord::delete(
        SeqNo::new(3).expect("seq 3"),
        PrimaryTerm::INITIAL,
        3,
        None,
        "lead",
    );

    let mut all_frames = Vec::new();
    let f_lead = cursor
        .encode_records(1, std::slice::from_ref(&lead))
        .expect("lead");
    assert_eq!(f_lead.len(), 1);
    assert_eq!(f_lead[0].plan.ctx.wal_gen, 1);
    assert_eq!(f_lead[0].plan.ctx.frame_offset, 0);
    all_frames.extend(f_lead);

    let f_two = cursor
        .encode_records(1, std::slice::from_ref(&two_frame))
        .expect("two frame");
    assert_eq!(f_two.len(), 2);
    assert_eq!(f_two[0].plan.meta.flags, FLAG_CONT_START);
    assert_eq!(f_two[0].plan.ctx.wal_gen, 1);
    assert_eq!(f_two[1].plan.meta.flags, FLAG_CONT_END);
    assert_eq!(f_two[1].plan.ctx.wal_gen, 2);
    all_frames.extend(f_two);

    let f_four = cursor
        .encode_records(1, std::slice::from_ref(&four_frame))
        .expect("four frame");
    assert_eq!(f_four.len(), 4);
    assert_eq!(f_four[0].plan.meta.flags, FLAG_CONT_START);
    assert_eq!(f_four[1].plan.meta.flags, FLAG_CONT_MID);
    assert_eq!(f_four[2].plan.meta.flags, FLAG_CONT_MID);
    assert_eq!(f_four[3].plan.meta.flags, FLAG_CONT_END);
    assert_eq!(f_four[0].plan.ctx.wal_gen, 2);
    assert_eq!(f_four[1].plan.ctx.wal_gen, 3);
    assert_eq!(f_four[2].plan.ctx.wal_gen, 3);
    assert_eq!(f_four[3].plan.ctx.wal_gen, 4);
    all_frames.extend(f_four);

    let f_tail = cursor
        .encode_records(1, std::slice::from_ref(&tail))
        .expect("tail");
    assert_eq!(f_tail.len(), 1);
    assert_eq!(f_tail[0].plan.ctx.wal_gen, 4);
    all_frames.extend(f_tail);

    let segs = assemble_segments(&all_frames, Some(segment_size as usize));
    let expected_records = vec![lead, two_frame, four_frame, tail];

    // Path 1: replay_segment_slice
    let slice_res = replay_slices(shard, segs.iter().map(|(&g, bytes)| (g, bytes.as_slice())))
        .expect("slice replay");
    assert!(slice_res.is_clean());
    assert_eq!(slice_res.last_lsn, Some(8));
    assert_eq!(slice_res.last_term, Some(1));
    assert_eq!(slice_res.entries.len(), 4);
    assert_eq!(slice_res.entries[2].start_wal_gen, 2);
    assert_eq!(slice_res.entries[2].end_wal_gen, 4);
    assert_eq!(slice_res.entries[2].frame_count, 4);
    assert_eq!(slice_res.valid_tail_offset(1), Some(8192));
    assert_eq!(slice_res.valid_tail_offset(2), Some(8192));
    assert_eq!(slice_res.valid_tail_offset(3), Some(8192));
    assert_eq!(slice_res.valid_tail_offset(4), Some(8192));
    assert_eq!(slice_res.into_records(), expected_records);

    // Path 2: replay_segment_reader with 17-byte partial reads
    let mut reader = WalReplayReader::new(shard);
    for (&wal_gen, bytes) in &segs {
        let mut partial = PartialReader::new(bytes, 17);
        reader
            .replay_segment_reader(wal_gen, &mut partial)
            .expect("reader replay");
    }
    let reader_res = reader.finish();
    assert!(reader_res.is_clean());
    assert_eq!(reader_res.last_lsn, Some(8));
    assert_eq!(reader_res.into_records(), expected_records);

    // Path 3: replay_segment_file with AlignedBufPool
    let pool = AlignedBufPool::with_capacity(4);
    let mut file_reader = WalReplayReader::new(shard);
    for (&wal_gen, bytes) in &segs {
        let mock = MockWalFile {
            bytes: bytes.clone(),
        };
        block_on(file_reader.replay_segment_file(wal_gen, &mock, &pool)).expect("file replay");
    }
    let file_res = file_reader.finish();
    assert!(file_res.is_clean());
    assert_eq!(file_res.last_lsn, Some(8));
    assert_eq!(file_res.into_records(), expected_records);
    assert_eq!(pool.stats().checked_out, 0);
}

#[cfg(not(miri))]
#[test]
fn continuation_128mib_spans_three_64mib_wal_segments() {
    const MIB_128: usize = 128 * 1024 * 1024;
    let shard = [0xDE; 16];
    let mut cursor = WalWriteCursor::new(shard, 1, 1, DEFAULT_WAL_SEGMENT_SIZE).expect("cursor");

    let lead = WalRecord::index(
        SeqNo::new(0).expect("seq 0"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "lead-128",
        b"before-huge".to_vec(),
    );

    let mut huge_source = vec![0x61u8; MIB_128];
    huge_source[0] = b'{';
    huge_source[MIB_128 - 1] = b'}';
    for (idx, chunk) in huge_source.chunks_mut(1024 * 1024).enumerate() {
        chunk[16] = (idx as u8).wrapping_mul(13);
    }
    let huge = WalRecord {
        op_type: WalOpType::Index,
        seq_no: SeqNo::new(1).expect("seq 1"),
        primary_term: PrimaryTerm::INITIAL,
        version: 2,
        routing: Some("huge-route".to_owned()),
        id: "huge-128mib".to_owned(),
        source_codec: SOURCE_CODEC_RAW_UTF8,
        source: huge_source.into(),
    };

    let tail = WalRecord::mapping(
        SeqNo::new(2).expect("seq 2"),
        PrimaryTerm::INITIAL,
        3,
        br#"{"properties":{}}"#.to_vec(),
    );

    let payload_huge = encode_records(std::slice::from_ref(&huge)).expect("encode huge payload");
    let f_lead = cursor
        .encode_records(1, std::slice::from_ref(&lead))
        .expect("lead");
    let plans_huge = cursor
        .plan_payload_frames(1, 1, payload_huge.len())
        .expect("plan huge");
    assert_eq!(plans_huge.len(), 3);
    assert_eq!(plans_huge[0].meta.flags, FLAG_CONT_START);
    assert_eq!(plans_huge[0].ctx.wal_gen, 1);
    assert_eq!(plans_huge[0].ctx.frame_offset, WAL_BLOCK_SIZE as u64);
    assert_eq!(plans_huge[1].meta.flags, FLAG_CONT_MID);
    assert_eq!(plans_huge[1].ctx.wal_gen, 2);
    assert_eq!(plans_huge[1].ctx.frame_offset, 0);
    assert_eq!(plans_huge[2].meta.flags, FLAG_CONT_END);
    assert_eq!(plans_huge[2].ctx.wal_gen, 3);
    assert_eq!(plans_huge[2].ctx.frame_offset, 0);

    let f_tail = cursor
        .encode_records(1, std::slice::from_ref(&tail))
        .expect("tail");
    assert_eq!(f_tail[0].plan.ctx.wal_gen, 3);
    assert_eq!(
        f_tail[0].plan.ctx.frame_offset,
        plans_huge[2].layout.frame_bytes as u64
    );

    let mut seg1 = vec![0u8; DEFAULT_WAL_SEGMENT_SIZE as usize];
    seg1[..WAL_BLOCK_SIZE].copy_from_slice(&f_lead[0].bytes);
    plans_huge[0]
        .encode_into_slice(&mut seg1[WAL_BLOCK_SIZE..], &payload_huge)
        .expect("encode seg1");

    let mut seg2 = vec![0u8; DEFAULT_WAL_SEGMENT_SIZE as usize];
    plans_huge[1]
        .encode_into_slice(&mut seg2, &payload_huge)
        .expect("encode seg2");

    let seg3_huge_end = plans_huge[2].layout.frame_bytes;
    let mut seg3 = vec![0u8; seg3_huge_end + WAL_BLOCK_SIZE];
    plans_huge[2]
        .encode_into_slice(&mut seg3[..seg3_huge_end], &payload_huge)
        .expect("encode seg3 huge");
    seg3[seg3_huge_end..].copy_from_slice(&f_tail[0].bytes);

    let slice_res = replay_slices(
        shard,
        [
            (1, seg1.as_slice()),
            (2, seg2.as_slice()),
            (3, seg3.as_slice()),
        ],
    )
    .expect("slice replay 128 MiB");
    assert!(slice_res.is_clean());
    assert_eq!(slice_res.last_lsn, Some(5));
    assert_eq!(
        slice_res.valid_tail_offset(1),
        Some(DEFAULT_WAL_SEGMENT_SIZE)
    );
    assert_eq!(
        slice_res.valid_tail_offset(2),
        Some(DEFAULT_WAL_SEGMENT_SIZE)
    );
    assert_eq!(
        slice_res.valid_tail_offset(3),
        Some((seg3_huge_end + WAL_BLOCK_SIZE) as u64)
    );
    assert_eq!(slice_res.entries.len(), 3);
    assert_eq!(slice_res.entries[0].records[0], lead);
    assert_eq!(slice_res.entries[1].frame_count, 3);
    assert_eq!(slice_res.entries[1].records[0], huge);
    assert_eq!(slice_res.entries[2].records[0], tail);

    // Also verify streaming Read replay over Cursor.
    let mut stream_reader = WalReplayReader::new(shard);
    stream_reader
        .replay_segment_reader(1, &mut Cursor::new(seg1.as_slice()))
        .expect("reader seg1");
    stream_reader
        .replay_segment_reader(2, &mut Cursor::new(seg2.as_slice()))
        .expect("reader seg2");
    stream_reader
        .replay_segment_reader(3, &mut Cursor::new(seg3.as_slice()))
        .expect("reader seg3");
    let stream_res = stream_reader.finish();
    assert!(stream_res.is_clean());
    assert_eq!(stream_res.entries.len(), 3);
    assert_eq!(stream_res.entries[1].records[0], huge);
}

#[test]
fn deterministic_property_sweep_across_random_segments_and_continuations() {
    let mut rng = SimRng::from_seed(0x9E37_79B9_7F4A_7C15);
    let iterations = if cfg!(miri) { 6 } else { 40 };

    for iter in 0..iterations {
        let mut shard = [0u8; 16];
        rng.fill_bytes(&mut shard);
        let seg_blocks = (rng.next_u64() % 4) + 1; // 4 KiB..=16 KiB
        let segment_size = seg_blocks * WAL_BLOCK_SIZE as u64;
        let max_frame_blocks = (rng.next_u64() % seg_blocks) + 1;
        let max_frame_bytes = (max_frame_blocks as usize) * WAL_BLOCK_SIZE;

        let mut cursor = WalWriteCursor::new(shard, (iter as u64) + 1, 1, segment_size)
            .expect("cursor")
            .with_max_frame_bytes(max_frame_bytes)
            .expect("max frame");

        let mut expected = Vec::new();
        let mut all_frames = Vec::new();
        let mut term = 1u64;
        let batch_count = if cfg!(miri) { 4 } else { 10 };

        for b in 0..batch_count {
            if rng.next_u64().is_multiple_of(5) {
                term += 1;
            }
            let rec_count = ((rng.next_u64() % 3) + 1) as usize;
            let mut batch = Vec::with_capacity(rec_count);
            for r in 0..rec_count {
                let seq = SeqNo::new((b * 10 + r) as u64).expect("seq");
                let pt = PrimaryTerm::new(term);
                let src_len = match rng.next_u64() % 4 {
                    0 => 0,
                    1 => (rng.next_u64() % 128) as usize,
                    2 => (rng.next_u64() % 5_000) as usize,
                    _ => (rng.next_u64() % 12_000) as usize,
                };
                let src = deterministic_bytes(src_len, (rng.next_u64() & 0xFF) as u8);
                let routing = if (rng.next_u64() & 1) == 0 {
                    Some(format!("r-{iter}-{b}-{r}"))
                } else {
                    None
                };
                let rec = match rng.next_u64() % 5 {
                    0 => WalRecord::index(seq, pt, 1, routing, format!("id-{b}-{r}"), src),
                    1 => WalRecord::create(seq, pt, 1, routing, format!("id-{b}-{r}"), src),
                    2 => WalRecord::delete(seq, pt, 2, routing, format!("id-{b}-{r}")),
                    3 => WalRecord::no_op(seq, pt, 0),
                    _ => WalRecord::mapping(seq, pt, 1, src),
                };
                batch.push(rec);
            }
            expected.extend(batch.clone());
            let frames = cursor.encode_records(term, &batch).expect("encode batch");
            all_frames.extend(frames);
        }

        let segs = assemble_segments(&all_frames, Some(segment_size as usize));
        let res = replay_slices(shard, segs.iter().map(|(&g, bytes)| (g, bytes.as_slice())))
            .expect("replay");
        assert!(res.is_clean(), "iter {iter}: {:?}", res.truncation);
        assert_eq!(res.last_lsn, Some(cursor.next_lsn() - 1));
        assert_eq!(res.into_records(), expected, "iter {iter}");
    }
}

#[test]
fn corruption_every_header_byte_payload_padding_trailer_and_context() {
    let shard = [0x7F; 16];
    let ctx = WalFrameContext {
        shard_uuid: shard,
        wal_gen: 9,
        frame_offset: WAL_BLOCK_SIZE as u64,
    };
    let rec = WalRecord::index(
        SeqNo::new(10).expect("seq"),
        PrimaryTerm::new(2),
        5,
        Some("route".to_owned()),
        "doc-corrupt",
        deterministic_bytes(1024, 0x91),
    );
    let payload = encode_records(&[rec]).expect("encode payload");
    let meta = WalFrameMeta {
        flags: FLAG_NONE,
        record_count: 1,
        lsn: 42,
        term: 2,
    };
    let layout = WalFrameLayout::compute(payload.len()).expect("layout");
    let good_frame = encode_frame_to_vec(ctx, meta, &payload).expect("encode frame");

    // 1. Flip bits across every single header byte (0..40).
    for byte_idx in 0..WAL_FRAME_HEADER_LEN {
        let mut bad = good_frame.clone();
        bad[byte_idx] ^= 0x01;
        assert!(
            decode_frame(&bad, ctx, true).is_err(),
            "header corruption at byte {byte_idx} was not detected by decode_frame"
        );

        let replay_ctx_frame = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 0,
            },
            meta,
            &payload,
        )
        .expect("encode replay frame");
        let mut bad_replay = replay_ctx_frame;
        bad_replay[byte_idx] ^= 0x01;
        let res = replay_slices(shard, [(1, bad_replay.as_slice())]).expect("replay");
        assert_eq!(res.entries.len(), 0, "header byte {byte_idx}");
        assert_eq!(res.valid_tail_offset(1), Some(0), "header byte {byte_idx}");
        assert!(res.truncation.is_some(), "header byte {byte_idx}");
    }

    // 2. Flip sampled payload bytes (start, quarters, multi-block boundaries, last).
    let payload_samples = [
        0usize,
        1,
        payload.len() / 4,
        payload.len() / 2,
        (payload.len() * 3) / 4,
        payload.len() - 1,
    ];
    for rel in payload_samples {
        let mut bad = good_frame.clone();
        bad[WAL_FRAME_HEADER_LEN + rel] ^= 0x80;
        assert!(matches!(
            decode_frame(&bad, ctx, true),
            Err(WalCodecError::TrailerChecksumMismatch { .. })
        ));
    }

    // 3. Flip zero-padding bytes (start, middle, end).
    let pad = layout.padding_range();
    for idx in [pad.start, pad.start + pad.len() / 2, pad.end - 1] {
        let mut bad = good_frame.clone();
        bad[idx] ^= 0x01;
        assert_eq!(
            decode_frame(&bad, ctx, true),
            Err(WalCodecError::NonZeroPadding { offset: idx })
        );
    }

    // 4. Flip every single trailing checksum byte (frame_bytes - 8..frame_bytes).
    for idx in layout.trailer_range() {
        let mut bad = good_frame.clone();
        bad[idx] ^= 0x01;
        assert!(matches!(
            decode_frame(&bad, ctx, true),
            Err(WalCodecError::TrailerChecksumMismatch { .. })
        ));
    }

    // 5. Wrong wal_gen, every byte of shard_uuid, and wrong frame_offset.
    assert!(matches!(
        decode_frame(&good_frame, WalFrameContext { wal_gen: 10, ..ctx }, true),
        Err(WalCodecError::TrailerChecksumMismatch { .. })
    ));
    for uuid_idx in 0..16 {
        let mut bad_uuid = shard;
        bad_uuid[uuid_idx] ^= 0x01;
        assert!(
            matches!(
                decode_frame(
                    &good_frame,
                    WalFrameContext {
                        shard_uuid: bad_uuid,
                        ..ctx
                    },
                    true
                ),
                Err(WalCodecError::TrailerChecksumMismatch { .. })
            ),
            "shard_uuid byte {uuid_idx} not detected"
        );
    }
    assert!(matches!(
        decode_frame(
            &good_frame,
            WalFrameContext {
                frame_offset: 0,
                ..ctx
            },
            true
        ),
        Err(WalCodecError::TrailerChecksumMismatch { .. })
    ));
}

#[test]
fn recycled_prior_generation_segment_cannot_spoof_frames() {
    let shard = [0x24; 16];
    let old_gen_frame_0 = encode_frame_to_vec(
        WalFrameContext {
            shard_uuid: shard,
            wal_gen: 1,
            frame_offset: 0,
        },
        WalFrameMeta {
            flags: FLAG_NONE,
            record_count: 1,
            lsn: 1,
            term: 1,
        },
        &encode_records(&[WalRecord::no_op(
            SeqNo::new(0).expect("seq 0"),
            PrimaryTerm::INITIAL,
            1,
        )])
        .expect("encode"),
    )
    .expect("old 0");
    let old_gen_frame_1 = encode_frame_to_vec(
        WalFrameContext {
            shard_uuid: shard,
            wal_gen: 1,
            frame_offset: WAL_BLOCK_SIZE as u64,
        },
        WalFrameMeta {
            flags: FLAG_NONE,
            record_count: 1,
            lsn: 2,
            term: 1,
        },
        &encode_records(&[WalRecord::no_op(
            SeqNo::new(1).expect("seq 1"),
            PrimaryTerm::INITIAL,
            1,
        )])
        .expect("encode"),
    )
    .expect("old 1");
    let _ = old_gen_frame_0;

    let fresh_gen3_rec = WalRecord::index(
        SeqNo::new(10).expect("seq 10"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "fresh-gen3",
        b"{}".to_vec(),
    );
    let mut seg3 = encode_frame_to_vec(
        WalFrameContext {
            shard_uuid: shard,
            wal_gen: 3,
            frame_offset: 0,
        },
        WalFrameMeta {
            flags: FLAG_NONE,
            record_count: 1,
            lsn: 10,
            term: 1,
        },
        &encode_records(std::slice::from_ref(&fresh_gen3_rec)).expect("encode"),
    )
    .expect("gen3 frame");
    // Leftover gen-1 frame at offset 4096 after recycling.
    seg3.extend_from_slice(&old_gen_frame_1);

    // Case A: gen 3 is final segment -> surfaces truncation and recovers only fresh_gen3_rec.
    let res_final = replay_slices(shard, [(3, seg3.as_slice())]).expect("replay");
    assert_eq!(res_final.valid_tail_offset(3), Some(WAL_BLOCK_SIZE as u64));
    assert!(matches!(
        res_final.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::TrailerChecksumMismatch { .. })
    ));
    assert_eq!(res_final.into_records(), vec![fresh_gen3_rec.clone()]);

    // Case B: gen 4 follows cleanly after recycled gen 3 -> recovers both gen 3 and gen 4!
    let fresh_gen4_rec = WalRecord::index(
        SeqNo::new(11).expect("seq 11"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "fresh-gen4",
        b"{}".to_vec(),
    );
    let seg4 = encode_frame_to_vec(
        WalFrameContext {
            shard_uuid: shard,
            wal_gen: 4,
            frame_offset: 0,
        },
        WalFrameMeta {
            flags: FLAG_NONE,
            record_count: 1,
            lsn: 11,
            term: 1,
        },
        &encode_records(std::slice::from_ref(&fresh_gen4_rec)).expect("encode"),
    )
    .expect("gen4 frame");

    let res_continued =
        replay_slices(shard, [(3, seg3.as_slice()), (4, seg4.as_slice())]).expect("replay");
    assert!(res_continued.is_clean());
    assert_eq!(
        res_continued.valid_tail_offset(3),
        Some(WAL_BLOCK_SIZE as u64)
    );
    assert_eq!(
        res_continued.valid_tail_offset(4),
        Some(WAL_BLOCK_SIZE as u64)
    );
    assert!(matches!(
        res_continued.segments[0]
            .truncation
            .as_ref()
            .map(|t| &t.reason),
        Some(TruncationReason::TrailerChecksumMismatch { .. })
    ));
    assert_eq!(
        res_continued.into_records(),
        vec![fresh_gen3_rec, fresh_gen4_rec]
    );
}

#[test]
fn truncated_continuation_chains_yield_zero_partial_records_and_rollback_offsets() {
    let shard = [0x88; 16];
    let segment_size = (WAL_BLOCK_SIZE * 2) as u64;
    let mut cursor = WalWriteCursor::new(shard, 1, 1, segment_size)
        .expect("cursor")
        .with_max_frame_bytes(WAL_BLOCK_SIZE)
        .expect("max frame");

    let committed = WalRecord::index(
        SeqNo::new(0).expect("seq 0"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "committed",
        b"ok".to_vec(),
    );
    let big = WalRecord::index(
        SeqNo::new(1).expect("seq 1"),
        PrimaryTerm::INITIAL,
        1,
        None,
        "incomplete",
        deterministic_bytes(9_000, 0x19),
    );

    let f_ok = cursor
        .encode_records(1, std::slice::from_ref(&committed))
        .expect("committed frame");
    let f_big = cursor
        .encode_records(1, std::slice::from_ref(&big))
        .expect("big frames");
    assert_eq!(f_big.len(), 3); // CONT_START (gen 1 off 4096), CONT_MID (gen 2 off 0), CONT_END (gen 2 off 4096)

    // Case 1: CONT_START only followed by EOF.
    let mut start_only_eof = f_ok[0].bytes.clone();
    start_only_eof.extend_from_slice(&f_big[0].bytes);
    let res1 = replay_slices(shard, [(1, start_only_eof.as_slice())]).expect("replay");
    assert_eq!(res1.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    assert_eq!(res1.last_lsn, Some(1));
    assert_eq!(res1.discarded_continuation_frames, 1);
    assert!(matches!(
        res1.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::IncompleteContinuationChain {
            start_wal_gen: 1,
            start_offset: 4096,
            discarded_frames: 1,
        })
    ));
    assert_eq!(res1.into_records(), vec![committed.clone()]);

    // Case 2: CONT_START followed by ZeroTail.
    let mut start_only_zero = start_only_eof.clone();
    start_only_zero.resize(WAL_BLOCK_SIZE * 3, 0);
    let res2 = replay_slices(shard, [(1, start_only_zero.as_slice())]).expect("replay");
    assert_eq!(res2.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    assert_eq!(res2.discarded_continuation_frames, 1);
    assert_eq!(res2.into_records(), vec![committed.clone()]);

    // Case 3: Cross-wal_gen CONT_START (gen 1) -> CONT_MID (gen 2) + EOF (missing CONT_END).
    let seg1 = start_only_eof;
    let seg2_mid_only = f_big[1].bytes.clone();
    let res3 = replay_slices(shard, [(1, seg1.as_slice()), (2, seg2_mid_only.as_slice())])
        .expect("replay");
    assert_eq!(res3.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    assert_eq!(res3.valid_tail_offset(2), Some(0));
    assert_eq!(res3.last_lsn, Some(1));
    assert_eq!(res3.discarded_continuation_frames, 2);
    assert!(matches!(
        res3.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::IncompleteContinuationChain {
            start_wal_gen: 1,
            start_offset: 4096,
            discarded_frames: 2,
        })
    ));
    assert_eq!(res3.into_records(), vec![committed.clone()]);

    // Case 4: Cross-wal_gen CONT_START -> CONT_MID -> torn CONT_END (corrupted trailer).
    let mut seg2_torn_end = f_big[1].bytes.clone();
    let mut bad_end = f_big[2].bytes.clone();
    bad_end[WAL_BLOCK_SIZE - 1] ^= 0xFF;
    seg2_torn_end.extend_from_slice(&bad_end);
    let res4 = replay_slices(shard, [(1, seg1.as_slice()), (2, seg2_torn_end.as_slice())])
        .expect("replay");
    assert_eq!(res4.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    assert_eq!(res4.valid_tail_offset(2), Some(0));
    assert_eq!(res4.last_lsn, Some(1));
    assert_eq!(res4.discarded_continuation_frames, 2);
    assert!(matches!(
        res4.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::TrailerChecksumMismatch { .. })
    ));
    assert_eq!(res4.into_records(), vec![committed.clone()]);

    // Case 5: Mid-frame 512B sector torn write at offset 4096.
    let mut torn_512 = f_ok[0].bytes.clone();
    torn_512.extend_from_slice(&f_big[0].bytes[..512]);
    let res5 = replay_slices(shard, [(1, torn_512.as_slice())]).expect("replay");
    assert_eq!(res5.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    assert!(matches!(
        res5.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::TruncatedFrame {
            expected: 4096,
            available: 512,
        })
    ));
    assert_eq!(res5.into_records(), vec![committed]);
}

#[test]
fn invalid_transitions_lsn_term_flags_and_limits_are_rejected() {
    let shard = [0x99; 16];
    let make_frame =
        |wal_gen: u64, off: u64, flags: u16, rec_cnt: u32, lsn: u64, term: u64, payload: &[u8]| {
            encode_frame_to_vec(
                WalFrameContext {
                    shard_uuid: shard,
                    wal_gen,
                    frame_offset: off,
                },
                WalFrameMeta {
                    flags,
                    record_count: rec_cnt,
                    lsn,
                    term,
                },
                payload,
            )
            .expect("encode")
        };
    let noop_payload = encode_records(&[WalRecord::no_op(
        SeqNo::new(0).expect("seq 0"),
        PrimaryTerm::INITIAL,
        1,
    )])
    .expect("noop payload");

    // 1. Orphan CONT_MID
    let orphan_mid = make_frame(1, 0, FLAG_CONT_MID, 0, 1, 1, b"abc");
    let res = replay_slices(shard, [(1, orphan_mid.as_slice())]).expect("replay");
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::InvalidContinuationTransition {
            found: ContinuationKind::Mid,
            ..
        })
    ));

    // 2. Orphan CONT_END
    let orphan_end = make_frame(1, 0, FLAG_CONT_END, 0, 1, 1, b"abc");
    let res = replay_slices(shard, [(1, orphan_end.as_slice())]).expect("replay");
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::InvalidContinuationTransition {
            found: ContinuationKind::End,
            ..
        })
    ));

    // 3. CONT_START -> Standalone
    let mut start_standalone = make_frame(1, 0, FLAG_CONT_START, 1, 1, 1, b"abc");
    start_standalone.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_NONE,
        1,
        2,
        1,
        &noop_payload,
    ));
    let res = replay_slices(shard, [(1, start_standalone.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 0);
    assert_eq!(res.discarded_continuation_frames, 1);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::InvalidContinuationTransition {
            found: ContinuationKind::Standalone,
            ..
        })
    ));

    // 4. CONT_START -> CONT_START
    let mut start_start = make_frame(1, 0, FLAG_CONT_START, 1, 1, 1, b"abc");
    start_start.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_CONT_START,
        1,
        2,
        1,
        b"def",
    ));
    let res = replay_slices(shard, [(1, start_start.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 0);
    assert_eq!(res.discarded_continuation_frames, 1);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::InvalidContinuationTransition {
            found: ContinuationKind::Start,
            ..
        })
    ));

    // 5. Non-monotonic standalone LSN
    let mut dup_lsn = make_frame(1, 0, FLAG_NONE, 1, 5, 1, &noop_payload);
    dup_lsn.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_NONE,
        1,
        5,
        1,
        &noop_payload,
    ));
    let res = replay_slices(shard, [(1, dup_lsn.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 1);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::NonMonotonicLsn {
            previous: 5,
            found: 5,
        })
    ));

    // 6. LSN gap inside continuation chain
    let mut lsn_gap = make_frame(1, 0, FLAG_CONT_START, 1, 1, 1, b"a");
    lsn_gap.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_CONT_END,
        0,
        3,
        1,
        b"b",
    ));
    let res = replay_slices(shard, [(1, lsn_gap.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 0);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::NonMonotonicLsn {
            previous: 1,
            found: 3,
        })
    ));

    // 7. Standalone term regression
    let mut term_regress = make_frame(1, 0, FLAG_NONE, 1, 1, 3, &noop_payload);
    term_regress.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_NONE,
        1,
        2,
        2,
        &noop_payload,
    ));
    let res = replay_slices(shard, [(1, term_regress.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 1);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::NonMonotonicTerm {
            previous: 3,
            found: 2,
        })
    ));

    // 8. Mid-chain term change
    let mut term_change = make_frame(1, 0, FLAG_CONT_START, 1, 1, 2, b"a");
    term_change.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_CONT_END,
        0,
        2,
        3,
        b"b",
    ));
    let res = replay_slices(shard, [(1, term_change.as_slice())]).expect("replay");
    assert_eq!(res.entries.len(), 0);
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::NonMonotonicTerm {
            previous: 2,
            found: 3,
        })
    ));

    // 9. Non-zero record_count on CONT_MID / CONT_END
    let mut mid_count = make_frame(1, 0, FLAG_CONT_START, 1, 1, 1, b"a");
    mid_count.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_CONT_MID,
        1,
        2,
        1,
        b"b",
    ));
    let res = replay_slices(shard, [(1, mid_count.as_slice())]).expect("replay");
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::ContinuationRecordCountNonZero {
            kind: ContinuationKind::Mid,
            record_count: 1,
        })
    ));

    // 10. FLAG_COMP rejected cleanly
    let comp_frame = make_frame(1, 0, FLAG_COMP, 1, 1, 1, &noop_payload);
    let res = replay_slices(shard, [(1, comp_frame.as_slice())]).expect("replay");
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::UnsupportedCompression)
    ));

    // 11. max_continuation_bytes exceeded
    let mut too_big_cont = make_frame(1, 0, FLAG_CONT_START, 1, 1, 1, &[1u8; 64]);
    too_big_cont.extend_from_slice(&make_frame(
        1,
        WAL_BLOCK_SIZE as u64,
        FLAG_CONT_END,
        0,
        2,
        1,
        &[2u8; 64],
    ));
    let mut reader = WalReplayReader::with_options(
        shard,
        WalReplayOptions::default().with_max_continuation_bytes(100),
    );
    reader
        .replay_segment_slice(1, &too_big_cont)
        .expect("replay");
    let res = reader.finish();
    assert!(matches!(
        res.truncation.as_ref().map(|t| &t.reason),
        Some(TruncationReason::ContinuationPayloadLimitExceeded {
            accumulated: 128,
            max_bytes: 100,
        })
    ));

    // 12. Duplicate / non-ascending wal_gen rejected with WalReplayError
    let mut order_reader = WalReplayReader::new(shard);
    order_reader.replay_segment_slice(5, &[]).expect("gen 5");
    assert_eq!(
        order_reader.replay_segment_slice(4, &[]),
        Err(WalReplayError::NonAscendingWalGen {
            previous: 5,
            found: 4,
        })
    );

    // 13. Non-zero header pad (bytes 36..40) rejected by WalFrameHeader::from_bytes
    let mut bad_pad = make_frame(1, 0, FLAG_NONE, 1, 1, 1, &noop_payload);
    bad_pad[38] = 1;
    assert_eq!(
        WalFrameHeader::from_bytes(&bad_pad),
        Err(WalCodecError::NonZeroHeaderReserved {
            reserved: 0,
            pad: 1 << 16,
        })
    );

    // Keep WAL_TRAILER_LEN explicitly referenced for layout parity sanity check.
    assert_eq!(WAL_TRAILER_LEN, 8);
}
