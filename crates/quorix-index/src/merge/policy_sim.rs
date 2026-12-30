//! Deterministic model of background merging: flushes arrive, the policy is asked until it has
//! nothing left, every chosen merge is applied. Bytes are counted, nothing is timed.

use quorix_common::SegmentUlid;

use super::policy::{SegmentMergeInfo, TieredMergePolicy};

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

struct Shard {
    policy: TieredMergePolicy,
    segments: Vec<SegmentMergeInfo>,
    next: u64,
    flushed: u64,
    rewritten: u64,
}

impl Shard {
    fn new(max_merged_bytes: u64) -> Self {
        Self {
            policy: TieredMergePolicy::background_with_max_merged_bytes(max_merged_bytes),
            segments: Vec::new(),
            next: 0,
            flushed: 0,
            rewritten: 0,
        }
    }

    /// Adds a segment without asking the policy.
    fn add(&mut self, size_bytes: u64, doc_count: u32) {
        self.next += 1;
        let mut bytes = [0u8; 16];
        bytes[8..].copy_from_slice(&self.next.to_be_bytes());
        self.segments.push(SegmentMergeInfo {
            segment_ulid: SegmentUlid::from_bytes(bytes),
            size_bytes,
            doc_count,
            deleted_count: 0,
        });
    }

    fn flush(&mut self, size_bytes: u64, doc_count: u32) {
        self.flushed += size_bytes;
        self.add(size_bytes, doc_count);
        while let Some(chosen) = self.policy.find_background_merge(&self.segments).unwrap() {
            let (mut size, mut docs) = (0, 0);
            self.segments.retain(|s| {
                let taken = chosen.segments.contains(&s.segment_ulid);
                if taken {
                    size += s.estimated_live_bytes();
                    docs += s.live_doc_count();
                }
                !taken
            });
            self.rewritten += size;
            if docs > 0 {
                self.add(size, docs);
            }
        }
    }

    /// Marks `count` documents deleted, each live document being as likely as any other.
    fn delete(&mut self, count: u32, rng: &mut Rng) {
        for _ in 0..count {
            let live = self
                .segments
                .iter()
                .map(|s| u64::from(s.live_doc_count()))
                .sum();
            let mut pick = rng.below(live);
            for s in &mut self.segments {
                if pick < u64::from(s.live_doc_count()) {
                    s.deleted_count += 1;
                    break;
                }
                pick -= u64::from(s.live_doc_count());
            }
        }
    }
}

#[test]
fn a_bulk_load_rewrites_less_than_it_writes() {
    for cap in [256 * MIB, 1024 * MIB] {
        for seed in 1..=5 {
            let mut rng = Rng(seed);
            let mut shard = Shard::new(cap);
            while shard.flushed < 2_600 * MIB {
                let size = 25 * MIB + rng.below(35 * MIB);
                shard.flush(size, (size / KIB) as u32);
            }
            assert!(
                shard.rewritten < shard.flushed * 3 / 4,
                "cap {cap}, seed {seed}: {} of {} bytes rewritten",
                shard.rewritten,
                shard.flushed
            );
        }
    }
}

#[test]
fn small_flushes_do_not_rewrite_segments_near_the_size_cap() {
    let mut shard = Shard::new(256 * MIB);
    // A loaded shard: two segments close to the cap and some much smaller ones.
    for size in [
        238 * MIB,
        217 * MIB,
        11 * MIB,
        8 * MIB,
        5 * MIB,
        3 * MIB,
        2 * MIB,
        MIB,
        MIB / 2,
    ] {
        shard.add(size, (size / KIB) as u32);
    }
    for _ in 0..200 {
        shard.flush(100 * KIB, 100);
    }
    assert!(
        shard.rewritten < 200 * MIB,
        "{} MiB rewritten for 20 MiB of flushes",
        shard.rewritten / MIB
    );
}

/// The load of issue #199: a large segment in each of three shards, then batches of 10 updated
/// documents of 10 KiB, each followed by a refresh.
#[test]
fn small_updates_do_not_drag_large_segments_into_merges() {
    for seed in 1..=5 {
        let mut rng = Rng(seed);
        let mut shards: Vec<Shard> = (0..3).map(|_| Shard::new(256 * MIB)).collect();
        for shard in &mut shards {
            shard.add(1_666 * 10 * KIB, 1_666);
        }
        for _ in 0..50 {
            let mut per_shard = [0u32; 3];
            for _ in 0..10 {
                per_shard[rng.below(3) as usize] += 1;
            }
            for (shard, &n) in shards.iter_mut().zip(&per_shard) {
                if n > 0 {
                    shard.delete(n, &mut rng);
                    shard.flush(u64::from(n) * 10 * KIB, n);
                }
            }
        }
        let written: u64 = shards.iter().map(|s| s.flushed).sum();
        let rewritten: u64 = shards.iter().map(|s| s.rewritten).sum();
        assert!(
            rewritten < written * 3,
            "seed {seed}: {rewritten} bytes rewritten for {written} written"
        );
    }
}
