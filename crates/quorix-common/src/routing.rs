//! Bit-exact OpenSearch 3.10.1 / Lucene `MurmurHash3_x86_32` shard routing.
//!
//! OpenSearch routes documents by hashing the UTF-16 little-endian representation of the
//! effective routing string with `MurmurHash3_x86_32` (seed `0`) and mapping via Java
//! `Math.floorMod(hash, routingNumShards) / routingFactor`.

use crate::error::{QuorixError, QuorixResult};
use crate::ids::ShardId;

const C1: u32 = 0xcc9e_2d51;
const C2: u32 = 0x1b87_3593;
const N1: u32 = 0xe654_6b64;

#[inline]
const fn mix_k1(k1: u32) -> u32 {
    k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2)
}

#[inline]
const fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// Computes Lucene `StringHelper.murmurhash3_x86_32` (Austin Appleby `MurmurHash3_x86_32`).
///
/// Returns the signed 32-bit integer result matching Java's `int` return type.
#[must_use]
pub fn murmurhash3_x86_32(data: &[u8], seed: u32) -> i32 {
    let mut h1 = seed;
    let (chunks, tail) = data.as_chunks::<4>();

    for &chunk in chunks {
        let k1 = u32::from_le_bytes(chunk);
        h1 ^= mix_k1(k1);
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(N1);
    }

    if !tail.is_empty() {
        let mut k1 = 0u32;
        if tail.len() >= 3 {
            k1 |= u32::from(tail[2]) << 16;
        }
        if tail.len() >= 2 {
            k1 |= u32::from(tail[1]) << 8;
        }
        k1 |= u32::from(tail[0]);
        h1 ^= mix_k1(k1);
    }

    h1 ^= data.len() as u32;
    fmix32(h1) as i32
}

/// Hppc/OpenSearch `BitMixer.mix64`.
#[inline]
#[must_use]
pub fn bit_mixer_mix64(mut z: i64) -> i64 {
    z = (z ^ ((z as u64) >> 32) as i64).wrapping_mul(0x4cd6_944c_5cc2_0b6d_u64 as i64);
    z = (z ^ ((z as u64) >> 29) as i64).wrapping_mul(0xfc12_c5b1_9d32_59e9_u64 as i64);
    z ^ ((z as u64) >> 32) as i64
}

/// Lucene `NumericUtils.doubleToSortableLong`.
#[inline]
#[must_use]
pub fn double_to_sortable_long(v: f64) -> i64 {
    let bits = v.to_bits() as i64;
    bits ^ ((bits >> 63) & i64::MAX)
}

/// Computes OpenSearch's `Murmur3HashFunction.hash(String)` with zero heap allocations.
///
/// Encodes `routing` as UTF-16 little-endian code units directly into 4-byte MurmurHash3 blocks
/// (with an optional 2-byte tail when the UTF-16 unit count is odd) and hashes with seed `0`.
#[must_use]
pub fn opensearch_routing_hash(routing: &str) -> i32 {
    let mut h1 = 0u32;
    let mut unit_count = 0u32;
    let mut units = routing.encode_utf16();

    while let Some(u0) = units.next() {
        if let Some(u1) = units.next() {
            unit_count = unit_count.wrapping_add(2);
            let k1 = u32::from(u0) | (u32::from(u1) << 16);
            h1 ^= mix_k1(k1);
            h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(N1);
        } else {
            unit_count = unit_count.wrapping_add(1);
            let k1 = u32::from(u0);
            h1 ^= mix_k1(k1);
            break;
        }
    }

    h1 ^= unit_count.wrapping_mul(2);
    fmix32(h1) as i32
}

fn validate_routing_params(routing_num_shards: u32, routing_factor: u32) -> QuorixResult<()> {
    if routing_num_shards == 0 || routing_num_shards > i32::MAX as u32 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "routing_num_shards ({routing_num_shards}) must be within 1..={}",
                i32::MAX
            ),
        });
    }
    if routing_factor == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "routing_factor must be greater than zero".to_owned(),
        });
    }
    if !routing_num_shards.is_multiple_of(routing_factor) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "routing_num_shards ({routing_num_shards}) must be a multiple of routing_factor ({routing_factor})"
            ),
        });
    }
    Ok(())
}

/// Computes the OpenSearch target [`ShardId`] for an effective routing key:
/// `Math.floorMod(Murmur3HashFunction.hash(routing), routing_num_shards) / routing_factor`.
pub fn calculate_shard_id(
    routing: &str,
    routing_num_shards: u32,
    routing_factor: u32,
) -> QuorixResult<ShardId> {
    validate_routing_params(routing_num_shards, routing_factor)?;
    let hash = opensearch_routing_hash(routing);
    let slot = hash.rem_euclid(routing_num_shards as i32) as u32;
    Ok(ShardId::new(slot / routing_factor))
}

/// Computes the OpenSearch target [`ShardId`] when `index.routing_partition_size` is configured:
/// `Math.floorMod(hash(routing) + floorMod(hash(id), routing_partition_size), routing_num_shards) / routing_factor`.
pub fn calculate_partitioned_shard_id(
    id: &str,
    routing: &str,
    routing_partition_size: u32,
    routing_num_shards: u32,
    routing_factor: u32,
) -> QuorixResult<ShardId> {
    validate_routing_params(routing_num_shards, routing_factor)?;
    let num_shards = routing_num_shards / routing_factor;
    if routing_partition_size == 0 || routing_partition_size > num_shards {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "routing_partition_size ({routing_partition_size}) must be within 1..={num_shards}"
            ),
        });
    }

    let base_hash = opensearch_routing_hash(routing);
    let partition_offset = if routing_partition_size > 1 {
        opensearch_routing_hash(id).rem_euclid(routing_partition_size as i32)
    } else {
        0
    };
    let combined_hash = base_hash.wrapping_add(partition_offset);
    let slot = combined_hash.rem_euclid(routing_num_shards as i32) as u32;
    Ok(ShardId::new(slot / routing_factor))
}

/// How an index maps routing values to shards: the routing slots and the partition size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardMath {
    /// Routing slots of the index (`index.number_of_routing_shards`).
    pub routing_num_shards: u32,
    /// Slots that belong to one shard.
    pub routing_factor: u32,
    /// `index.routing_partition_size` (1 when the index is not partitioned).
    pub partition_size: u32,
}

impl ShardMath {
    fn shard_of_hash(self, hash: i32) -> u32 {
        let slots = self.routing_num_shards.clamp(1, i32::MAX as u32);
        hash.rem_euclid(slots as i32) as u32 / self.routing_factor.max(1)
    }

    /// The shard that holds the document `id` written with `routing` (the id itself when there
    /// is no routing).
    #[must_use]
    pub fn doc_shard(self, id: &str, routing: Option<&str>) -> u32 {
        let offset = if self.partition_size > 1 {
            opensearch_routing_hash(id).rem_euclid(self.partition_size.min(i32::MAX as u32) as i32)
        } else {
            0
        };
        let hash = opensearch_routing_hash(routing.unwrap_or(id)).wrapping_add(offset);
        self.shard_of_hash(hash)
    }

    /// The shards that a search with `routing` looks at.
    #[must_use]
    pub fn search_shards(self, routing: &str) -> Vec<u32> {
        let base = opensearch_routing_hash(routing);
        let mut shards: Vec<u32> = (0..self.partition_size.max(1))
            .map(|offset| self.shard_of_hash(base.wrapping_add(offset as i32)))
            .collect();
        shards.sort_unstable();
        shards.dedup();
        shards
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn reference_utf16le_murmur3(s: &str) -> i32 {
        let mut utf16le = Vec::with_capacity(s.len() * 2);
        for unit in s.encode_utf16() {
            utf16le.extend_from_slice(&unit.to_le_bytes());
        }
        murmurhash3_x86_32(&utf16le, 0)
    }

    fn reference_floor_mod_shard(hash: i32, routing_num_shards: u32, routing_factor: u32) -> u32 {
        let n = i64::from(routing_num_shards);
        let h = i64::from(hash);
        let m = ((h % n) + n) % n;
        (m as u32) / routing_factor
    }

    #[test]
    fn smhasher_official_verification_test() {
        let key: [u8; 256] = std::array::from_fn(|i| i as u8);
        let mut hashes = [0u8; 1024];
        for i in 0..256usize {
            let h = murmurhash3_x86_32(&key[..i], (256 - i) as u32) as u32;
            hashes[i * 4..(i + 1) * 4].copy_from_slice(&h.to_le_bytes());
        }
        let final_hash = murmurhash3_x86_32(&hashes, 0) as u32;
        assert_eq!(final_hash, 0xB0F5_7EE3);
    }

    #[test]
    fn pinned_opensearch_utf16le_vectors() {
        let vectors = [
            ("", 0i32, 0u32, 0u32),
            ("a", 1_867_108_634, 4, 10),
            ("abc", 1_118_836_419, 4, 3),
            ("hello", -675_079_799, 1, 9),
            ("test", 1_351_191_292, 2, 12),
            ("1", -126_235_597, 3, 3),
            ("Istanbul", -1_470_041_617, 3, 15),
            ("İstanbul", -520_114_535, 0, 9),
            ("ılgaz", 743_404_495, 0, 15),
            ("şğöüç", 1_110_678_310, 0, 6),
            ("東京", 588_546_683, 3, 11),
            ("مرحبا", 404_150_548, 3, 4),
            ("🚀", -797_450_196, 4, 12),
            ("👨‍👩‍👧‍👦", -1_742_619_910, 0, 10),
        ];

        for (key, expected_hash, expected_shard_5, expected_shard_16) in vectors {
            let h = opensearch_routing_hash(key);
            assert_eq!(h, expected_hash, "hash mismatch for {key:?}");
            assert_eq!(
                h,
                reference_utf16le_murmur3(key),
                "ref mismatch for {key:?}"
            );
            assert_eq!(
                calculate_shard_id(key, 5, 1).expect("5 shards").as_u32(),
                expected_shard_5,
                "5-shard mismatch for {key:?}"
            );
            assert_eq!(
                calculate_shard_id(key, 16, 1).expect("16 shards").as_u32(),
                expected_shard_16,
                "16-shard mismatch for {key:?}"
            );
        }
    }

    #[test]
    fn golden_1200_plus_keys_parity_across_shard_topologies() {
        let mut keys: Vec<String> = vec![
            "".to_owned(),
            "a".to_owned(),
            "ab".to_owned(),
            "abc".to_owned(),
            "abcd".to_owned(),
            "abcde".to_owned(),
            "Istanbul".to_owned(),
            "İstanbul".to_owned(),
            "ılgaz".to_owned(),
            "ŞĞÜÖÇİı".to_owned(),
            "çalışma-öğrenci-güneş".to_owned(),
            "東京-大阪-京都".to_owned(),
            "日本語テスト".to_owned(),
            "한국어테스트".to_owned(),
            "مرحبا-بالعالم".to_owned(),
            "שלום-עולם".to_owned(),
            "e\u{0301}".to_owned(),
            "🚀".to_owned(),
            "🔥🚀✨".to_owned(),
            "👨‍👩‍👧‍👦".to_owned(),
            "🇹🇷".to_owned(),
            "🏳️‍🌈".to_owned(),
            "doc/with/slashes%2Fencoded".to_owned(),
            "_leading_underscore_id".to_owned(),
        ];

        // Generate 1,250+ diverse ASCII, numeric, UUID-like, Turkish, CJK, RTL, and emoji keys.
        for i in 0..300 {
            keys.push(format!("{i}"));
            keys.push(format!("doc-{i:06}-ascii"));
            keys.push(format!("00000000-0000-4000-8000-{i:012x}"));
        }
        for i in 0..120 {
            keys.push(format!("şğüöçıİ-{i}-müşteri"));
            keys.push(format!("ユーザー-{i}-東京"));
            keys.push(format!("مستند-{i}-العربية"));
            keys.push(format!("tenant-{i}-🚀-👨‍👩‍👧‍👦"));
        }

        assert!(
            keys.len() >= 1200,
            "expected 1000+ keys, got {}",
            keys.len()
        );

        let topologies: &[(u32, u32)] = &[
            (1, 1),
            (3, 1),
            (5, 1),
            (16, 1),
            (64, 1),
            (16, 4),
            (64, 8),
            (1024, 64),
            (15, 3),
        ];

        for key in &keys {
            let streaming_hash = opensearch_routing_hash(key);
            let ref_hash = reference_utf16le_murmur3(key);
            assert_eq!(
                streaming_hash, ref_hash,
                "UTF-16LE hash mismatch on {key:?}"
            );

            for &(routing_num_shards, routing_factor) in topologies {
                let actual = calculate_shard_id(key, routing_num_shards, routing_factor)
                    .expect("valid topology")
                    .as_u32();
                let expected =
                    reference_floor_mod_shard(ref_hash, routing_num_shards, routing_factor);
                assert_eq!(
                    actual, expected,
                    "shard mismatch for {key:?} on ({routing_num_shards}, {routing_factor})"
                );
                assert!(actual < routing_num_shards / routing_factor);
            }
        }
    }

    #[test]
    fn partitioned_routing_and_edge_validation() {
        // Partition size 1 must match calculate_shard_id identically.
        for key in ["doc-1", "doc-2", "🚀", "İstanbul", "東京"] {
            assert_eq!(
                calculate_partitioned_shard_id(key, "tenant-a", 1, 16, 1).expect("p1"),
                calculate_shard_id("tenant-a", 16, 1).expect("std")
            );
        }

        // Partition size 3 across 12 shards restricts all documents for one routing key to <= 3 shards
        // and matches exact OpenSearch formula.
        let mut seen_shards = BTreeSet::new();
        for i in 0..200 {
            let doc_id = format!("order-{i}-🚀");
            let shard =
                calculate_partitioned_shard_id(&doc_id, "hot-tenant", 3, 24, 2).expect("p3");
            assert!(shard.as_u32() < 12);
            seen_shards.insert(shard.as_u32());

            let expected_hash = opensearch_routing_hash("hot-tenant")
                .wrapping_add(opensearch_routing_hash(&doc_id).rem_euclid(3));
            let expected_shard = reference_floor_mod_shard(expected_hash, 24, 2);
            assert_eq!(shard.as_u32(), expected_shard);
        }
        assert!(seen_shards.len() <= 3 && !seen_shards.is_empty());

        // FloorMod edge cases on i32::MIN (mirrors Java Math.floorMod(Integer.MIN_VALUE, n))
        for n in [1i32, 3, 5, 16, 64, i32::MAX] {
            let rust_mod = i32::MIN.rem_euclid(n);
            assert!((0..n).contains(&rust_mod));
            let ref_mod =
                (((i64::from(i32::MIN) % i64::from(n)) + i64::from(n)) % i64::from(n)) as i32;
            assert_eq!(rust_mod, ref_mod);
        }

        // Invalid routing parameters
        assert!(calculate_shard_id("k", 0, 1).is_err());
        assert!(calculate_shard_id("k", (i32::MAX as u32) + 1, 1).is_err());
        assert!(calculate_shard_id("k", 5, 0).is_err());
        assert!(calculate_shard_id("k", 5, 2).is_err());
        assert!(calculate_partitioned_shard_id("id", "k", 0, 6, 1).is_err());
        assert!(calculate_partitioned_shard_id("id", "k", 4, 6, 2).is_err()); // 4 > 6/2=3
    }

    #[test]
    fn shard_math_places_every_document_in_a_searched_shard() {
        let math = ShardMath {
            routing_num_shards: 1024,
            routing_factor: 341,
            partition_size: 2,
        };
        for id in ["a", "b", "doc-7", "x y"] {
            let shard = math.doc_shard(id, Some("route"));
            assert!(math.search_shards("route").contains(&shard));
        }
        let plain = ShardMath {
            partition_size: 1,
            ..math
        };
        assert_eq!(plain.search_shards("route").len(), 1);
        assert_eq!(
            plain.doc_shard("a", Some("route")),
            plain.doc_shard("b", Some("route"))
        );
    }
}
