//! `foyer` S3-FIFO hybrid RAM + optional NVMe disk-spill caching layer.
//!
//! Provides:
//! - [`QuorixHybridCache`]: generic `foyer::HybridCache` wrapper with S3-FIFO eviction and
//!   [`CacheStats`].
//! - [`SegmentFilterCache`]: segment-scoped `roaring::RoaringBitmap` filter cache with bounded
//!   [`FrequencyAdmission`] and immediate segment-drop invalidation.
//! - [`ShardRequestCache`]: shard-level `size=0` aggregation/count request cache with `commit_gen`
//!   embedding and per-index/global epoch invalidation for `POST /{index}/_cache/clear`.

#![deny(unsafe_code)]

pub mod admission;
pub mod filter_cache;
pub mod hybrid;
pub mod request_cache;

pub use admission::{
    AdmissionConfig, DEFAULT_MIN_HITS_TO_ADMIT, DEFAULT_SKETCH_ROWS, DEFAULT_SKETCH_WIDTH,
    FrequencyAdmission,
};
pub use filter_cache::{
    FILTER_CACHE_KEY_ENCODED_LEN, FilterCacheConfig, FilterCacheKey, SegmentFilterCache,
    decode_roaring_bitmap, encode_roaring_bitmap,
};
pub use hybrid::{
    CacheStats, DEFAULT_CACHE_SHARDS, DEFAULT_DISK_CACHE_BYTES, QuorixHybridCache,
    QuorixHybridCacheConfig,
};
pub use request_cache::{
    CacheClearTarget, REQUEST_CACHE_KEY_ENCODED_LEN, RequestCacheConfig, RequestCacheKey,
    ShardRequestCache, hash_index_name,
};
