//! DiskANN / Vamana graph builder, compact in-RAM quantized codes, and shard-level global
//! best-first beam scheduler via batched `O_DIRECT` `read_batch`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

pub mod beam;
pub mod builder;
pub mod codes;
pub mod filtered;

pub use beam::{
    BeamSearchHit, BeamSearchParams, BeamSearchStats, DiskAnnSegment, GlobalBeamScheduler,
};
pub use builder::{
    DEFAULT_DISKANN_BEAM_WIDTH, DEFAULT_VAMANA_ALPHA, DEFAULT_VAMANA_CHUNK_SIZE,
    DEFAULT_VAMANA_MAX_DEGREE, DEFAULT_VAMANA_SEARCH_LIST_SIZE, MAX_DISKANN_BEAM_WIDTH,
    MIN_DISKANN_BEAM_WIDTH, VamanaConfig, VamanaGraph, build_diskann_artifacts, build_vamana,
    build_vamana_chunked, select_medoid, write_diskann_segment,
};
pub use codes::{DiskAnnPreparedQuery, DiskAnnRamCodes, default_block_size_for_dim};
pub use filtered::{
    DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION, DEFAULT_RAM_RABITQ_MAX_MATCHES,
    DEFAULT_RAM_RABITQ_MAX_SELECTIVITY, DEFAULT_RESCORE_MIN_CANDIDATES, DEFAULT_RESCORE_OVERSAMPLE,
    FilteredDiskAnnParams, FilteredDiskAnnStats, OnDiskFilterPath, compute_adaptive_beam_params,
    search_on_disk_filtered,
};
