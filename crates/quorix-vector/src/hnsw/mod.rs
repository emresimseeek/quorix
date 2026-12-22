//! Zero-copy `in_memory` HNSW graph builder, lock-free searcher, and async FP32 rescorer
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

pub mod config;
pub mod filtered;
pub mod graph;
pub mod rescore;
pub mod store;

pub use config::{
    HnswBuildLimiter, HnswBuildPermit, HnswConfig, HnswQuantization, HnswSearchParams,
};
pub use filtered::{
    DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD, DEFAULT_MAX_EF_INFLATION, DEFAULT_MAX_RADIAL_RESULTS,
    FilterExecutionMode, FilteredPlanStrategy, FilteredSearchParams, FilteredSearchStats,
    RadialConstraint, inflate_ef_search_for_deletes,
};
pub use graph::{HnswGraph, HnswIndex};
pub use rescore::{AsyncFp32Rescorer, RescoreStats};
pub use store::{HnswPreparedQuery, HnswVectorStore};
