//! `_reindex`, `_update_by_query`, and `_delete_by_query` with auto-slicing, live
//! `_rethrottle` rate limiting, conflict handling, `TaskRegistry` async tracking, and
//! SSRF-safe remote HTTP/1.1 scroll reindexing.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero hot-path JSON DOM allocations.

pub mod dto;
pub mod engine;
pub mod remote;
pub mod slice;
pub mod throttle;

pub use dto::{
    ACTION_DELETE_BY_QUERY, ACTION_REINDEX, ACTION_UPDATE_BY_QUERY, ByQueryExecutionResult,
    ByQueryFailure, ByQueryFailureCause, ByQueryResponse, ByQueryRetries, ByQueryScanBatch,
    ByQuerySourceDoc, ByQueryWriteOp, ByQueryWriteOutcome, ConflictsPolicy,
    DEFAULT_SCROLL_KEEP_ALIVE, DEFAULT_SCROLL_SIZE, DeleteByQueryRequest, OpType, ReindexDest,
    ReindexRequest, ReindexSource, RemoteSourceConfig, SliceExecutionSummary, SliceRef, SlicesSpec,
    TaskSubmittedResponse, UpdateByQueryRequest,
};
pub use engine::{ByQueryIndexBackend, ByQueryService, DocTransformFn};
pub use remote::{
    DEFAULT_REMOTE_CONNECT_TIMEOUT_MS, DEFAULT_REMOTE_SOCKET_TIMEOUT_MS, HttpRemoteReindexClient,
    ParsedRemoteEndpoint, RemoteReindexClient, RemoteScrollPage, RemoteWhitelist,
};
pub use slice::{DEFAULT_MAX_AUTO_SLICES, doc_in_slice, plan_slices, resolve_slice_count};
pub use throttle::{
    MAX_THROTTLE_WAIT_TIME, RethrottleRegistry, RethrottleResponse, ThrottleHandle, UNLIMITED_RPS,
    normalize_rps, wait_cancelled,
};
