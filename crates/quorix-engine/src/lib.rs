//! Single-node storage, shard lifecycle, replication, query coordination, and state-following
//! engine for Quorix, decoupled from HTTP request handlers via [`engine_hooks`].

#![deny(unsafe_code)]

pub mod active_shards;
pub mod allocation;
pub mod analysis_flat;
pub mod async_search_store;
pub mod cluster_health;
pub mod cluster_service;
pub mod cluster_settings;
pub mod cluster_view;
pub mod derived_overlay;
pub mod doc_checks;
pub mod durable_state;
pub mod engine;
pub mod engine_hooks;
pub mod engine_state;
pub mod exists_expand;
pub mod field_defaults;
pub mod field_query_checks;
pub mod field_rules;
pub mod flat_object_aggs;
pub mod index_date_math;
pub mod index_settings;
pub mod indices_ops;
pub mod join_field;
pub mod mapping_boost;
pub mod mapping_limits;
pub mod ml_runtime;
pub mod ml_state;
pub mod nested_split;
pub mod percolate_body;
pub mod plugin_index_settings;
pub mod range_strict;
pub mod recovery;
pub mod remote_cluster_runtime;
pub mod remote_write;
pub mod replication;
pub mod rollover_info;
pub mod routing_ops;
pub mod search_after_dates;
pub mod search_limits;
pub mod search_phase;
pub mod segment_sink;
pub mod setting_values;
pub mod sort_unmapped;
pub mod state_follow;
pub mod stats_counters;
pub mod stats_model;
pub mod template_checks;
pub mod terms_lookup_body;
pub mod terms_lookup_fetch;
pub mod user_scope;

pub use quorix_http_codec::{json_out, sax, xcontent};
pub use quorix_http_proto::{operation_permits, params, request_phases};

pub use engine::{
    BOOL_MAX_CLAUSE_COUNT_SETTING, ClusterSettings, CommitOutcome, DEFAULT_BOOL_MAX_CLAUSE_COUNT,
    DEFAULT_INDEXING_BUFFER_BYTES, DEFAULT_MAX_BUCKETS, DataStreamStats, DocSnapshot,
    EngineCountResult, EngineMetadataStore, EngineSearchResult, IndexStats, IndexSummary,
    MAX_BUCKETS_SETTING, NO_SEQ_NO_COVERAGE, NodePersistence, NodeStats, RefreshPolicy,
    RolloverOutcome, ShardWalBatch, SingleNodeEngine, SyncMetadataStore, UpdateRequest,
    WalBatchEntry, WalOp, WalOpKind, WriteActivity, WriteOptions, WriteOutcome, WriteResult,
    validate_index_name,
};
