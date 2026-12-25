//! Value checks for OpenSearch index settings.
//!
//! Every known setting whose value OpenSearch parses is listed in [`TABLE`]. Callers run these
//! checks only on incoming requests (create, update, template); stored settings are never
//! rejected when an index is opened or cluster state is replayed.

use quorix_common::{CausedBy, QuorixError, QuorixResult};

/// How OpenSearch parses and validates the value of an index setting.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Kind {
    Bool,
    Int {
        min: Option<i32>,
        max: Option<i32>,
    },
    Long {
        min: i64,
    },
    Double {
        min: f64,
        max: Option<f64>,
    },
    Time {
        /// Minimum in nanoseconds; `-1` means a bare `-1` sentinel is accepted.
        min_nanos: i128,
        min_label: &'static str,
    },
    Bytes {
        min: i64,
        min_label: &'static str,
    },
    OneOf {
        allowed: &'static [&'static str],
        style: EnumStyle,
    },
    AutoExpandReplicas,
    WaitForActiveShards,
    CompoundFormat,
    SoftDeletesEnabled,
    VersionCreated,
    CodecCompressionLevel,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum EnumStyle {
    Codec,
    ShardCheckOnStartup,
    SlowLogLevel,
    TranslogDurability,
    MergePolicy,
    MergeOnFlushPolicy,
    ReplicationType,
    AllocationEnable,
    RebalanceEnable,
    ConcurrentSearchMode,
    PathType,
    StoreLocality,
    StoreFactory,
    FsLock,
    StoreType,
    RecoveryType,
    CompositeStoreType,
    SortOrder,
    SortMode,
    SortMissing,
}

const TIME_NEG1: Kind = Kind::Time {
    min_nanos: -1,
    min_label: "-1",
};
const TIME_ZERO: Kind = Kind::Time {
    min_nanos: 0,
    min_label: "0",
};
const TIME_ZERO_M: Kind = Kind::Time {
    min_nanos: 0,
    min_label: "0m",
};
const TIME_1MS: Kind = Kind::Time {
    min_nanos: 1_000_000,
    min_label: "1ms",
};
const TIME_100MS: Kind = Kind::Time {
    min_nanos: 100_000_000,
    min_label: "100ms",
};
const TIME_1S: Kind = Kind::Time {
    min_nanos: 1_000_000_000,
    min_label: "1s",
};

const BYTES_NEG1: Kind = Kind::Bytes {
    min: -1,
    min_label: "-1b",
};
const BYTES_0: Kind = Kind::Bytes {
    min: 0,
    min_label: "0b",
};
const BYTES_1: Kind = Kind::Bytes {
    min: 1,
    min_label: "1b",
};
const BYTES_56: Kind = Kind::Bytes {
    min: 56,
    min_label: "56b",
};
const BYTES_4KB: Kind = Kind::Bytes {
    min: 4096,
    min_label: "4kb",
};

/// Sorted table of index settings and their value kinds.
///
/// The list stays sorted so [`kind_of`] can use binary search.
pub(crate) const TABLE: &[(&str, Kind)] = &[
    (
        "index.aggregation.streaming.min_segment_size",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.allocation.max_retries",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.analyze.max_token_count",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    ("index.append_only.enabled", Kind::Bool),
    ("index.auto_expand_replicas", Kind::AutoExpandReplicas),
    (
        "index.auto_expand_search_replicas",
        Kind::AutoExpandReplicas,
    ),
    ("index.auto_force_merge.enabled", Kind::Bool),
    ("index.blocks.metadata", Kind::Bool),
    ("index.blocks.read", Kind::Bool),
    ("index.blocks.read_only", Kind::Bool),
    ("index.blocks.read_only_allow_delete", Kind::Bool),
    ("index.blocks.search_only", Kind::Bool),
    ("index.blocks.write", Kind::Bool),
    ("index.bulk.adaptive_shard_selection.enabled", Kind::Bool),
    ("index.check_pending_flush.enabled", Kind::Bool),
    (
        "index.codec",
        Kind::OneOf {
            allowed: &[
                "default",
                "lz4",
                "best_compression",
                "zlib",
                "zstd",
                "zstd_no_dict",
            ],
            style: EnumStyle::Codec,
        },
    ),
    ("index.codec.compression_level", Kind::CodecCompressionLevel),
    ("index.composite_index", Kind::Bool),
    (
        "index.composite_index.star_tree.default.max_leaf_docs",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.composite_index.star_tree.field.max_base_metrics",
        Kind::Int {
            min: Some(4),
            max: None,
        },
    ),
    (
        "index.composite_index.star_tree.field.max_date_intervals",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.composite_index.star_tree.field.max_dimensions",
        Kind::Int {
            min: Some(2),
            max: None,
        },
    ),
    (
        "index.composite_index.star_tree.max_fields",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.composite_store.type",
        Kind::OneOf {
            allowed: &["default"],
            style: EnumStyle::CompositeStoreType,
        },
    ),
    ("index.compound_format", Kind::CompoundFormat),
    (
        "index.context.created_version",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.context.current_version",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    ("index.context_aware.enabled", Kind::Bool),
    (
        "index.context_aware.max_retry_on_lookup_map_acquisition_exception",
        Kind::Int {
            min: Some(5),
            max: None,
        },
    ),
    ("index.creation_date", Kind::Long { min: -1 }),
    ("index.derived_source.enabled", Kind::Bool),
    ("index.derived_source.translog.enabled", Kind::Bool),
    ("index.flush_after_merge", BYTES_0),
    ("index.force_memory_term_dictionary", Kind::Bool),
    (
        "index.format",
        Kind::Int {
            min: None,
            max: None,
        },
    ),
    ("index.gc_deletes", TIME_NEG1),
    ("index.hidden", Kind::Bool),
    (
        "index.highlight.max_analyzed_offset",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.indexing.slowlog.level",
        Kind::OneOf {
            allowed: &["trace", "debug", "info", "warn", "error", "off"],
            style: EnumStyle::SlowLogLevel,
        },
    ),
    ("index.indexing.slowlog.reformat", Kind::Bool),
    ("index.indexing.slowlog.threshold.index.debug", TIME_NEG1),
    ("index.indexing.slowlog.threshold.index.info", TIME_NEG1),
    ("index.indexing.slowlog.threshold.index.trace", TIME_NEG1),
    ("index.indexing.slowlog.threshold.index.warn", TIME_NEG1),
    ("index.knn", Kind::Bool),
    ("index.load_fixed_bitset_filters_eagerly", Kind::Bool),
    ("index.mapper.dynamic", Kind::Bool),
    ("index.mapping.coerce", Kind::Bool),
    (
        "index.mapping.depth.limit",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.mapping.dynamic_properties.lucene_field.limit",
        Kind::Long { min: 0 },
    ),
    (
        "index.mapping.field_name_length.limit",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    ("index.mapping.ignore_malformed", Kind::Bool),
    ("index.mapping.nested_fields.limit", Kind::Long { min: 0 }),
    ("index.mapping.nested_objects.limit", Kind::Long { min: 0 }),
    ("index.mapping.total_fields.limit", Kind::Long { min: 0 }),
    (
        "index.max_adjacency_matrix_filters",
        Kind::Int {
            min: Some(2),
            max: None,
        },
    ),
    (
        "index.max_docvalue_fields_search",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.max_inner_result_window",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_ngram_diff",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.max_refresh_listeners",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.max_regex_length",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_rescore_window",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_result_window",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_script_fields",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.max_shingle_diff",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.max_slices_per_pit",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_slices_per_scroll",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.max_terms_count",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.merge.log_byte_size_policy.max_merge_segment",
        BYTES_NEG1,
    ),
    (
        "index.merge.log_byte_size_policy.max_merge_segment_forced_merge",
        BYTES_NEG1,
    ),
    (
        "index.merge.log_byte_size_policy.max_merged_docs",
        Kind::Int {
            min: None,
            max: None,
        },
    ),
    (
        "index.merge.log_byte_size_policy.merge_factor",
        Kind::Int {
            min: Some(2),
            max: None,
        },
    ),
    ("index.merge.log_byte_size_policy.min_merge", BYTES_NEG1),
    (
        "index.merge.log_byte_size_policy.no_cfs_ratio",
        Kind::CompoundFormat,
    ),
    (
        "index.merge.policy",
        Kind::OneOf {
            allowed: &["tiered", "log_byte_size", "default"],
            style: EnumStyle::MergePolicy,
        },
    ),
    (
        "index.merge.policy.deletes_pct_allowed",
        Kind::Double {
            min: 5.0,
            max: Some(50.0),
        },
    ),
    (
        "index.merge.policy.expunge_deletes_allowed",
        Kind::Double {
            min: 0.0,
            max: None,
        },
    ),
    ("index.merge.policy.floor_segment", BYTES_NEG1),
    (
        "index.merge.policy.max_merge_at_once",
        Kind::Int {
            min: Some(2),
            max: None,
        },
    ),
    ("index.merge.policy.max_merged_segment", BYTES_NEG1),
    (
        "index.merge.policy.reclaim_deletes_weight",
        Kind::Double {
            min: 0.0,
            max: None,
        },
    ),
    (
        "index.merge.policy.segments_per_tier",
        Kind::Double {
            min: 2.0,
            max: None,
        },
    ),
    ("index.merge.scheduler.auto_throttle", Kind::Bool),
    (
        "index.merge.scheduler.max_force_merge_mb_per_sec",
        Kind::Double {
            min: 0.0,
            max: None,
        },
    ),
    (
        "index.merge.scheduler.max_merge_count",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.merge.scheduler.max_thread_count",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    ("index.merge_on_flush.enabled", Kind::Bool),
    (
        "index.merge_on_flush.max_full_flush_merge_wait_time",
        TIME_1MS,
    ),
    (
        "index.merge_on_flush.policy",
        Kind::OneOf {
            allowed: &["default", "merge-on-flush"],
            style: EnumStyle::MergeOnFlushPolicy,
        },
    ),
    (
        "index.number_of_replicas",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.number_of_routing_shards",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.number_of_search_replicas",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.number_of_shards",
        Kind::Int {
            min: Some(1),
            max: Some(1024),
        },
    ),
    (
        "index.number_of_virtual_shards",
        Kind::Int {
            min: Some(-1),
            max: None,
        },
    ),
    ("index.optimize_auto_generated_id", Kind::Bool),
    ("index.optimize_doc_id_lookup.fuzzy_set.enabled", Kind::Bool),
    (
        "index.optimize_doc_id_lookup.fuzzy_set.false_positive_probability",
        Kind::Double {
            min: 0.01,
            max: Some(0.5),
        },
    ),
    ("index.percolator.map_unmapped_fields_as_text", Kind::Bool),
    ("index.periodic_flush_interval", TIME_NEG1),
    ("index.pluggable.dataformat.enabled", Kind::Bool),
    (
        "index.priority",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    ("index.queries.cache.enabled", Kind::Bool),
    ("index.query.derived_field.enabled", Kind::Bool),
    (
        "index.query.max_nested_depth",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    ("index.query.parse.allow_unmapped_fields", Kind::Bool),
    ("index.query_string.lenient", Kind::Bool),
    (
        "index.recovery.type",
        Kind::OneOf {
            allowed: &["store", "existing_store", "peer"],
            style: EnumStyle::RecoveryType,
        },
    ),
    ("index.refresh_interval", TIME_NEG1),
    ("index.remote_store.auto_restore.enabled", Kind::Bool),
    ("index.remote_store.enabled", Kind::Bool),
    ("index.remote_store.fencing.enabled", Kind::Bool),
    (
        "index.remote_store.flush_on_uncommitted_segments.threshold_size",
        BYTES_1,
    ),
    ("index.remote_store.translog.buffer_interval", TIME_ZERO),
    (
        "index.remote_store.translog.keep_extra_gen",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    (
        "index.replication.type",
        Kind::OneOf {
            allowed: &["document", "segment"],
            style: EnumStyle::ReplicationType,
        },
    ),
    ("index.requests.cache.enable", Kind::Bool),
    (
        "index.routing.allocation.enable",
        Kind::OneOf {
            allowed: &["all", "primaries", "new_primaries", "none"],
            style: EnumStyle::AllocationEnable,
        },
    ),
    (
        "index.routing.allocation.total_primary_shards_per_node",
        Kind::Int {
            min: Some(-1),
            max: None,
        },
    ),
    (
        "index.routing.allocation.total_remote_capable_primary_shards_per_node",
        Kind::Int {
            min: Some(-1),
            max: None,
        },
    ),
    (
        "index.routing.allocation.total_remote_capable_shards_per_node",
        Kind::Int {
            min: Some(-1),
            max: None,
        },
    ),
    (
        "index.routing.allocation.total_shards_per_node",
        Kind::Int {
            min: Some(-1),
            max: None,
        },
    ),
    (
        "index.routing.rebalance.enable",
        Kind::OneOf {
            allowed: &["all", "primaries", "replicas", "none"],
            style: EnumStyle::RebalanceEnable,
        },
    ),
    (
        "index.routing_partition_size",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    (
        "index.search.concurrent.max_slice_count",
        Kind::Int {
            min: Some(0),
            max: None,
        },
    ),
    ("index.search.concurrent_segment_search.enabled", Kind::Bool),
    (
        "index.search.concurrent_segment_search.mode",
        Kind::OneOf {
            allowed: &["all", "none", "auto"],
            style: EnumStyle::ConcurrentSearchMode,
        },
    ),
    ("index.search.idle.after", TIME_ZERO_M),
    (
        "index.search.slowlog.level",
        Kind::OneOf {
            allowed: &["trace", "debug", "info", "warn", "error", "off"],
            style: EnumStyle::SlowLogLevel,
        },
    ),
    ("index.search.slowlog.threshold.fetch.debug", TIME_NEG1),
    ("index.search.slowlog.threshold.fetch.info", TIME_NEG1),
    ("index.search.slowlog.threshold.fetch.trace", TIME_NEG1),
    ("index.search.slowlog.threshold.fetch.warn", TIME_NEG1),
    ("index.search.slowlog.threshold.query.debug", TIME_NEG1),
    ("index.search.slowlog.threshold.query.info", TIME_NEG1),
    ("index.search.slowlog.threshold.query.trace", TIME_NEG1),
    ("index.search.slowlog.threshold.query.warn", TIME_NEG1),
    ("index.search.star_tree_index.enabled", Kind::Bool),
    ("index.search.throttled", Kind::Bool),
    (
        "index.searchable_snapshot.shard_path_type",
        Kind::OneOf {
            allowed: &["hashed_prefix", "local_file"],
            style: EnumStyle::PathType,
        },
    ),
    (
        "index.segment_replication.publish_referenced_segments_interval",
        TIME_1S,
    ),
    (
        "index.shard.check_on_startup",
        Kind::OneOf {
            allowed: &["true", "false", "checksum", "fix"],
            style: EnumStyle::ShardCheckOnStartup,
        },
    ),
    ("index.soft_deletes.enabled", Kind::SoftDeletesEnabled),
    (
        "index.soft_deletes.retention.operations",
        Kind::Long { min: 0 },
    ),
    ("index.soft_deletes.retention_lease.period", TIME_ZERO),
    (
        "index.sort.missing",
        Kind::OneOf {
            allowed: &["_last", "_first"],
            style: EnumStyle::SortMissing,
        },
    ),
    (
        "index.sort.mode",
        Kind::OneOf {
            allowed: &["min", "max"],
            style: EnumStyle::SortMode,
        },
    ),
    (
        "index.sort.order",
        Kind::OneOf {
            allowed: &["asc", "desc"],
            style: EnumStyle::SortOrder,
        },
    ),
    ("index.sparse", Kind::Bool),
    (
        "index.store.data_locality",
        Kind::OneOf {
            allowed: &["default", "local_only", "remote_preferred"],
            style: EnumStyle::StoreLocality,
        },
    ),
    (
        "index.store.factory",
        Kind::OneOf {
            allowed: &["default"],
            style: EnumStyle::StoreFactory,
        },
    ),
    (
        "index.store.fs.fs_lock",
        Kind::OneOf {
            allowed: &["native", "simple"],
            style: EnumStyle::FsLock,
        },
    ),
    ("index.store.stats_refresh_interval", TIME_NEG1),
    (
        "index.store.type",
        Kind::OneOf {
            allowed: &["fs", "mmapfs", "niofs", "hybridfs"],
            style: EnumStyle::StoreType,
        },
    ),
    ("index.translog.batch_append.enabled", Kind::Bool),
    (
        "index.translog.batch_append.max_operations",
        Kind::Int {
            min: Some(1),
            max: None,
        },
    ),
    ("index.translog.batch_append.max_size", BYTES_4KB),
    (
        "index.translog.durability",
        Kind::OneOf {
            allowed: &["request", "async"],
            style: EnumStyle::TranslogDurability,
        },
    ),
    ("index.translog.flush_threshold_size", BYTES_56),
    ("index.translog.generation_threshold_size", BYTES_56),
    ("index.translog.read_forward", Kind::Bool),
    ("index.translog.retention.age", TIME_NEG1),
    ("index.translog.retention.size", BYTES_NEG1),
    ("index.translog.sync_interval", TIME_100MS),
    ("index.unassigned.node_left.delayed_timeout", TIME_ZERO),
    ("index.unreferenced_file_cleanup.enabled", Kind::Bool),
    ("index.use_compound_file", Kind::Bool),
    ("index.verified_before_close", Kind::Bool),
    ("index.version.created", Kind::VersionCreated),
    ("index.warm", Kind::Bool),
    ("index.warmer.enabled", Kind::Bool),
    (
        "index.write.wait_for_active_shards",
        Kind::WaitForActiveShards,
    ),
];

/// Private settings that cannot be set explicitly when creating an index.
const CREATE_PRIVATE: &[&str] = &[
    "index.uuid",
    "index.version.created",
    "index.history.uuid",
    "index.tiering.state",
];

fn illegal_arg_caused(reason: String, cause_type: &str, cause_reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "illegal_argument_exception".to_owned(),
        reason,
        caused_by: Some(Box::new(CausedBy::new(cause_type, cause_reason))),
    }
}

fn settings_err(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "settings_exception".to_owned(),
        reason,
        caused_by: None,
    }
}

fn validation_err(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "validation_exception".to_owned(),
        reason,
        caused_by: None,
    }
}

/// Returns the [`Kind`] for an `index.`-prefixed setting key.
pub(crate) fn kind_of(key: &str) -> Option<Kind> {
    TABLE
        .binary_search_by_key(&key, |(k, _)| k)
        .ok()
        .map(|i| TABLE[i].1)
}

/// Validates a setting value from a template or update request.
pub(crate) fn validate_value(key: &str, raw: &str) -> QuorixResult<()> {
    validate_value_with_context(key, raw, None, false)
}

/// Validates a setting value from an index-create request.
pub(crate) fn validate_create_value(key: &str, raw: &str, codec: Option<&str>) -> QuorixResult<()> {
    if CREATE_PRIVATE.contains(&key) {
        if key == "index.version.created" {
            let parsed = raw.trim().parse::<i32>().ok();
            // OpenSearch encodes versions as 7-digit+ ids (e.g. 137317927 for 3.10.1); tiny ints fail parsing.
            if parsed.is_none() {
                return Err(illegal_arg_caused(
                    format!("Failed to parse value [{raw}] for setting [{key}]"),
                    "number_format_exception",
                    format!("For input string: \"{raw}\""),
                ));
            }
            if let Some(id) = parsed
                && (1..100_000_000).contains(&id)
            {
                let major = id / 1_000_000;
                let minor = (id / 10_000) % 100;
                let rev = (id / 100) % 100;
                return Err(illegal_arg_caused(
                    format!("Failed to parse value [{raw}] for setting [{key}]"),
                    "unsupported_version_exception",
                    format!("Unsupported version [ES {major}.{minor}.{rev}]"),
                ));
            }
            if let Some(id) = parsed
                && id < 1_000_000
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Failed to parse value [{raw}] for setting [{key}]"),
                });
            }
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Validation Failed: 1: private index setting [{key}] can not be set explicitly;"
                ),
            });
        }
        return Err(validation_err(format!(
            "Validation Failed: 1: private index setting [{key}] can not be set explicitly;"
        )));
    }
    validate_value_with_context(key, raw, codec, true)
}

/// Validates a setting value with an optional sibling `index.codec` value.
pub(crate) fn validate_value_with_context(
    key: &str,
    raw: &str,
    codec: Option<&str>,
    is_create: bool,
) -> QuorixResult<()> {
    let Some(kind) = kind_of(key) else {
        return Ok(());
    };
    match kind {
        Kind::Bool => validate_bool(raw),
        Kind::Int { min, max } => validate_int(key, raw, min, max),
        Kind::Long { min } => validate_long(key, raw, min),
        Kind::Double { min, max } => validate_double(key, raw, min, max),
        Kind::Time {
            min_nanos,
            min_label,
        } => {
            parse_time_nanos(key, raw, min_nanos, min_label)?;
            Ok(())
        }
        Kind::Bytes { min, min_label } => validate_bytes(key, raw, min, min_label),
        Kind::OneOf { allowed, style } => validate_one_of(key, raw, allowed, style),
        Kind::AutoExpandReplicas => validate_auto_expand_replicas(key, raw),
        Kind::WaitForActiveShards => validate_wait_for_active_shards(raw),
        Kind::CompoundFormat => validate_compound_format(raw),
        Kind::SoftDeletesEnabled => {
            validate_bool(raw)?;
            if is_create && raw == "false" {
                return Err(QuorixError::IllegalArgument {
                    reason: "Creating indices with soft-deletes disabled is no longer supported. Please do not specify a value for setting [index.soft_deletes.enabled].".to_owned(),
                });
            }
            Ok(())
        }
        Kind::VersionCreated => validate_int(key, raw, None, None),
        Kind::CodecCompressionLevel => validate_codec_compression_level(key, raw, codec, is_create),
    }
}

fn validate_bool(raw: &str) -> QuorixResult<()> {
    if matches!(raw, "true" | "false" | "null") {
        Ok(())
    } else {
        Err(QuorixError::IllegalArgument {
            reason: format!("Failed to parse value [{raw}] as only [true] or [false] are allowed."),
        })
    }
}

fn validate_int(key: &str, raw: &str, min: Option<i32>, max: Option<i32>) -> QuorixResult<()> {
    let trimmed = raw.trim_ascii();
    let parsed = trimmed.parse::<i32>().map_err(|_| {
        illegal_arg_caused(
            format!("Failed to parse value [{raw}] for setting [{key}]"),
            "number_format_exception",
            format!("For input string: \"{trimmed}\""),
        )
    })?;
    if let Some(min_val) = min
        && parsed < min_val
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{raw}] for setting [{key}] must be >= {min_val}"
            ),
        });
    }
    if let Some(max_val) = max
        && parsed > max_val
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{raw}] for setting [{key}] must be <= {max_val}"
            ),
        });
    }
    Ok(())
}

fn validate_long(key: &str, raw: &str, min: i64) -> QuorixResult<()> {
    let trimmed = raw.trim_ascii();
    let parsed = trimmed.parse::<i64>().map_err(|_| {
        illegal_arg_caused(
            format!("Failed to parse value [{raw}] for setting [{key}]"),
            "number_format_exception",
            format!("For input string: \"{trimmed}\""),
        )
    })?;
    if parsed < min {
        return Err(QuorixError::IllegalArgument {
            reason: format!("Failed to parse value [{raw}] for setting [{key}] must be >= {min}"),
        });
    }
    Ok(())
}

fn validate_double(key: &str, raw: &str, min: f64, max: Option<f64>) -> QuorixResult<()> {
    let trimmed = raw.trim_ascii();
    let parsed = trimmed.parse::<f64>().ok().filter(|v| v.is_finite());
    let Some(parsed) = parsed else {
        let cause = if trimmed.is_empty() {
            "empty String".to_owned()
        } else {
            format!("For input string: \"{trimmed}\"")
        };
        return Err(illegal_arg_caused(
            format!("Failed to parse value [{raw}] for setting [{key}]"),
            "number_format_exception",
            cause,
        ));
    };
    if parsed < min {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{raw}] for setting [{key}] must be >= {min:.1}"
            ),
        });
    }
    if let Some(max_val) = max
        && parsed > max_val
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{raw}] for setting [{key}] must be <= {max_val:.1}"
            ),
        });
    }
    Ok(())
}

/// Parses an OpenSearch time value into nanoseconds, returning `None` for the `-1` sentinel.
pub(crate) fn parse_time_nanos(
    key: &str,
    raw: &str,
    min_nanos: i128,
    min_label: &str,
) -> QuorixResult<Option<u128>> {
    let s = raw.trim();
    let bad_unit = || QuorixError::IllegalArgument {
        reason: format!(
            "failed to parse setting [{key}] with value [{raw}] as a time value: unit is missing or unrecognized"
        ),
    };
    if s.is_empty() {
        return Err(bad_unit());
    }
    if s == "-1" {
        if min_nanos == -1 {
            return Ok(None);
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse value [{raw}] for setting [{key}], must be >= [{min_label}]"
            ),
        });
    }
    if s == "0" {
        if min_nanos <= 0 {
            return Ok(Some(0));
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse value [{raw}] for setting [{key}], must be >= [{min_label}]"
            ),
        });
    }
    let lower = s.to_ascii_lowercase();
    let (num_len, mult): (usize, u128) = if lower.ends_with("nanos") {
        (s.len() - 5, 1)
    } else if lower.ends_with("micros") {
        (s.len() - 6, 1_000)
    } else if lower.ends_with("ms") {
        (s.len() - 2, 1_000_000)
    } else if lower.ends_with('s') {
        (s.len() - 1, 1_000_000_000)
    } else if lower.ends_with('m') {
        (s.len() - 1, 60_000_000_000)
    } else if lower.ends_with('h') {
        (s.len() - 1, 3_600_000_000_000)
    } else if lower.ends_with('d') {
        (s.len() - 1, 86_400_000_000_000)
    } else {
        return Err(bad_unit());
    };
    let num = s[..num_len].trim();
    if let Some(neg) = num.strip_prefix('-') {
        if neg == "1" {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "failed to parse value [{raw}] for setting [{key}], must be >= [{min_label}]"
                ),
            });
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse setting [{key}] with value [{raw}] as a time value: negative durations are not supported"
            ),
        });
    }
    let value = num.parse::<u64>().map_err(|_| {
        if num.contains('.') || (!num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())) {
            illegal_arg_caused(
                format!("failed to parse [{raw}], fractional time values are not supported"),
                "number_format_exception",
                format!("For input string: \"{num}\""),
            )
        } else {
            illegal_arg_caused(
                format!("failed to parse [{raw}]"),
                "number_format_exception",
                format!("For input string: \"{num}\""),
            )
        }
    })?;
    let nanos = u128::from(value).saturating_mul(mult);
    if min_nanos > 0 && (nanos as i128) < min_nanos {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse value [{raw}] for setting [{key}], must be >= [{min_label}]"
            ),
        });
    }
    Ok(Some(nanos))
}

/// Parses an OpenSearch time value into milliseconds. Returns `None` for the `-1` sentinel.
pub(crate) fn parse_time_ms(key: &str, raw: &str) -> QuorixResult<Option<u64>> {
    let (min_nanos, min_label) = match kind_of(key) {
        Some(Kind::Time {
            min_nanos,
            min_label,
        }) => (min_nanos, min_label),
        _ => (-1, "-1"),
    };
    let nanos = parse_time_nanos(key, raw, min_nanos, min_label)?;
    Ok(nanos.map(|n| (n / 1_000_000).min(u128::from(u64::MAX)) as u64))
}

fn validate_bytes(key: &str, raw: &str, min: i64, min_label: &str) -> QuorixResult<()> {
    let s = raw.trim();
    let lower = s.to_ascii_lowercase();
    let (num_len, mult): (usize, i128) = if lower.ends_with("kb") {
        (s.len() - 2, 1024)
    } else if lower.ends_with("mb") {
        (s.len() - 2, 1024 * 1024)
    } else if lower.ends_with("gb") {
        (s.len() - 2, 1024 * 1024 * 1024)
    } else if lower.ends_with("tb") {
        (s.len() - 2, 1024_i128.pow(4))
    } else if lower.ends_with("pb") {
        (s.len() - 2, 1024_i128.pow(5))
    } else if lower.ends_with('k') {
        (s.len() - 1, 1024)
    } else if lower.ends_with('m') {
        (s.len() - 1, 1024 * 1024)
    } else if lower.ends_with('g') {
        (s.len() - 1, 1024 * 1024 * 1024)
    } else if lower.ends_with('t') {
        (s.len() - 1, 1024_i128.pow(4))
    } else if lower.ends_with('p') {
        (s.len() - 1, 1024_i128.pow(5))
    } else if lower.ends_with('b') {
        (s.len() - 1, 1)
    } else {
        let reason = format!(
            "failed to parse setting [{key}] with value [{raw}] as a size in bytes: unit is missing or unrecognized"
        );
        return Err(illegal_arg_caused(
            reason.clone(),
            "parse_exception",
            reason,
        ));
    };
    let num = s[..num_len].trim();
    let value = num.parse::<i64>().map_err(|_| {
        illegal_arg_caused(
            format!("Failed to parse value [{raw}] for setting [{key}]"),
            "number_format_exception",
            format!("For input string: \"{num}\""),
        )
    })?;
    let bytes = i128::from(value).saturating_mul(mult);
    if bytes < i128::from(min) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse value [{raw}] for setting [{key}], must be >= [{min_label}]"
            ),
        });
    }
    Ok(())
}

fn validate_one_of(key: &str, raw: &str, allowed: &[&str], style: EnumStyle) -> QuorixResult<()> {
    if matches!(
        style,
        EnumStyle::SortOrder | EnumStyle::SortMode | EnumStyle::SortMissing
    ) {
        let items = crate::index_settings::parse_list(raw);
        for item in &items {
            validate_one_of_item(key, item, allowed, style)?;
        }
        return Ok(());
    }
    validate_one_of_item(key, raw, allowed, style)
}

fn validate_one_of_item(
    key: &str,
    raw: &str,
    allowed: &[&str],
    style: EnumStyle,
) -> QuorixResult<()> {
    let normalized = raw.trim().to_ascii_lowercase();
    if allowed.contains(&normalized.as_str()) {
        return Ok(());
    }
    let reason = match style {
        EnumStyle::Codec => format!(
            "unknown value for [{key}] must be one of [default, lz4, best_compression, zlib] but was: {raw}"
        ),
        EnumStyle::ShardCheckOnStartup => format!(
            "unknown value for [{key}] must be one of [true, false, checksum] but was: {raw}"
        ),
        EnumStyle::SlowLogLevel => format!(
            "No enum constant org.opensearch.common.logging.SlowLogLevel.{}",
            raw.to_ascii_uppercase()
        ),
        EnumStyle::TranslogDurability => format!(
            "No enum constant org.opensearch.index.translog.Translog.Durability.{}",
            raw.to_ascii_uppercase()
        ),
        EnumStyle::MergePolicy => format!(
            "The setting has unsupported policy specified: {raw}. Please use one of: tiered, log_byte_size, default"
        ),
        EnumStyle::MergeOnFlushPolicy => format!(
            "The {key} has unsupported policy specified: {raw}. Please use one of: default, merge-on-flush"
        ),
        EnumStyle::ReplicationType => format!("Could not parse ReplicationStrategy for [{raw}]"),
        EnumStyle::AllocationEnable => {
            format!(
                "Illegal allocation.enable value [{}]",
                raw.to_ascii_uppercase()
            )
        }
        EnumStyle::RebalanceEnable => {
            format!(
                "Illegal rebalance.enable value [{}]",
                raw.to_ascii_uppercase()
            )
        }
        EnumStyle::ConcurrentSearchMode => {
            "Setting value must be one of [all, none, auto]".to_owned()
        }
        EnumStyle::PathType => format!("Could not parse PathType for [{raw}]"),
        EnumStyle::StoreLocality => format!("Unknown locality type constant [{raw}]."),
        EnumStyle::StoreFactory => format!("Unknown store factory [{raw}]"),
        EnumStyle::FsLock => format!("unrecognized [{key}] \"{raw}\": must be native or simple"),
        EnumStyle::StoreType => {
            if normalized == "remote_snapshot" {
                format!(
                    "cannot create index with index setting \"{key}\" set to \"remote_snapshot\". Store type can be set to \"remote_snapshot\" only when restoring a remote snapshot by using \"storage_type\": \"remote_snapshot\""
                )
            } else {
                format!("Unknown store type [{raw}]")
            }
        }
        EnumStyle::RecoveryType => format!("Unknown recovery type [{raw}]"),
        EnumStyle::CompositeStoreType => format!("Unknown composite store type [{raw}]"),
        EnumStyle::SortOrder => format!("Illegal sort order:{raw}"),
        EnumStyle::SortMode => {
            if matches!(normalized.as_str(), "sum" | "avg" | "median") {
                format!(
                    "Illegal index sort mode:[{}], must be one of [MAX, MIN]",
                    raw.to_ascii_uppercase()
                )
            } else {
                format!("Illegal sort mode: {raw}")
            }
        }
        EnumStyle::SortMissing => {
            format!("Illegal missing value:[{raw}], must be one of [_last, _first]")
        }
    };
    Err(QuorixError::IllegalArgument { reason })
}

fn validate_auto_expand_replicas(key: &str, raw: &str) -> QuorixResult<()> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("false") {
        return Ok(());
    }
    let Some(dash_idx) = trimmed.find('-') else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("failed to parse [{key}] from value: [{raw}] at index -1"),
        });
    };
    let left = &trimmed[..dash_idx];
    let right = &trimmed[dash_idx + 1..];
    let min = left
        .parse::<i32>()
        .ok()
        .filter(|v| *v >= 0)
        .ok_or_else(|| {
            illegal_arg_caused(
                format!("failed to parse [{key}] from value: [{raw}] at index {dash_idx}"),
                "number_format_exception",
                format!("For input string: \"{left}\""),
            )
        })?;
    if right.eq_ignore_ascii_case("all") {
        return Ok(());
    }
    let max = right
        .parse::<i32>()
        .ok()
        .filter(|v| *v >= 0)
        .ok_or_else(|| {
            illegal_arg_caused(
                format!("failed to parse [{key}] from value: [{raw}] at index {dash_idx}"),
                "number_format_exception",
                format!("For input string: \"{right}\""),
            )
        })?;
    if min > max {
        return Err(QuorixError::IllegalArgument {
            reason: format!("[{key}] minReplicas must be =< maxReplicas but wasn't {min} > {max}"),
        });
    }
    Ok(())
}

fn validate_wait_for_active_shards(raw: &str) -> QuorixResult<()> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(());
    }
    let parsed = trimmed.parse::<i32>().map_err(|_| {
        illegal_arg_caused(
            format!("cannot parse ActiveShardCount[{raw}]"),
            "number_format_exception",
            format!("For input string: \"{raw}\""),
        )
    })?;
    if parsed == -1 || parsed >= 0 {
        return Ok(());
    }
    Err(QuorixError::IllegalArgument {
        reason: "shard count cannot be a negative value".to_owned(),
    })
}

fn validate_compound_format(raw: &str) -> QuorixResult<()> {
    let trimmed = raw.trim();
    if matches!(trimmed, "true" | "false") {
        return Ok(());
    }
    let parsed = trimmed.parse::<f64>().ok().filter(|v| v.is_finite());
    let Some(parsed) = parsed else {
        let cause = if trimmed.is_empty() {
            "empty String".to_owned()
        } else {
            format!("For input string: \"{raw}\"")
        };
        return Err(illegal_arg_caused(
            format!("Expected a boolean or a value in the interval [0..1] but was: [{raw}]"),
            "number_format_exception",
            cause,
        ));
    };
    if !(0.0..=1.0).contains(&parsed) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("NoCFSRatio must be in the interval [0..1] but was: [{parsed:.1}]"),
        });
    }
    Ok(())
}

fn validate_codec_compression_level(
    key: &str,
    raw: &str,
    codec: Option<&str>,
    is_create: bool,
) -> QuorixResult<()> {
    validate_int(key, raw, Some(1), Some(6))?;
    let Some(codec) = codec else {
        if is_create {
            return Err(settings_err(format!(
                "missing required setting [index.codec] for setting [{key}]"
            )));
        }
        return Ok(());
    };
    let codec_norm = codec.trim().to_ascii_lowercase();
    if !matches!(codec_norm.as_str(), "zstd" | "zstd_no_dict") {
        return Err(QuorixError::IllegalArgument {
            reason: format!("Compression level cannot be set for the {codec} codec."),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sorted_and_unique() {
        for pair in TABLE.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "TABLE out of order: {:?} >= {:?}",
                pair[0].0,
                pair[1].0
            );
        }
    }

    #[test]
    fn bool_values() {
        assert!(validate_value("index.hidden", "true").is_ok());
        assert!(validate_value("index.hidden", "false").is_ok());
        assert!(validate_value("index.hidden", "null").is_ok());
        assert!(validate_value("index.hidden", "yes").is_err());
    }

    #[test]
    fn int_and_long_values() {
        assert!(validate_value("index.number_of_shards", "1").is_ok());
        assert!(validate_value("index.number_of_shards", "1024").is_ok());
        assert!(validate_value("index.number_of_shards", "0").is_err());
        assert!(validate_value("index.number_of_shards", "1025").is_err());
        assert!(validate_value("index.number_of_shards", "1.5").is_err());
        assert!(validate_value("index.mapping.total_fields.limit", "999999999999").is_ok());
        assert!(validate_value("index.mapping.total_fields.limit", "-1").is_err());
        assert!(validate_value("index.priority", "-1").is_err());
    }

    #[test]
    fn double_values() {
        assert!(validate_value("index.merge.policy.segments_per_tier", "2.0").is_ok());
        assert!(validate_value("index.merge.policy.segments_per_tier", "0.5").is_err());
        assert!(validate_value("index.merge.policy.deletes_pct_allowed", "50").is_ok());
        assert!(validate_value("index.merge.policy.deletes_pct_allowed", "60").is_err());
        assert!(validate_value("index.merge.policy.segments_per_tier", "x").is_err());
    }

    #[test]
    fn time_values() {
        assert!(validate_value("index.refresh_interval", "5s").is_ok());
        assert!(validate_value("index.refresh_interval", " 5 S").is_ok());
        assert!(validate_value("index.refresh_interval", "5micros").is_ok());
        assert!(validate_value("index.refresh_interval", "5nanos").is_ok());
        assert!(validate_value("index.refresh_interval", "007s").is_ok());
        assert!(validate_value("index.refresh_interval", "-1").is_ok());
        assert!(validate_value("index.refresh_interval", "0").is_ok());
        assert!(validate_value("index.refresh_interval", "5").is_err());
        assert!(validate_value("index.refresh_interval", "5w").is_err());
        assert!(validate_value("index.refresh_interval", "1.5s").is_err());
        assert!(validate_value("index.refresh_interval", "xs").is_err());
        assert!(validate_value("index.refresh_interval", "-5s").is_err());
        assert!(validate_value("index.translog.sync_interval", "50ms").is_err());
        assert!(validate_value("index.translog.sync_interval", "100ms").is_ok());
        assert!(validate_value("index.search.idle.after", "-1").is_err());
        assert!(validate_value("index.search.idle.after", "0").is_ok());
    }

    #[test]
    fn bytes_values() {
        assert!(validate_value("index.translog.retention.size", "5 kb").is_ok());
        assert!(validate_value("index.translog.retention.size", "5K").is_ok());
        assert!(validate_value("index.translog.retention.size", "5pb").is_ok());
        assert!(validate_value("index.translog.retention.size", "-1b").is_ok());
        assert!(validate_value("index.translog.retention.size", "x").is_err());
        assert!(validate_value("index.translog.retention.size", "xb").is_err());
        assert!(validate_value("index.translog.retention.size", "5tib").is_err());
        assert!(validate_value("index.translog.flush_threshold_size", "55b").is_err());
        assert!(validate_value("index.translog.flush_threshold_size", "56b").is_ok());
        assert!(validate_value("index.translog.batch_append.max_size", "4kb").is_ok());
        assert!(validate_value("index.translog.batch_append.max_size", "1kb").is_err());
        assert!(validate_value("index.flush_after_merge", "0b").is_ok());
    }

    #[test]
    fn enum_and_special_values() {
        assert!(validate_value("index.codec", "zstd").is_ok());
        assert!(validate_value("index.codec", "foo").is_err());
        assert!(validate_value("index.store.type", "niofs").is_ok());
        assert!(validate_value("index.store.type", "foo").is_err());
        assert!(validate_value("index.sort.order", r#"["desc","asc"]"#).is_ok());
        assert!(validate_value("index.sort.order", "foo").is_err());
        assert!(validate_value("index.auto_expand_replicas", "0-1").is_ok());
        assert!(validate_value("index.auto_expand_replicas", "0-all").is_ok());
        assert!(validate_value("index.auto_expand_replicas", "false").is_ok());
        assert!(validate_value("index.auto_expand_replicas", "2-1").is_err());
        assert!(validate_value("index.auto_expand_replicas", "x").is_err());
        assert!(validate_value("index.write.wait_for_active_shards", "all").is_ok());
        assert!(validate_value("index.write.wait_for_active_shards", "2").is_ok());
        assert!(validate_value("index.write.wait_for_active_shards", "-5").is_err());
        assert!(validate_value("index.write.wait_for_active_shards", "x").is_err());
        assert!(validate_value("index.compound_format", "true").is_ok());
        assert!(validate_value("index.compound_format", "0.5").is_ok());
        assert!(validate_value("index.compound_format", "-5").is_err());
        assert!(validate_value("index.compound_format", "x").is_err());
        assert!(validate_create_value("index.uuid", "x", None).is_err());
        assert!(validate_create_value("index.soft_deletes.enabled", "false", None).is_err());
        assert!(
            validate_create_value("index.codec.compression_level", "3", Some("default")).is_err()
        );
        assert!(validate_create_value("index.codec.compression_level", "3", Some("zstd")).is_ok());
        assert!(
            validate_create_value("index.codec.compression_level", "10", Some("zstd")).is_err()
        );
    }
}
