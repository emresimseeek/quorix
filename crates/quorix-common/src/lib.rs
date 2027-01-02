//! Core shared types, identifiers, error envelopes, Murmur3 routing, clock/RNG abstractions,
//! FGAC security context/privilege tokens, zero-cycle bitset views, JVM-less memory budget
//! profiles, hierarchical circuit breakers, runtime SIMD capability dispatch, bounded 64B-aligned
//! query arenas, isolated bounded CPU thread pools, and coarse Copy-on-Write helpers.

pub mod arena;
pub mod bitset;
pub mod cancel;
pub mod clock_rng;
pub mod dates;
pub mod decimal;
pub mod durability;
pub mod error;
pub mod geo;
pub mod hash;
pub mod ids;
pub mod memory;
pub mod memory_trim;
pub mod metadata;
pub mod outbound_tls;
pub mod routing;
pub mod security;
pub mod simd;
pub mod similarity_model;
pub mod sort_merge;
pub mod sort_mode;
pub mod suggest;
pub mod thread_pool;

pub use arena::{Aligned64, BoundedQueryArena, CACHE_LINE_ALIGN};
pub use bitset::{
    BitsetView, EffectiveLiveDocs, FixedBitset, ParentBitset, SELECTION_MASK_DOCS,
    SELECTION_MASK_WORDS, SliceBitsetView, words_for_bits,
};
pub use cancel::CancellationToken;
pub use clock_rng::{OsRng, QuorixClock, QuorixRng, SimClock, SimRng, SystemClock};
pub use error::{
    ALL_SHARDS_FAILED, CausedBy, FailedShard, NO_LEADER_ERROR_TYPE, NOT_PRIMARY_ERROR_TYPE,
    OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, QuorixResult, ReplicationFault,
    RootCause, ScriptDetails, ScriptFailure, ScriptPosition, ShardSearchFailure,
    group_shard_failures,
};
pub use geo::{
    EARTH_MEAN_RADIUS_METERS, haversin_meters, haversin_sort_key, plane_distance_meters,
};
pub use ids::{FieldId, IndexUuid, NodeId, PrimaryTerm, SegmentUlid, SeqNo, ShardId, ShardKey};
pub use memory::{
    BreakerKind, BreakerLimits, BreakerStats, CircuitBreakerRegistry,
    DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES, DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES,
    DEFAULT_TL_BATCH_BYTES, IndexBufferSetting, MAX_WRITE_BUFFER_BYTES, MIN_WRITE_BUFFER_BYTES,
    MemoryBudget, MemoryPressureLevel, MemoryProfile, MemoryReservation,
    REAL_MEMORY_HARD_RATIO_PCT, REAL_MEMORY_SOFT_RATIO_PCT, WRITE_BUFFER_MEMORY_DIVISOR,
    detect_memory_limit_bytes, parse_cgroup_v1_memory_limit_bytes, parse_cgroup_v2_memory_max,
    parse_memory_limit_override, parse_proc_meminfo_total_bytes, parse_proc_status_rss_anon_bytes,
    resolve_memory_limit_bytes,
};
pub use metadata::{
    AliasAction, AliasDefinition, ApplyOutcome, BoxFuture, CLUSTER_CREATE_INDEX_AUTO_RELEASE,
    CLUSTER_CREATE_INDEX_BLOCK, COMPAT_108_ATTR, COMPAT_110_ATTR, COMPAT_SEMANTIC_OPTIONS_ATTR,
    ClusterNode, ClusterState, ClusterStateDelta, ComponentTemplate, CopyMove,
    DEFAULT_DATA_STREAM_TIMESTAMP_FIELD, DEFAULT_DISK_WATERMARK_FLOOD_STAGE,
    DEFAULT_DISK_WATERMARK_HIGH, DEFAULT_DISK_WATERMARK_LOW, DEFAULT_NUMBER_OF_REPLICAS,
    DEFAULT_NUMBER_OF_SHARDS, DEFAULT_REFRESH_INTERVAL_MS, DEFAULT_TOTAL_FIELDS_LIMIT,
    DISK_ENABLE_FOR_SINGLE_DATA_NODE, DISK_INCLUDE_RELOCATIONS, DISK_REROUTE_INTERVAL,
    DISK_THRESHOLD_ENABLED, DISK_USAGE_CUSTOM_KIND, DISK_WATERMARK_FLOOD_STAGE,
    DISK_WATERMARK_HIGH, DISK_WATERMARK_LOW, DataStreamMetadata, DataStreamSpec, DiskUsageLevel,
    DiskWatermarkValue, DiskWatermarks, DocMappingGroup, DynamicMappingMode, FieldMapping,
    FieldType, HISTORY_PLACEMENT_VERSION, INDEX_BALANCE_PLACEMENT_VERSION, IndexAllocation,
    IndexMapping, IndexMetadata, IndexSettings, IndexSettingsUpdate, IndexTemplate,
    IngestPipelineMetadata, JoinConfig, KnnCompressionLevel, KnnDataType, KnnEngine, KnnMethodName,
    KnnMethodParameters, KnnMethodSpec, KnnSpaceType, KnnVectorConfig, KnnVectorMode,
    LATEST_PLACEMENT_VERSION, LeaderStamp, LegacyIndexTemplate, LocalWalMetadataStore,
    MAX_CLUSTER_NODES, ML_ENCRYPTED_CREDENTIALS_ATTR, MappingGroupRejection,
    MappingRejectionReason, MappingRootUpdate, MetadataStore, MovePlanner, NodeDiskUsage,
    PLACEMENT_VERSION, PRIMARY_TERM_PLACEMENT_VERSION, PutMappingDelta, RESIZE_OWNER_CUSTOM_KIND,
    RESIZE_OWNER_PLACEMENT_VERSION, ResizeOwner, SHARD_PLACEMENT_VERSION,
    SHARD_SIZE_ROUNDING_BYTES, SPLIT_INDICES_ENABLED, STEP_ASIDE_PLACEMENT_VERSION, ShardRouting,
    ShardState, StateTransition, TemplateBody, VolumeDiskSpace, WalRecoveryStats,
    can_move_unit_copy, cluster_create_index_block, disk_usage_map, is_leader_only_custom_kind,
    node_supports_108_features, node_supports_110_features, node_supports_encrypted_ml_credentials,
    node_supports_semantic_options, patterns_actually_overlap, patterns_overlap,
    reported_placement_version, round_shard_size_up, should_split_new_index,
    should_split_new_index_with, stage_mapping_group, transient_create_index_block,
    validate_alias_name, wildcard_match,
};
pub use routing::{
    ShardMath, bit_mixer_mix64, calculate_partitioned_shard_id, calculate_shard_id,
    double_to_sortable_long, murmurhash3_x86_32, opensearch_routing_hash,
};
pub use security::{
    AccessHandle, AccessPolicy, DlsFilter, FieldMaskingRule, FlsPolicy, IndexRules,
    InternalSystemPrivilege, METADATA_FIELDS, MaskingAlgorithm, Principal, SecurityContext, Tenant,
    is_open_field_pattern, is_valid_field_pattern,
};
pub use simd::{SimdCaps, SimdLevel};
pub use thread_pool::{
    BoundedCpuPool, PoolConfig, PoolKind, PoolStats, TaskHandle, ThreadPoolRegistry,
    ThreadPoolRegistryConfig, WORKER_THREAD_STACK_SIZE,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-common";

/// Re-export SwissTable `HashMap` used for coarse Copy-on-Write metadata maps (zero `imbl` / MPL-2.0).
pub type CoarseMap<K, V> = hashbrown::HashMap<K, V>;
