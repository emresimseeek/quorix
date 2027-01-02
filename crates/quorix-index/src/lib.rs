//! .qseg binary segments, docIdLock, _id Bloom, DWPT, SIMD-BP128, FST, BKD, and star_tree.

#![deny(unsafe_code)]

pub use arc_swap;

pub mod bkd;
pub mod block_join;
pub mod data_streams;
pub mod doc_values;
pub mod dwpt;
pub mod id_index;
pub mod index_sort;
pub mod lucene_shape;
pub mod mapping;
pub mod merge;
pub mod norms_positions;
pub mod postings;
pub mod qseg;
pub mod reader;
pub(crate) mod sidecar;
pub mod star_tree;
pub mod stored_fields;
pub mod templates;
pub mod term_dict;
pub mod thread_budget;
pub mod vectors;

pub use bkd::{
    BKD_1D_BYTES_PER_DIM, BKD_1D_NUM_DIMS, BKD_FIELD_DIR_ENTRY_LEN, BKD_FORMAT_VERSION,
    BKD_INNER_HEADER_LEN, BKD_INNER_NODE_LEN, BKD_KEY_BYTES_1D, BKD_KEY_BYTES_16, BKD_LEAF_ALIGN,
    BKD_LEAF_HEADER_LEN, BKD_SECTION_HEADER_LEN, BKD_SECTION_MAGIC, BkdError, BkdFieldBuilder,
    BkdFieldDirEntry, BkdFieldReader, BkdKeyKind, BkdLeafHeader, BkdNdFieldBuilder,
    BkdNdFieldReader, BkdNdKeyKind, BkdQueryStats, BkdRangeQuery, BkdRelation, BkdSectionHeader,
    BkdSectionReader, BkdSectionWriter, Coord2D, DEFAULT_MAX_POINTS_IN_LEAF, Envelope2D,
    GeoBoundingBox, Geometry, IpRange, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE, MIN_LONGITUDE,
    PointRelation, Polygon, Triangle2D, XyBoundingBox, decode_date_millis_key, decode_f32_ordered,
    decode_f64_key, decode_geo_point, decode_i64_key, decode_ip_key, decode_u64_key,
    decode_xy_point, dequantize_lat, dequantize_lon, encode_cidr_range, encode_date_millis_key,
    encode_f32_ordered, encode_f64_key, encode_geo_bbox_4d, encode_geo_point, encode_geometry_4d,
    encode_i64_key, encode_ip_key, encode_u64_key, encode_xy_bbox_4d, encode_xy_point, pack_4d_u32,
    parse_geojson, parse_wkt, point_in_polygon, point_in_ring, point_in_triangle,
    point_in_triangle_or_edge, point_on_segment, quantize_lat, quantize_lon, segments_intersect,
    shape_intersects_bbox, split_dateline_bbox, split_polygon_dateline, split_segment_dateline,
    tessellate_polygon, triangle_bbox_4d_geo, triangle_bbox_4d_xy, triangle_inside_bbox,
    triangle_intersects_bbox, unpack_4d_u32,
};
pub use block_join::{
    BLOCK_JOIN_BITSET_ALIGN, BLOCK_JOIN_BITSET_ALIGN_WORDS, BLOCK_JOIN_FLAG_HAS_SORT_SPEC,
    BLOCK_JOIN_FORMAT_VERSION, BLOCK_JOIN_HEADER_LEN, BLOCK_JOIN_KNOWN_FLAGS_MASK,
    BLOCK_JOIN_LEVEL_ENTRY_LEN, BLOCK_JOIN_MAGIC, BLOCK_JOIN_TRAILER_LEN, BlockJoinBlock,
    BlockJoinError, BlockJoinReader, BlockJoinWriter, ScopedBlockJoin, aligned_bitset_bytes,
};
pub use data_streams::{
    RolloverConditions, RolloverEvalResult, RolloverIndexStats, evaluate_rollover_conditions,
    format_backing_index_name, format_rollover_alias_index_name, is_valid_timestamp_i64,
    is_valid_timestamp_str, parse_byte_size, parse_duration_ms, validate_data_stream_template,
};
pub use doc_values::{
    BP128_CHUNKS_PER_BLOCK, ColumnBlockStream, ColumnKind, ColumnWriteStats, DOC_VALUES_ALIGN,
    DOC_VALUES_BLOCK_DOCS, DOC_VALUES_FORMAT_VERSION, DOC_VALUES_HEADER_LEN, DOC_VALUES_MAGIC,
    DocValuesError, DocValuesIter, DocValuesSectionHeader, DocValuesSectionReader,
    DocValuesSectionWriter, DocValuesWriteSummary, FIELD_COLUMN_DIR_ENTRY_LEN,
    FRONT_CODE_BLOCK_SIZE, FRONT_CODED_DICT_FORMAT_VERSION, FRONT_CODED_DICT_HEADER_LEN,
    FRONT_CODED_DICT_MAGIC, FieldColumnDirEntry, FrontCodedDict, FrontCodedDictBuilder,
    FrontCodedDictHeader, KeywordDictionary, MISSING_KEYWORD_ORDINAL,
    MULTI_VALUED_BLOCK_HEADER_LEN, MultiValuedBlockHeader, NUMERIC_BLOCK_HEADER_LEN,
    NumericBlockHeader, NumericColumnReader, NumericEncoding, NumericWindowBounds,
    ORDINAL_BLOCK_HEADER_LEN, OrdinalBlockHeader, OrdinalEncoding, PRESENCE_BITMAP_BYTES,
    PRESENCE_BITMAP_WORDS, PresenceBitmap, PresenceKind, PresenceSlice,
    SORTED_KEYWORD_FORMAT_VERSION, SORTED_KEYWORD_HEADER_LEN, SORTED_KEYWORD_MAGIC,
    SUB_BATCHES_PER_BLOCK, SortedKeywordColumnHeader, SortedKeywordColumnReader,
    SortedKeywordDictIter, TABLE_DICT_MAX_LEN, TwoBucketCounts, WindowRangeRelation,
    compute_i64_gcd_quotient_bounds, compute_u64_gcd_quotient_bounds, decode_doc_values_bytes,
    encode_front_coded_dict, gcd_u64, gcd_u128, maybe_compress_doc_values_zstd,
    padded_offset_table_bytes, table_dict_max_bit_width, valid_doc_mask_1024,
};
pub use dwpt::{
    BYTE4_TO_INT_LUT, BkdPointBuffer, CommittedWrite, ConcurrencyCheck,
    DEFAULT_FLUSH_THRESHOLD_RATIO, DEFAULT_MAX_ACTIVE_DWPTS, DEFAULT_VERSION_MAP_SHARDS,
    DeleteOpResult, DeleteResultKind, DocOpType, DocValuesColumn, DwptBuffer, DwptDocument,
    DwptFieldKind, DwptFieldValue, DwptFlushSink, DwptPool, DwptPoolConfig, DwptPoolStats,
    FieldBuffer, FielddataFilter, FlushedSegmentInfo, IndexOpResult, IndexResultKind,
    KeywordDocValues, LiveVersionEntry, LiveVersionMap, MAX_VERSION_MAP_SHARDS,
    NORMS_DIR_ENTRY_LEN, NORMS_HEADER_LEN, NORMS_SECTION_MAGIC, NORMS_SECTION_VERSION,
    NodeFlushPermit, NodeWriteBudget, NormsSectionReader, NumericDocValues, PublishedIdLookup,
    PublishedVersion, QsegFlushSink, QsfzSectionReader, ReplicatedStamp, ResolvedRealtimeRead,
    SMALL_FLOAT_MAX_INT4, SMALL_FLOAT_NUM_FREE_VALUES,
    STORED_FIELDS_HEADER_LEN as DWPT_STORED_FIELDS_HEADER_LEN, STORED_FIELDS_LZ4_MAGIC,
    STORED_FIELDS_LZ4_VERSION, STORED_FIELDS_SECTION_MAGIC, STORED_FIELDS_SECTION_VERSION,
    STORED_FIELDS_ZSTD_BLOCK_TARGET_BYTES, STORED_FIELDS_ZSTD_LEVEL, STORED_FIELDS_ZSTD_MAGIC,
    SaytSubfieldConfig, SegmentSwap, StoredFieldsSectionReader, StoredSourceArena, TermDecodeEvent,
    TermDictArena, TermEntry, TextFieldOptions, TombstoneRef, VersionMapCounts, VersionType,
    WriteScope, build_qseg_writer, byte4_to_int, decode_norms_bytes, encode_norms_section,
    encode_stored_fields_lz4, encode_stored_fields_qstf, encode_stored_fields_qstf_shared,
    encode_stored_fields_section, encode_stored_fields_zstd, int_to_byte4,
    maybe_compress_norms_zstd,
};
pub use id_index::{
    AtomicSummaryBloom, BLOOM_BLOCK_BITS, BLOOM_BLOCK_BYTES, BloomBlock,
    DEFAULT_BLOOM_BITS_PER_KEY, DEFAULT_DOC_LOCK_STRIPES, DocIdLockGuard, DocIdLockTable,
    DocIdMultiLockGuard, DocumentId, FLAKE_ID_BYTES, FLAKE_ID_ENCODED_LEN, FlakeId,
    FlakeIdGenerator, ID_ENTRY_WIRE_LEN, ID_PRIMARY_INDEX_FORMAT_VERSION,
    ID_PRIMARY_INDEX_HEADER_LEN, ID_PRIMARY_INDEX_MAGIC, IdEntry, IdIndexError, IdLookupResult,
    IdPrimaryIndexHeader, IdPrimaryIndexIter, IdPrimaryIndexReader, IdPrimaryIndexWriter,
    IdWritePath, IdWriteResolution, MAX_DOC_LOCK_STRIPES, SBBF_SALT, SortedIdTable,
    SplitBlockBloomBuilder, SplitBlockBloomFilter, SplitBlockBloomView, hash_doc_id,
};
pub use index_sort::{
    EarlyTermScanResult, IndexSortField as SegmentIndexSortField, IndexSortMissing, IndexSortMode,
    IndexSortOrder, IndexSortPlan, IndexSortSpec, SortKeyValue, SortedMergeUnit,
    compare_sort_key_slices, compare_sort_values, compute_block_join_sort_permutation,
    compute_doc_sort_permutation, kway_merge_sorted_units, remap_parent_bitset,
    sort_keys_from_qseg,
};
pub use mapping::{
    BulkDocOutcome, BulkMappingBatchResult, COMPLETION_CONTEXT_SEP, COMPLETION_FLAG_HAS_EARLIER,
    COMPLETION_FLAG_PLAIN, COMPLETION_LEAF_CTX_BYTE, COMPLETION_LEAF_PLAIN_BYTE,
    COMPLETION_LEAF_TAG, COMPLETION_SUMMARY_FANOUT, COMPLETION_SUMMARY_MAX_LEVEL,
    COMPLETION_TOKEN_SEP, CompletionContextDef, CompletionContextKind, CompletionSummaryBuilder,
    CompletionTerm, DEFAULT_GEO_CONTEXT_PRECISION, DEFAULT_KEYWORD_IGNORE_ABOVE,
    DecodedCompletionLeaf, DecodedCompletionSummary, DerivedFieldSpec, DerivedFieldType,
    DerivedParamValue, DerivedScriptDef, FAST_PHRASE_SUFFIX, FIELD_META_PARAMS, FieldIdRegistry,
    FieldParams, FreqFilter, INDEX_COMPLETION_SUFFIX, INDEX_PREFIX_SUFFIX, IndexOptionsLevel,
    LocalZone, MAX_JSON_DEPTH, MappedFieldValue, MappedValue, MappingEngine, MappingScratch,
    PrefixConfig, PreparedDocument, RangeBoundsSpec, SearchAsYouTypeTokens, SemVer, SimilarityKind,
    SimilaritySpec, apply_normalizer_filters, collect_semantic_info_paths, commit_dynamic_mapping,
    common_prefix_bytes, compare_semver, completion_contexts, completion_leaf_order_and_weight,
    completion_leaf_weight, completion_max_input_length, completion_preserve_position_increments,
    completion_preserve_separators, completion_term_input, date_text_failure, days_from_civil,
    days_in_month, decode_base64_rfc4648, decode_completion_leaf, decode_completion_leaf_suffix,
    decode_completion_summary, decode_completion_term, decode_scaled_float, encode_completion_leaf,
    encode_completion_summary, encode_completion_term, encode_scaled_float,
    encode_summary_seek_key, encode_version_sortable, escape_completion_bytes,
    extract_wildcard_trigrams, field_date_format, field_max_shingle_size, field_normalizer,
    field_normalizer_filters, field_params, field_search_analyzer, field_search_quote_analyzer,
    field_term_vector, format_epoch_millis_at_offset, format_epoch_millis_in_zone,
    format_epoch_millis_with_format, format_epoch_nanos_at_offset, format_epoch_nanos_in_zone,
    generate_search_as_you_type_tokens, generate_search_as_you_type_tokens_from_words,
    geohash_bounds, geohash_center, geohash_encode, geohash_levels_for_meters, geohash_neighbors,
    has_positions, is_default_dynamic_date, is_flat_object_ancestor, is_hidden_text_subfield,
    is_leap_year, is_range_field_type, is_readable_date_format, java_zone_id,
    join_completion_tokens, mapping_has_semantic_fields, mapping_has_semantic_skip_existing,
    mapping_with_normalizer_filters, next_byte_prefix, normalize_keyword_query_value,
    parse_create_index_mapping, parse_create_index_mapping_from_template,
    parse_create_index_mapping_lenient, parse_date_format_bounds, parse_date_literal_bounds,
    parse_date_nanos, parse_date_with_format, parse_derived_mappings_from_body,
    parse_distance_meters, parse_explicit_date_epoch_millis, parse_explicit_date_str,
    parse_lat_lon, parse_mapping_body, parse_model_selection_value, parse_put_mapping_delta,
    parse_put_mapping_delta_with_knn, parse_semver, parse_slash_date,
    parse_strict_date_optional_time, prepare_and_commit_bulk_batch, push_escaped_terminated,
    quantize_half_float, raw_field_type_from_str, read_escaped_terminated,
    render_index_mapping_response, render_mapping_json, render_mapping_json_with_analyzers,
    resolve_field_alias, resolve_field_similarities, scaled_float_cursor_long,
    semantic_chunking_enabled, semantic_chunking_json, semantic_dense_config_json,
    semantic_info_field_name, semantic_info_field_path, semantic_model_id,
    semantic_model_selection_json, semantic_raw_field_type, semantic_raw_field_type_str,
    semantic_search_analyzer, semantic_search_model_id, semantic_skip_existing,
    semantic_sparse_config_json, split_escaped_terminated, text_field_options,
    unescape_completion_bytes, unknown_date_pattern_letter, validate_base64_rfc4648,
    validate_similarity_settings, with_document_id,
};
pub use merge::{
    ActiveSegmentSnapshot, BACKGROUND_MAX_MERGED_SEGMENT_BYTES, BACKGROUND_MERGE_PARALLELISM,
    BACKGROUND_SEGMENTS_PER_TIER, CompactionOptions, CompactionResult, DEFAULT_DELETES_PCT_ALLOWED,
    DEFAULT_FLOOR_SEGMENT_BYTES, DEFAULT_MAX_MERGE_AT_ONCE, DEFAULT_MAX_MERGED_SEGMENT_BYTES,
    DEFAULT_RECLAIM_DELETES_WEIGHT, DEFAULT_SEGMENTS_PER_TIER, DEL_DENSE_ALIGN_BYTES,
    DEL_DENSE_ALIGN_WORDS, DEL_FILENAME_PREFIX, DEL_FILENAME_SUFFIX, DEL_FORMAT_VERSION,
    DEL_HEADER_LEN, DEL_MAGIC, DEL_MIN_FILE_LEN, DEL_SPARSE_THRESHOLD_DENOM,
    DEL_TEMP_FILENAME_SUFFIX, DEL_TRAILER_LEN, DELETED_DOC_ID, DelAwareSegmentVerifier,
    DelEncoding, DelError, DelHeader, DelWriteSummary, DeleteApplyOutcome, DocIdRemap,
    DrainApplyReport, LiveDocs, MAX_DEL_FILE_BYTES, MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
    MergeCandidate, MergeDeleteQueue, MergeDeleteQueueStats, MergeExecutionReport, MergeId,
    MergePoolHandle, MergeSectionTimings, MergeSegmentInput, OrphanCleanupReport, SegmentMergeInfo,
    ShardMergeCoordinator, TieredMergeConfig, TieredMergePolicy,
    background_max_merged_segment_bytes, cleanup_orphaned_merge_artifacts, compact_segments,
    compact_segments_on_pool, compact_segments_sorted, del_filename, del_temp_filename,
    dense_payload_bytes, parse_del_filename, select_del_encoding,
};
pub use norms_positions::{
    IndexOptions, NORMS_ALIGN_BYTES, NORMS_FIELD_ENTRY_LEN, NORMS_V1_HEADER_LEN, NORMS_V1_MAGIC,
    NORMS_V1_VERSION, NormsError, NormsFieldEntry, NormsHeader, NormsReader, NormsWriter,
    POSITIONS_HEADER_LEN, POSITIONS_SECTION_MAGIC, POSITIONS_SECTION_VERSION, PositionOccurrence,
    PositionsError, PositionsHeader, PositionsReader, PositionsSectionReader,
    PositionsSectionWriter, TermPositionsMeta, compute_effective_length,
    compute_effective_length_from_stream, decode_positions_bytes, encode_doc_length_norm,
    maybe_compress_positions_zstd,
};
pub use postings::{
    BLOCK_FLAG_ALL_TF_ONE, BLOCK_FLAG_HAS_FREQS, BLOCK_LEN, BLOCK_TAG_MASK, BLOCK_TAG_SIMD_BP128,
    BLOCK_TAG_SPARSE_WEIGHT, BLOCK_TAG_VINT_TAIL, BYTE1_LOG2_MAX, BYTE1_LOG2_MIN, Bp128Codec,
    Bp128Error, CONTAINER_MODE_DENSE_BITSET, CONTAINER_MODE_POSTINGS,
    CONTAINER_MODE_SPARSE_WEIGHT_1B, CONTAINER_MODE_SPARSE_WEIGHT_2B, DEFAULT_DENSE_CHUNK_MIN_DOCS,
    DEFAULT_DENSE_MIN_DOC_FREQ, DENSE_BITSET_FORMAT_VERSION, DENSE_BITSET_HEADER_LEN,
    DENSE_BITSET_MAGIC, DENSE_CHUNK_BYTES, DENSE_CHUNK_DIR_ENTRY_LEN, DENSE_CHUNK_DOCS,
    DENSE_CHUNK_FLAG_ALL_SET, DENSE_CHUNK_FLAGS_KNOWN_MASK, DENSE_CHUNK_SHIFT,
    DENSE_CHUNK_TF_HEADER_LEN, DENSE_CHUNK_WORDS, DENSE_FLAG_ALL_TF_ONE, DENSE_FLAG_HAS_FREQS,
    DENSE_FLAGS_KNOWN_MASK, DENSE_WINDOW_BYTES, DENSE_WINDOW_DOCS, DENSE_WINDOW_WORDS,
    DENSE_WINDOWS_PER_CHUNK, DenseBitsetConfig, DenseBitsetCursor, DenseBitsetHeader,
    DenseBitsetReader, DenseChunkDirEntry, FEATURE_MAX_CODE, FP16_MAX_FINITE_CODE,
    FP16_MIN_POS_CODE, Impact, ImpactError, ImpactFrontier, L0SkipEntry, L1_SUPERBLOCK_BLOCKS,
    L1_SUPERBLOCK_DOCS, L1SkipEntry, MAX_BIT_WIDTH, MAX_DOC_ID, MAX_ENCODED_BYTES,
    MAX_IMPACT_FRONTIER_LEN, MAX_VARINT_U32_LEN, MAX_VARINT_U64_LEN, NO_MORE_DOCS,
    POSTINGS_BLOCK_ALIGN, PostingInput, PostingsCursor, PostingsError, PostingsSectionReader,
    PostingsSectionWriter, QUADS_PER_BLOCK, SIMD_BLOCK_HEADER_LEN, SKIP_FORMAT_VERSION,
    SKIP_HEADER_LEN, SPARSE_WEIGHT_FLAG_BYTE1, SPARSE_WEIGHT_FLAG_BYTE2, SkipBlockRecord,
    SkipListError, SkipListReader, SkipWindow, SparsePostingInput, SparsePostingsCursor,
    SparseWeightError, SparseWeightQuant, SuperblockWindow, TermPostingCursor, TermPostingMeta,
    TfBlockHeader, VINT_TAIL_RESERVED_MASK, VarintError, VintTailDecoded, decode_feature_code,
    decode_varint_u32, decode_varint_u64, decode_vint_tail, dequantize_weight_f16,
    dequantize_weight_u8, encode_dense_bitset, encode_dense_bitset_into, encode_feature_code,
    encode_skip_list, encode_varint_u32, encode_varint_u64, encode_vint_tail, encoded_bytes,
    encoded_varint_u32_len, encoded_varint_u64_len, quantize_weight_f16, quantize_weight_u8,
    validate_sparse_weight,
};
pub use qseg::{
    CODEC_FLAG_LZ4, CODEC_FLAG_NONE, CODEC_FLAG_SORTED, CODEC_FLAG_ZSTD, FieldBm25Stats,
    FieldInfoEntry, FieldInfosProto, FieldMinMaxStats, IndexSortField, KNOWN_CODEC_FLAGS_MASK,
    MAX_QSEG_DOC_COUNT, MAX_QSEG_FOOTER_LEN, QSEG_FILENAME_PREFIX, QSEG_FILENAME_SUFFIX,
    QSEG_FOOTER_ALIGN, QSEG_FORMAT_VERSION, QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_MIN_BUNDLE_LEN,
    QSEG_SECTION_ALIGN, QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC, QsegError, QsegReader,
    QsegWriteSummary, QsegWriter, SECTION_COPY_BUF_BYTES, SectionEntry, SectionFile, SectionKind,
    SegmentFooterProto, SegmentHeader, SegmentTrailer, TempFileGuard, decode_field_infos,
    decode_segment_footer, encode_field_infos, encode_segment_footer, parse_qseg_filename,
    qseg_filename, temp_section_path, verify_file_xxh3_128_streaming,
};
pub use quorix_vector::{
    HnswThreadBudget, HnswThreadPermit, KnnCacheKey, KnnCacheStats, KnnCircuitBreakerConfig,
    KnnEntryBreakdown, KnnGraphCache, KnnGraphPin, KnnIndexCacheStats,
    VectorError as KnnVectorError, default_knn_index_thread_qty, parse_knn_memory_limit,
};
pub use reader::{
    DlsBitsetProvider, MaskedDict, MaskedDictCache, MemoryColumn, OverlayColumn, OverlaySegment,
    QsegSegmentReader, ScopedBkdNdReader, ScopedBkdReader, ScopedDenseBitset, ScopedDocValues,
    ScopedIdIndex, ScopedIdIndexIter, ScopedPositions, ScopedPositionsReader, ScopedPostingCursor,
    ScopedPostings, ScopedSparsePostingCursor, ScopedStarTree, ScopedTermDict, ScopedTermDictIter,
    ScopedVectorReader, SegmentReader, ShardReaderManager, ShardReaderPinSet, ShardReaderSnapshot,
    SnapshotGuard, SnapshotSegment, ValueMask,
};
pub use star_tree::{
    DEFAULT_STAR_TREE_MAX_LEAF_DOCS, DEFAULT_STAR_TREE_NAME, DateCalendarGranularity,
    STAR_NODE_ORD, STAR_TREE_ALIGN, STAR_TREE_FORMAT_VERSION, STAR_TREE_MAGIC,
    STAR_TREE_NODE_DEFAULT, STAR_TREE_NODE_LEAF, STAR_TREE_NODE_LEN, STAR_TREE_NODE_STAR,
    STAR_TREE_NONE_IDX, STAR_TREE_SECTION_HEADER_LEN, STAR_TREE_TRAILER_LEN, StarTreeBuildOutput,
    StarTreeBuilder, StarTreeConfig, StarTreeDateBucket, StarTreeDimFilter, StarTreeDimValue,
    StarTreeDimValueRef, StarTreeDimensionKind, StarTreeDimensionSpec, StarTreeError,
    StarTreeEvalStats, StarTreeHeader, StarTreeMetricAgg, StarTreeMetricKind, StarTreeMetricSpec,
    StarTreeMetrics, StarTreeNode, StarTreeReader, StarTreeSectionHeader, StarTreeTermBucket,
    civil_from_days,
};
pub use stored_fields::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES,
    DEFAULT_LZ4_DICT_BYTES, DEFAULT_LZ4_DICT_MIN_RAW_BYTES, DEFAULT_LZ4_DICT_TRAINING_BYTES,
    DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES, DEFAULT_STORED_BLOCK_TARGET_BYTES,
    DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES, DEFAULT_ZSTD_DICT_BYTES, DEFAULT_ZSTD_DICT_LEVEL,
    DEFAULT_ZSTD_DICT_MAX_SAMPLES, DEFAULT_ZSTD_DICT_MIN_RAW_BYTES,
    DEFAULT_ZSTD_DICT_TRAINING_BYTES, DEFAULT_ZSTD_LEVEL, FLUSH_ZSTD_DICT_LEVEL,
    MAX_ZSTD_DICT_BYTES, MERGE_ZSTD_DICT_LEVEL, SOURCE_CODEC_ABSENT, SOURCE_CODEC_RAW_UTF8,
    STORED_FIELDS_FORMAT_VERSION, STORED_FIELDS_HEADER_LEN, STORED_FIELDS_MAGIC, SourceCodecTag,
    StoredCompressionCodec, StoredFetchStats, StoredFieldsConfig, StoredFieldsError,
    StoredFieldsHeader, StoredFieldsIndex, StoredFieldsReader, StoredFieldsWriter,
    ZSTD_DICT_HEADER_LEN, for_each_source_in_section,
};
pub use templates::{
    IndicesOptions, ResolvedTarget, ResolvedTemplate, TargetOptions, deep_merge_json_objects,
    flatten_index_settings, merge_create_index_body, nest_settings, resolve_composable,
    resolve_delete_targets, resolve_indices_with, resolve_targets, resolve_template, setting_text,
};
pub use term_dict::{
    DEFAULT_MAX_BLOCK_TERMS, DEFAULT_MIN_BLOCK_TERMS, FieldTermDictReader, FieldTermStats,
    FieldWriteSummary, KNOWN_TERM_FLAGS_MASK, TERM_DICT_BLOCK_ALIGN, TERM_DICT_DIR_ENTRY_LEN,
    TERM_DICT_FORMAT_VERSION, TERM_DICT_HEADER_LEN, TERM_DICT_MAGIC, TERM_FLAG_HAS_FREQS,
    TERM_FLAG_HAS_OFFSETS, TERM_FLAG_HAS_POSITIONS, TermDictCaches, TermDictConfig, TermDictError,
    TermDictFieldDirEntry, TermDictFieldWriter, TermDictHeader, TermDictIter,
    TermDictSectionReader, TermDictSectionWriter, TermDictWriteSummary, TermMeta,
};
pub use thread_budget::{ThreadBudget, ThreadPermits};
pub use vectors::{
    BinaryHammingFieldReader, FlatFastScanFieldReader, HnswFieldReader, OnDiskQvecFieldRef,
    QsegAndQvecIntegrityVerifier, VECTOR_FIELD_ENTRY_LEN, VECTOR_SECTION_ALIGN,
    VECTOR_SECTION_FORMAT_VERSION, VECTOR_SECTION_HEADER_LEN, VECTOR_SECTION_MAGIC,
    VECTOR_SECTION_TRAILER_LEN, VectorLayoutKind, VectorSectionError, VectorSectionReader,
    VectorSectionWriter, qvec_filename,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-index";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_analysis::CRATE_NAME,
    quorix_vector::CRATE_NAME,
];
