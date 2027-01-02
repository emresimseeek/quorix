//! OpenSearch 3.10.1 Dynamic Mapping engine, explicit mapping schema parser/validator/renderer,
//! zero-dependency ISO-8601 date parser, deterministic [`FieldIdRegistry`], and `MetadataStore`
//! `PutMappingDelta` commit helpers.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero hot-path JSON DOM allocations.

#![deny(unsafe_code)]

pub mod codecs;
pub mod completion;
pub mod completion_index;
pub mod derived;
pub mod engine;
pub mod geo_point;
mod join;
mod percolator_fields;
pub mod schema;
pub mod semantic;
mod shape_field;
pub mod text_params;
mod value_error;

use quorix_common::dates::date_pattern;
pub use quorix_common::dates::{date, date_format_check};

pub use codecs::{
    RangeBoundsSpec, SearchAsYouTypeTokens, SemVer, compare_semver, decode_base64_rfc4648,
    decode_scaled_float, encode_scaled_float, encode_version_sortable, extract_wildcard_trigrams,
    generate_search_as_you_type_tokens, generate_search_as_you_type_tokens_from_words,
    is_flat_object_ancestor, is_range_field_type, parse_date_nanos, parse_semver,
    quantize_half_float, resolve_field_alias, scaled_float_cursor_long, validate_base64_rfc4648,
};

pub use completion::{
    CompletionContextDef, CompletionContextKind, CompletionTerm, DEFAULT_GEO_CONTEXT_PRECISION,
    completion_contexts, completion_max_input_length, completion_preserve_position_increments,
    completion_preserve_separators, completion_term_input, decode_completion_term,
    encode_completion_term, geohash_bounds, geohash_center, geohash_encode,
    geohash_levels_for_meters, geohash_neighbors, parse_distance_meters, parse_lat_lon,
};
pub use completion_index::{
    COMPLETION_CONTEXT_SEP, COMPLETION_FLAG_HAS_EARLIER, COMPLETION_FLAG_PLAIN,
    COMPLETION_LEAF_CTX_BYTE, COMPLETION_LEAF_PLAIN_BYTE, COMPLETION_LEAF_TAG,
    COMPLETION_SUMMARY_FANOUT, COMPLETION_SUMMARY_MAX_LEVEL, COMPLETION_TOKEN_SEP,
    CompletionSummaryBuilder, DecodedCompletionLeaf, DecodedCompletionSummary, common_prefix_bytes,
    completion_leaf_order_and_weight, completion_leaf_weight, decode_completion_leaf,
    decode_completion_leaf_suffix, decode_completion_summary, encode_completion_leaf,
    encode_completion_summary, encode_summary_seek_key, escape_completion_bytes,
    join_completion_tokens, next_byte_prefix, push_escaped_terminated, read_escaped_terminated,
    split_escaped_terminated, unescape_completion_bytes,
};

pub use date_pattern::{
    LocalZone, date_text_failure, format_epoch_millis_at_offset, format_epoch_millis_in_zone,
    format_epoch_nanos_at_offset, format_epoch_nanos_in_zone, is_readable_date_format,
    java_zone_id, parse_date_format_bounds, unknown_date_pattern_letter,
};

pub use date::{
    days_from_civil, days_in_month, format_epoch_millis_with_format, format_has_epoch_millis,
    format_has_epoch_second, is_default_dynamic_date, is_leap_year, parse_date_literal_bounds,
    parse_date_with_format, parse_explicit_date_epoch_millis, parse_explicit_date_str,
    parse_slash_date, parse_strict_date_optional_time, parse_strict_iso_date,
};
pub use derived::{
    DerivedFieldSpec, DerivedFieldType, DerivedParamValue, DerivedScriptDef,
    parse_derived_mappings_from_body,
};
pub use engine::{
    BulkDocOutcome, BulkMappingBatchResult, DEFAULT_KEYWORD_IGNORE_ABOVE, FieldIdRegistry,
    MAX_JSON_DEPTH, MappedFieldValue, MappedValue, MappingEngine, MappingScratch, PreparedDocument,
    commit_dynamic_mapping, prepare_and_commit_bulk_batch,
};
pub use schema::{
    FIELD_META_DATE_FORMAT, FIELD_META_NORMALIZER, FIELD_META_SEARCH_ANALYZER,
    FIELD_META_SEARCH_QUOTE_ANALYZER, apply_normalizer_filters, field_date_format,
    field_max_shingle_size, field_normalizer, field_normalizer_filters, field_search_analyzer,
    field_search_quote_analyzer, field_term_vector, mapping_with_normalizer_filters,
    normalize_keyword_query_value, parse_create_index_mapping,
    parse_create_index_mapping_from_template, parse_create_index_mapping_lenient,
    parse_mapping_body, parse_put_mapping_delta, parse_put_mapping_delta_with_knn,
    render_index_mapping_response, render_mapping_json, render_mapping_json_with_analyzers,
    validate_template_mapping_dates,
};
pub use semantic::{
    DEFAULT_FIXED_CHAR_LIMIT, DEFAULT_MAX_CHUNK_LIMIT, DEFAULT_SEMANTIC_INFO_SUFFIX,
    DISABLED_MAX_CHUNK_LIMIT, FIELD_META_SEMANTIC_CHUNKING, FIELD_META_SEMANTIC_DENSE_CONFIG,
    FIELD_META_SEMANTIC_INFO_FIELD_NAME, FIELD_META_SEMANTIC_MODEL_ID,
    FIELD_META_SEMANTIC_MODEL_SELECTION, FIELD_META_SEMANTIC_RAW_FIELD_TYPE,
    FIELD_META_SEMANTIC_SEARCH_ANALYZER, FIELD_META_SEMANTIC_SEARCH_MODEL_ID,
    FIELD_META_SEMANTIC_SKIP_EXISTING, FIELD_META_SEMANTIC_SPARSE_CONFIG,
    SUPPORTED_LANGUAGE_OPTIONS, SUPPORTED_MODEL_TYPES, SUPPORTED_PRUNE_TYPES,
    SUPPORTED_RAW_FIELD_TYPES, collect_semantic_info_paths, mapping_has_semantic_fields,
    mapping_has_semantic_skip_existing, parse_model_selection_value, raw_field_type_from_str,
    semantic_chunking_enabled, semantic_chunking_json, semantic_dense_config_json,
    semantic_info_field_name, semantic_info_field_path, semantic_model_id,
    semantic_model_selection_json, semantic_raw_field_type, semantic_raw_field_type_str,
    semantic_search_analyzer, semantic_search_model_id, semantic_skip_existing,
    semantic_sparse_config_json,
};
pub use text_params::{
    FAST_PHRASE_SUFFIX, FIELD_META_PARAMS, FieldParams, FreqFilter, INDEX_COMPLETION_SUFFIX,
    INDEX_PREFIX_SUFFIX, IndexOptionsLevel, PrefixConfig, SimilarityKind, SimilaritySpec,
    field_params, has_positions, is_hidden_text_subfield, resolve_field_similarities,
    text_field_options, validate_similarity_settings,
};
pub use value_error::with_document_id;
