//! Integration tests of `quorix-agg`: one program, one module per topic.

mod advanced_bucket_aggs;
mod advanced_metrics_aggs;
mod agg_leftovers;
mod agg_once;
mod composite_wrapper_geo_buckets;
mod geo_point_aggs;
mod histogram_range_integration;
mod hot_path_100k;
mod joining_aggs;
mod metric_aggs_integration;
mod one_pass_parity;
mod parse_errors;
mod partial_aggs;
mod partial_rules;
mod pipeline_aggs;
mod scripted_aggs_integration;
mod sketches_integration;
mod star_tree_routing;
mod terms_10m_memory_proof;
mod terms_kway_merge;
mod value_sources;
mod wide_parity_rules;
