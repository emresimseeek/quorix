//! Integration tests of `quorix-search`: one program, one module per topic.

mod adaptive_sorted_range;
mod async_search;
mod completion_parity;
mod derived_fields;
mod explain_join;
mod explain_sltr;
mod explain_span;
mod fetch_multifield_script_refs;
mod fgac_7_channels_adversarial;
mod geo_queries_and_sort;
mod hybrid_search;
mod masked_doc_values;
mod multi_segment_perf_parity;
mod numeric_sort_pruning;
mod pit_and_scroll;
mod reindex_by_query;
mod remote_https;
mod script_fields_and_sort;
mod search_coordinator;
mod search_pipeline;
mod suggesters_and_percolator;
mod tasks_and_cancel;
