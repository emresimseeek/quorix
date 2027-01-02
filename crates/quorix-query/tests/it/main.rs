//! Integration tests of `quorix-query`: one program, one module per topic.

mod automaton_term_queries;
mod bm25_parity;
mod bmw_maxscore;
mod compound_function_score;
mod derived_and_source;
mod fast_filter_parity;
mod geo_point_queries;
mod highlighters;
mod hot_path_100k;
mod hybrid_query;
mod intervals_engine;
mod joining_queries;
mod knn_filtered;
mod micro_batch_primitives;
mod multi_field_queries;
mod neural_query;
mod neural_sparse;
mod phrase_queries;
mod query_dsl_cbo_exec;
mod query_string_infix_star;
mod query_string_parsers;
mod script_exec_integration;
mod span_queries;
mod specialized_queries;
