//! Integration tests of `quorix-conformance`: one program, one module per topic.

#![recursion_limit = "1024"]

mod dashboards_e2e;
mod differential_golden;
mod dst_soak;
mod failover_remote_dst;
mod live_opensearch_diff_parity;
mod log_shippers_e2e;
mod official_clients;
mod osb_vectorsearch;
mod osb_workloads_live;
mod osb_workloads_parity;
mod painless_conformance;
mod raft_dst;
mod rest_api_spec_414;
mod rolling_upgrade;
mod route_inventory;
mod scheduler_dst;
mod security_audit;
mod security_conformance;
mod shippers_e2e;
mod spec_stories_329;
mod sql_ppl_conformance;
mod tier2_chaos;
mod vector_conformance;
mod yaml_conformance_core;
mod yaml_conformance_extended;
