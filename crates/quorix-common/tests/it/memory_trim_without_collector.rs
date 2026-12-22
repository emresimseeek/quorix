//! This program never installs a collector, so the process-wide state stays untouched.

use quorix_common::memory_trim::{
    collect_now, collect_requested, collector_installed, request_collect, run_requested_collect,
};

#[test]
fn without_collector_requests_are_noops() {
    assert!(!collector_installed());
    assert_eq!(request_collect(), None);
    assert!(!collect_requested());
    assert!(!run_requested_collect());
    collect_now();
}
