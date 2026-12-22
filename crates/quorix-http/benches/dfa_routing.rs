//! Baseline Criterion benchmark for Priority Static OpenAPI DFA routing across static,
//! parameterized, meta-index, and `%2F`-encoded routes.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_http::router::{HttpMethod, PriorityDfaRouter};

fn bench_priority_dfa_routing(c: &mut Criterion) {
    let router = PriorityDfaRouter::new();
    let cases: &[(HttpMethod, &str)] = &[
        (HttpMethod::Get, "/"),
        (HttpMethod::Get, "/_cluster/health"),
        (HttpMethod::Post, "/_bulk"),
        (HttpMethod::Post, "/logs-2026/_search?size=20"),
        (HttpMethod::Put, "/orders/_doc/abc-123?if_seq_no=7"),
        (HttpMethod::Get, "/_all/_search"),
        (HttpMethod::Get, "/my%2Findex/_doc/doc%2F42"),
        (HttpMethod::Delete, "/temp-smoke-idx"),
    ];

    let mut group = c.benchmark_group("priority_dfa_routing");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(30);

    group.bench_function("route_mixed_8_requests", |b| {
        b.iter(|| {
            let mut matched = 0usize;
            for &(method, uri) in cases {
                let route = router
                    .match_route(black_box(method), black_box(uri))
                    .expect("route must match");
                matched = matched.wrapping_add(route.route.operation_id.len());
            }
            black_box(matched)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_priority_dfa_routing);
criterion_main!(benches);
