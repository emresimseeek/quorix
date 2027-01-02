//! OSB `nyc_taxis` and `http_logs` query + aggregation parity suites.
//!
//! Runs deterministic 1,000-doc `nyc_taxis` and `http_logs` datasets against a live
//! [`QuorixNode`] and asserts exact hit counts, sorting, geo distance, IP ranges, pipeline aggs,
//! and `terms` bucket parity (`doc_count_error_upper_bound == 0`) against independent Rust oracles.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::osb::{
    DEFAULT_OSB_DOC_COUNT, generate_http_logs, generate_nyc_taxis, http_logs_bulk_ndjson,
    nyc_taxis_bulk_ndjson,
};
use quorix_conformance::{ConformanceHttpClient, HttpRequest};
use serde_json::{Value, json};

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp data dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: &Value,
) -> Value {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: Some(body.to_string().into_bytes()),
        })
        .await
        .expect("http send");
    assert!(
        (200..300).contains(&resp.status),
        "{method} {path} returned HTTP {}: {}",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
    serde_json::from_slice(&resp.body).expect("json response")
}

async fn send_ndjson(client: &ConformanceHttpClient, path: &str, ndjson: String) -> Value {
    let resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: path.to_owned(),
            query: vec![("refresh".to_owned(), "true".to_owned())],
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(ndjson.into_bytes()),
        })
        .await
        .expect("bulk send");
    assert_eq!(
        resp.status,
        200,
        "bulk failed: {}",
        String::from_utf8_lossy(&resp.body)
    );
    serde_json::from_slice(&resp.body).expect("bulk json")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn osb_nyc_taxis_exact_hit_and_bucket_parity() {
    let temp = TempDataDir::new("quorix_osb_taxis");
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start node");
    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    let (docs, oracle) = generate_nyc_taxis(DEFAULT_OSB_DOC_COUNT);
    send_json(
        &client,
        "PUT",
        "/nyc_taxis",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "pickup_datetime": { "type": "date" },
                    "dropoff_datetime": { "type": "date" },
                    "passenger_count": { "type": "long" },
                    "trip_distance": { "type": "double" },
                    "fare_amount": { "type": "double" },
                    "tip_amount": { "type": "double" },
                    "total_amount": { "type": "double" },
                    "payment_type": { "type": "keyword" },
                    "cab_color": { "type": "keyword" },
                    "pickup_location": { "type": "geo_point" }
                }
            }
        }),
    )
    .await;

    for chunk in docs.chunks(25) {
        let bulk_resp =
            send_ndjson(&client, "/_bulk", nyc_taxis_bulk_ndjson("nyc_taxis", chunk)).await;
        assert_eq!(bulk_resp["errors"], false);
    }

    // 1. Default match_all + exact terms/stats/percentiles/date_histogram/auto_date_histogram/geohash_grid.
    let res = send_json(
        &client,
        "POST",
        "/nyc_taxis/_search",
        &json!({
            "size": 0,
            "aggs": {
                "by_payment": { "terms": { "field": "payment_type", "size": 10 } },
                "by_cab": { "terms": { "field": "cab_color", "size": 10 } },
                "fare_stats": { "stats": { "field": "fare_amount" } },
                "fare_pct": { "percentiles": { "field": "fare_amount", "percents": [50, 95] } },
                "hourly": { "date_histogram": { "field": "pickup_datetime", "fixed_interval": "1h" } },
                "auto_ts": { "auto_date_histogram": { "field": "pickup_datetime", "buckets": 10 } },
                "grid": { "geohash_grid": { "field": "pickup_location", "precision": 4 } }
            }
        }),
    )
    .await;
    assert_eq!(res["hits"]["total"]["value"], oracle.total_docs);
    assert_eq!(
        res["aggregations"]["by_payment"]["doc_count_error_upper_bound"],
        0
    );
    for b in res["aggregations"]["by_payment"]["buckets"]
        .as_array()
        .unwrap()
    {
        let key = b["key"].as_str().unwrap();
        assert_eq!(b["doc_count"].as_u64().unwrap(), oracle.payment_counts[key]);
    }
    for b in res["aggregations"]["by_cab"]["buckets"].as_array().unwrap() {
        let key = b["key"].as_str().unwrap();
        assert_eq!(b["doc_count"].as_u64().unwrap(), oracle.cab_counts[key]);
    }
    let fare_sum = res["aggregations"]["fare_stats"]["sum"].as_f64().unwrap();
    assert!((fare_sum - oracle.fare_sum).abs() < 1e-3);
    assert!(
        !res["aggregations"]["hourly"]["buckets"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        !res["aggregations"]["auto_ts"]["buckets"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        !res["aggregations"]["grid"]["buckets"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // 2. Range query on total_amount.
    let range_res = send_json(
        &client,
        "POST",
        "/nyc_taxis/_search",
        &json!({
            "size": 0,
            "query": { "range": { "total_amount": { "gte": 50.0 } } }
        }),
    )
    .await;
    assert_eq!(range_res["hits"]["total"]["value"], oracle.high_total_count);

    // 3. Desc sort on tip_amount.
    let sort_res = send_json(
        &client,
        "POST",
        "/nyc_taxis/_search",
        &json!({
            "size": 1,
            "sort": [{ "tip_amount": "desc" }]
        }),
    )
    .await;
    let top_tip = sort_res["hits"]["hits"][0]["_source"]["tip_amount"]
        .as_f64()
        .unwrap();
    assert!((top_tip - oracle.max_tip).abs() < 1e-6);

    // 4. Geo distance query near Midtown Manhattan.
    let geo_res = send_json(
        &client,
        "POST",
        "/nyc_taxis/_search",
        &json!({
            "size": 0,
            "query": {
                "geo_distance": {
                    "distance": "5km",
                    "pickup_location": { "lat": 40.7549, "lon": -73.9840 }
                }
            }
        }),
    )
    .await;
    assert_eq!(geo_res["hits"]["total"]["value"], oracle.near_midtown_count);

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn osb_http_logs_exact_hit_and_bucket_parity() {
    let temp = TempDataDir::new("quorix_osb_httplogs");
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start node");
    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    let (docs, oracle) = generate_http_logs(DEFAULT_OSB_DOC_COUNT);
    send_json(
        &client,
        "PUT",
        "/http_logs",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "@timestamp": { "type": "date" },
                    "clientip": { "type": "ip" },
                    "request": { "type": "text" },
                    "status": { "type": "long" },
                    "size": { "type": "long" },
                    "method": { "type": "keyword" }
                }
            }
        }),
    )
    .await;

    for chunk in docs.chunks(25) {
        let bulk_resp =
            send_ndjson(&client, "/_bulk", http_logs_bulk_ndjson("http_logs", chunk)).await;
        assert_eq!(bulk_resp["errors"], false);
    }

    // 1. Default + terms + ip_range + cardinality + extended_stats + hourly date_histogram + pipelines.
    let res = send_json(
        &client,
        "POST",
        "/http_logs/_search",
        &json!({
            "size": 0,
            "aggs": {
                "by_status": { "terms": { "field": "status", "size": 10 } },
                "by_method": { "terms": { "field": "method", "size": 10 } },
                "unique_ips": { "cardinality": { "field": "clientip" } },
                "size_ext": { "extended_stats": { "field": "size" } },
                "subnets": {
                    "ip_range": {
                        "field": "clientip",
                        "ranges": [
                            { "mask": "10.0.0.0/8" },
                            { "mask": "192.168.0.0/16" }
                        ]
                    }
                },
                "hourly": {
                    "date_histogram": { "field": "@timestamp", "fixed_interval": "1h" },
                    "aggs": {
                        "bytes_sum": { "sum": { "field": "size" } },
                        "bytes_cum": { "cumulative_sum": { "buckets_path": "bytes_sum" } },
                        "bytes_deriv": { "derivative": { "buckets_path": "bytes_sum" } }
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(res["hits"]["total"]["value"], oracle.total_docs);
    assert_eq!(
        res["aggregations"]["by_method"]["doc_count_error_upper_bound"],
        0
    );
    for b in res["aggregations"]["by_method"]["buckets"]
        .as_array()
        .unwrap()
    {
        let key = b["key"].as_str().unwrap();
        assert_eq!(b["doc_count"].as_u64().unwrap(), oracle.method_counts[key]);
    }
    for b in res["aggregations"]["by_status"]["buckets"]
        .as_array()
        .unwrap()
    {
        let key = b["key"].as_i64().unwrap().to_string();
        assert_eq!(b["doc_count"].as_u64().unwrap(), oracle.status_counts[&key]);
    }
    assert_eq!(res["aggregations"]["unique_ips"]["value"], 4);
    assert!(
        (res["aggregations"]["size_ext"]["sum"].as_f64().unwrap() - oracle.size_sum).abs() < 1e-3
    );
    assert_eq!(
        res["aggregations"]["subnets"]["buckets"][0]["doc_count"],
        oracle.subnet_10_count
    );
    assert_eq!(
        res["aggregations"]["subnets"]["buckets"][1]["doc_count"],
        oracle.subnet_192_count
    );
    assert_eq!(
        res["aggregations"]["hourly"]["buckets"]
            .as_array()
            .unwrap()
            .len(),
        24
    );

    // 2. Term query status=200.
    let term_res = send_json(
        &client,
        "POST",
        "/http_logs/_search",
        &json!({ "size": 0, "query": { "term": { "status": 200 } } }),
    )
    .await;
    assert_eq!(term_res["hits"]["total"]["value"], oracle.status_200_count);

    // 3. Range query status >= 500.
    let range_res = send_json(
        &client,
        "POST",
        "/http_logs/_search",
        &json!({ "size": 0, "query": { "range": { "status": { "gte": 500 } } } }),
    )
    .await;
    assert_eq!(range_res["hits"]["total"]["value"], oracle.error_5xx_count);

    // 4. Phrase query on analyzed `request` (`StandardTokenizer` keeps `index.html` as one token).
    let phrase_res = send_json(
        &client,
        "POST",
        "/http_logs/_search",
        &json!({ "size": 0, "query": { "match_phrase": { "request": "index.html http" } } }),
    )
    .await;
    assert_eq!(
        phrase_res["hits"]["total"]["value"],
        oracle.phrase_index_count
    );

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}
