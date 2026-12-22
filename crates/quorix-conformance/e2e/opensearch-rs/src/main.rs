//! Unmodified official `opensearch-rs` E2E smoke suite against live Quorix.

#![deny(unsafe_code)]

use std::env;
use std::time::{SystemTime, UNIX_EPOCH};

use opensearch::http::StatusCode;
use opensearch::http::request::JsonBody;
use opensearch::http::transport::Transport;
use opensearch::indices::{IndicesCreateParts, IndicesDeleteParts, IndicesRefreshParts};
use opensearch::{
    BulkParts, DeleteParts, GetParts, IndexParts, OpenSearch, SearchParts, UpdateParts,
};
use serde_json::{Value, json};
use url::Url;

fn make_suffix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    format!("{nanos:x}")
}

#[tokio::main]
async fn main() {
    let base_url = env::var("QUORIX_URL").unwrap_or_else(|_| "http://127.0.0.1:9200".to_owned());
    let parsed = Url::parse(&base_url).expect("valid QUORIX_URL");
    let transport = Transport::single_node(parsed.as_str()).expect("build opensearch transport");
    let client = OpenSearch::new(transport);

    let suffix = make_suffix();
    let index_name = format!("quorix-rs-smoke-{suffix}");
    let dynamic_index = format!("quorix-rs-dyn-{suffix}");

    // 1. Cluster info & Lucene 10.6.0 compatibility handshake
    let info_resp = client.info().send().await.expect("info() request failed");
    assert_eq!(info_resp.status_code(), StatusCode::OK);
    let info: Value = info_resp.json().await.expect("parse info() JSON");
    assert_eq!(info["version"]["distribution"], "opensearch");
    assert_eq!(info["version"]["number"], "3.10.1");
    assert_eq!(info["version"]["lucene_version"], "10.6.0");
    println!("[PASS] 1. info() handshake (opensearch 3.10.1 / lucene 10.6.0)");

    // 2. Explicit index creation + dynamic mapping auto-creation on first write
    let create_resp = client
        .indices()
        .create(IndicesCreateParts::Index(&index_name))
        .body(json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "category": { "type": "keyword" },
                    "price": { "type": "long" },
                    "in_stock": { "type": "boolean" }
                }
            }
        }))
        .send()
        .await
        .expect("indices().create() failed");
    assert_eq!(create_resp.status_code(), StatusCode::OK);
    let create_json: Value = create_resp.json().await.expect("parse create JSON");
    assert_eq!(create_json["acknowledged"], true);

    let dyn_resp = client
        .index(IndexParts::IndexId(&dynamic_index, "dyn-1"))
        .body(json!({
            "title": "dynamic mapping doc",
            "count": 7,
            "active": true
        }))
        .send()
        .await
        .expect("dynamic index() failed");
    assert!(dyn_resp.status_code().is_success());
    let dyn_json: Value = dyn_resp.json().await.expect("parse dynamic index JSON");
    assert_eq!(dyn_json["result"], "created");
    println!("[PASS] 2. indices().create() & dynamic mapping auto-creation");

    // 3. Bulk NDJSON ingestion
    let bulk_body: Vec<JsonBody<Value>> = vec![
        json!({ "index": { "_index": index_name, "_id": "b1" } }).into(),
        json!({ "title": "rust search engine", "category": "books", "price": 40, "in_stock": true }).into(),
        json!({ "index": { "_index": index_name, "_id": "b2" } }).into(),
        json!({ "title": "distributed systems guide", "category": "books", "price": 60, "in_stock": true }).into(),
        json!({ "index": { "_index": index_name, "_id": "b3" } }).into(),
        json!({ "title": "mechanical keyboard", "category": "hardware", "price": 120, "in_stock": false }).into(),
        json!({ "index": { "_index": index_name, "_id": "b4" } }).into(),
        json!({ "title": "rust async networking", "category": "books", "price": 35, "in_stock": true }).into(),
    ];
    let bulk_resp = client
        .bulk(BulkParts::None)
        .body(bulk_body)
        .send()
        .await
        .expect("bulk() failed");
    assert_eq!(bulk_resp.status_code(), StatusCode::OK);
    let bulk_json: Value = bulk_resp.json().await.expect("parse bulk JSON");
    assert_eq!(bulk_json["errors"], false, "bulk returned errors: {bulk_json}");
    println!("[PASS] 3. bulk() multi-doc NDJSON ingest");

    // 4. Refresh indices
    let ref_resp = client
        .indices()
        .refresh(IndicesRefreshParts::Index(&[index_name.as_str()]))
        .send()
        .await
        .expect("refresh() failed");
    assert_eq!(ref_resp.status_code(), StatusCode::OK);
    println!("[PASS] 4. indices().refresh()");

    // 5. _doc CRUD + optimistic concurrency (if_seq_no + if_primary_term) + 409 + 404
    let idx_resp = client
        .index(IndexParts::IndexId(&index_name, "crud-1"))
        .body(json!({
            "title": "initial rust doc",
            "category": "books",
            "price": 25,
            "in_stock": true
        }))
        .send()
        .await
        .expect("index() failed");
    assert!(idx_resp.status_code().is_success());
    let idx_json: Value = idx_resp.json().await.expect("parse index JSON");
    assert_eq!(idx_json["result"], "created");
    let seq_no = idx_json["_seq_no"].as_i64().expect("_seq_no");
    let primary_term = idx_json["_primary_term"].as_i64().expect("_primary_term");

    let get_resp = client
        .get(GetParts::IndexId(&index_name, "crud-1"))
        .send()
        .await
        .expect("get() failed");
    assert_eq!(get_resp.status_code(), StatusCode::OK);
    let get_json: Value = get_resp.json().await.expect("parse get JSON");
    assert_eq!(get_json["found"], true);
    assert_eq!(get_json["_source"]["title"], "initial rust doc");

    let upd_resp = client
        .update(UpdateParts::IndexId(&index_name, "crud-1"))
        .if_seq_no(seq_no)
        .if_primary_term(primary_term)
        .body(json!({ "doc": { "price": 30, "title": "updated rust doc" } }))
        .send()
        .await
        .expect("update() failed");
    assert_eq!(upd_resp.status_code(), StatusCode::OK);
    let upd_json: Value = upd_resp.json().await.expect("parse update JSON");
    let new_seq_no = upd_json["_seq_no"].as_i64().expect("updated _seq_no");
    assert!(new_seq_no > seq_no, "expected _seq_no to advance");

    // Stale if_seq_no must return 409 Conflict
    let conflict_resp = client
        .update(UpdateParts::IndexId(&index_name, "crud-1"))
        .if_seq_no(seq_no)
        .if_primary_term(primary_term)
        .body(json!({ "doc": { "price": 999 } }))
        .send()
        .await
        .expect("conflict update transport failed");
    assert_eq!(
        conflict_resp.status_code(),
        StatusCode::CONFLICT,
        "expected 409 Conflict on stale if_seq_no"
    );

    let del_resp = client
        .delete(DeleteParts::IndexId(&index_name, "crud-1"))
        .send()
        .await
        .expect("delete() failed");
    assert_eq!(del_resp.status_code(), StatusCode::OK);
    let del_json: Value = del_resp.json().await.expect("parse delete JSON");
    assert_eq!(del_json["result"], "deleted");

    let missing_resp = client
        .get(GetParts::IndexId(&index_name, "crud-1"))
        .send()
        .await
        .expect("missing get transport failed");
    assert_eq!(
        missing_resp.status_code(),
        StatusCode::NOT_FOUND,
        "expected 404 Not Found on deleted doc"
    );
    println!("[PASS] 5. _doc CRUD + optimistic concurrency (409) + delete (404)");

    // 6. Search: match, bool, range, sort, _source filtering, from/size, 400 error
    client
        .indices()
        .refresh(IndicesRefreshParts::Index(&[index_name.as_str()]))
        .send()
        .await
        .expect("second refresh() failed");

    let match_resp = client
        .search(SearchParts::Index(&[index_name.as_str()]))
        .body(json!({ "query": { "match": { "title": "rust" } } }))
        .send()
        .await
        .expect("match search failed");
    assert_eq!(match_resp.status_code(), StatusCode::OK);
    let match_json: Value = match_resp.json().await.expect("parse match JSON");
    assert_eq!(match_json["hits"]["total"]["value"], 2);

    let bool_resp = client
        .search(SearchParts::Index(&[index_name.as_str()]))
        .body(json!({
            "query": {
                "bool": {
                    "must": [{ "match": { "title": "rust" } }],
                    "should": [{ "term": { "category": "books" } }],
                    "filter": [{ "range": { "price": { "gte": 30, "lte": 50 } } }],
                    "must_not": [{ "term": { "in_stock": false } }]
                }
            },
            "sort": [{ "price": { "order": "asc" } }],
            "_source": ["title", "price"],
            "from": 0,
            "size": 10
        }))
        .send()
        .await
        .expect("bool search failed");
    assert_eq!(bool_resp.status_code(), StatusCode::OK);
    let bool_json: Value = bool_resp.json().await.expect("parse bool JSON");
    let hits = bool_json["hits"]["hits"].as_array().expect("hits array");
    assert_eq!(hits.len(), 2, "expected 2 hits, got {bool_json}");
    assert_eq!(hits[0]["_source"]["price"], 35);
    assert_eq!(hits[1]["_source"]["price"], 40);
    assert!(hits[0]["_source"].get("category").is_none());

    let bad_resp = client
        .search(SearchParts::Index(&[index_name.as_str()]))
        .body(json!({ "query": { "definitely_not_a_real_query": { "foo": "bar" } } }))
        .send()
        .await
        .expect("bad query transport failed");
    assert_eq!(
        bad_resp.status_code(),
        StatusCode::BAD_REQUEST,
        "expected 400 Bad Request on invalid query DSL"
    );
    println!("[PASS] 6. search() (match, bool, range, sort, _source, from/size, 400)");

    // 7. Cleanup indices
    let del_idx = client
        .indices()
        .delete(IndicesDeleteParts::Index(&[index_name.as_str()]))
        .send()
        .await
        .expect("delete index failed");
    assert_eq!(del_idx.status_code(), StatusCode::OK);
    let del_dyn = client
        .indices()
        .delete(IndicesDeleteParts::Index(&[dynamic_index.as_str()]))
        .send()
        .await
        .expect("delete dynamic index failed");
    assert_eq!(del_dyn.status_code(), StatusCode::OK);
    println!("[PASS] 7. indices().delete() cleanup");

    println!("\nopensearch-rs E2E smoke suite PASSED against {base_url}");
}
