//! End-to-end tests for the `sltr` query and `ext.ltr_log` over `QuorixHttpServer`.

#![deny(unsafe_code)]
#![cfg(all(not(miri), any(feature = "all-plugins", feature = "plugin-ltr")))]

use hyper::StatusCode;
use serde_json::json;

use crate::search_review::{Node, node};

async fn setup_index_and_store(srv: &Node, store: &str) {
    let (st, _) = srv
        .call(
            "PUT",
            "/items",
            &json!({
                "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "title": {"type": "text"},
                        "body": {"type": "text"},
                        "rating": {"type": "float"},
                        "secret": {"type": "text"}
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let docs = [
        (
            "1",
            json!({"title": "rust search engine", "body": "fast rust", "rating": 4.0, "secret": "alpha"}),
        ),
        (
            "2",
            json!({"title": "python script", "body": "rust binding", "rating": 2.0, "secret": "beta"}),
        ),
        (
            "3",
            json!({"title": "rust rust guide", "body": "ownership borrow", "rating": 5.0}),
        ),
    ];
    for (id, doc) in docs {
        let (st, _) = srv
            .call(
                "PUT",
                &format!("/items/_doc/{id}?refresh=true"),
                &doc.to_string(),
            )
            .await;
        assert!(st.is_success(), "index doc {id}: {st}");
    }

    let (st, _) = srv.call("PUT", &format!("/_ltr/{store}"), "{}").await;
    assert_eq!(st, StatusCode::OK);

    let fs_body = json!({
        "featureset": {
            "name": "fs1",
            "features": [
                {
                    "name": "title_match",
                    "params": ["keywords"],
                    "template_language": "mustache",
                    "template": {"match": {"title": "{{keywords}}"}}
                },
                {
                    "name": "body_match",
                    "params": ["keywords"],
                    "template_language": "mustache",
                    "template": {"match": {"body": "{{keywords}}"}}
                },
                {
                    "name": "rating_val",
                    "params": [],
                    "template_language": "script_feature",
                    "template": {"lang": "painless", "source": "doc['rating'].value"}
                },
                {
                    "name": "combo",
                    "params": [],
                    "template_language": "derived_expression",
                    "template": "title_match + rating_val * 0.5"
                }
            ]
        }
    });
    let (st, body) = srv
        .call(
            "PUT",
            &format!("/_ltr/{store}/_featureset/fs1"),
            &fs_body.to_string(),
        )
        .await;
    assert!(st.is_success(), "put featureset: {st} {body}");
}

#[tokio::test]
async fn sltr_rescore_linear_xgboost_ranklib_and_ltr_log() {
    let srv = node().await;
    setup_index_and_store(&srv, "s1").await;

    // Linear model (OpenSearch flat format + standard feature normalizer).
    let (st, body) = srv
        .call(
            "POST",
            "/_ltr/s1/_featureset/fs1/_createmodel",
            &json!({
                "name": "m_linear",
                "model": {
                    "type": "model/linear",
                    "definition": {"title_match": 2.0, "rating_val": 1.0, "combo": 0.5},
                    "feature_normalizers": {
                        "rating_val": {"standard": {"mean": 3.0, "standard_deviation": 1.0}}
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert!(st.is_success(), "create linear model: {st} {body}");

    // XGBoost model using OpenSearch `splits` envelope, `missing_as_zero: false`, and `binary:logistic`.
    let xgb_def = json!({
        "objective": "binary:logistic",
        "missing_as_zero": false,
        "splits": [{
            "nodeid": 0,
            "depth": 0,
            "split": "body_match",
            "split_condition": 0.5,
            "yes": 1,
            "no": 2,
            "missing": 1,
            "children": [
                {"nodeid": 1, "leaf": 1.0},
                {"nodeid": 2, "leaf": -1.0}
            ]
        }]
    });
    let (st, body) = srv
        .call(
            "POST",
            "/_ltr/s1/_featureset/fs1/_createmodel",
            &json!({
                "name": "m_xgb",
                "model": {
                    "type": "model/xgboost+json",
                    "definition": xgb_def.to_string()
                }
            })
            .to_string(),
        )
        .await;
    assert!(st.is_success(), "create xgb model: {st} {body}");

    // RankLib XML model (feature 1 = title_match, feature 3 = rating_val).
    let ranklib_xml = r#"## LambdaMART
<ensemble>
      <tree id="1" weight="1.0">
        <split>
          <feature>3</feature>
          <threshold>3.5</threshold>
          <split pos="left"><output>0.2</output></split>
          <split pos="right"><output>1.8</output></split>
        </split>
      </tree>
    </ensemble>"#;
    let (st, body) = srv
        .call(
            "POST",
            "/_ltr/s1/_featureset/fs1/_createmodel",
            &json!({
                "name": "m_rl",
                "model": {
                    "type": "model/ranklib",
                    "definition": ranklib_xml
                }
            })
            .to_string(),
        )
        .await;
    assert!(st.is_success(), "create ranklib model: {st} {body}");

    // 1. Linear rescore + default ltr_log name `rescore[0]` + missing_as_zero: false.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            &json!({
                "query": {"match_all": {}},
                "rescore": {
                    "window_size": 10,
                    "query": {
                        "query_weight": 0.0,
                        "rescore_query_weight": 1.0,
                        "rescore_query": {
                            "sltr": {
                                "store": "s1",
                                "model": "m_linear",
                                "params": {"keywords": "rust"}
                            }
                        }
                    }
                },
                "ext": {
                    "ltr_log": {
                        "log_specs": [{"rescore_index": 0, "missing_as_zero": false}]
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "linear search: {resp}");
    let hits = resp["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0]["_id"], "3");
    // Doc 3 has no body_match -> omitted when missing_as_zero is false.
    let log = hits[0]["fields"]["_ltrlog"][0]["rescore[0]"]
        .as_array()
        .expect("rescore[0] log");
    assert_eq!(log.len(), 4);
    let body_entry = log
        .iter()
        .find(|e| e["name"] == "body_match")
        .expect("body entry");
    assert!(
        body_entry.get("value").is_none(),
        "expected missing body_match omitted: {body_entry}"
    );
    let combo_entry = log
        .iter()
        .find(|e| e["name"] == "combo")
        .expect("combo entry");
    assert!(
        combo_entry["value"].as_f64().is_some(),
        "expected derived combo value"
    );

    // 2. XGBoost rescore: doc 3 has missing body_match -> follows missing=1 (+1.0 -> sigmoid(1.0)).
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            &json!({
                "query": {"match_all": {}},
                "rescore": {
                    "window_size": 10,
                    "query": {
                        "query_weight": 0.0,
                        "rescore_query_weight": 1.0,
                        "rescore_query": {
                            "sltr": {
                                "store": "s1",
                                "model": "m_xgb",
                                "params": {"keywords": "rust"}
                            }
                        }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "xgb search: {resp}");
    let hits = resp["hits"]["hits"].as_array().expect("hits");
    let expected_sig = 1.0 / (1.0 + (-1.0_f64).exp());
    // Docs 1 and 2 match `body` with BM25 < 0.5 (yes -> leaf 1.0) and doc 3 is missing `body_match`
    // (missing: 1 -> leaf 1.0), so all three tie at sigmoid(1.0).
    assert_eq!(hits.len(), 3);
    for hit in hits {
        let score = hit["_score"].as_f64().expect("score");
        assert!(
            (score - expected_sig).abs() < 1e-5,
            "{score} vs {expected_sig}"
        );
    }
    assert_eq!(hits[2]["_id"], "3");

    // 3. RankLib rescore + active_features + named_query logging with missing_as_zero: true.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            &json!({
                "query": {
                    "sltr": {
                        "_name": "rl_q",
                        "store": "s1",
                        "model": "m_rl",
                        "params": {"keywords": "rust"},
                        "active_features": ["title_match", "rating_val"]
                    }
                },
                "ext": {
                    "ltr_log": {
                        "log_specs": [{"name": "mylog", "named_query": "rl_q", "missing_as_zero": true}]
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "ranklib search: {resp}");
    let hits = resp["hits"]["hits"].as_array().expect("hits");
    // Documents 1 and 3 have a rating above 3.5 and tie at 1.8, so index order decides.
    let ids: Vec<_> = hits.iter().filter_map(|h| h["_id"].as_str()).collect();
    assert_eq!(ids, ["1", "3", "2"]);
    for hit in &hits[..2] {
        assert!((hit["_score"].as_f64().unwrap() - 1.8).abs() < 1e-5);
    }
    let log = hits[1]["fields"]["_ltrlog"][0]["mylog"]
        .as_array()
        .expect("mylog");
    let body_entry = log
        .iter()
        .find(|e| e["name"] == "body_match")
        .expect("body entry");
    assert_eq!(body_entry["value"].as_f64(), Some(0.0));

    // 4. validate_query and explain.
    let (st, val) = srv
        .call(
            "POST",
            "/items/_validate/query?explain=true",
            &json!({"query": {"sltr": {"store": "s1", "model": "m_linear", "params": {"keywords": "rust"}}}}).to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "validate: {val}");
    assert_eq!(val["valid"], true);

    let (st, exp) = srv
        .call(
            "POST",
            "/items/_explain/3",
            &json!({"query": {"sltr": {"store": "s1", "model": "m_rl", "params": {"keywords": "rust"}}}}).to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "explain: {exp}");
    assert_eq!(exp["matched"], true);
}

#[tokio::test]
async fn sltr_errors_match_opensearch() {
    let srv = node().await;
    setup_index_and_store(&srv, "s2").await;

    // Missing params.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"sltr":{"store":"s2","model":"missing"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "parsing_exception");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("Field [params] is mandatory.")
    );

    // Unknown store.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"sltr":{"store":"no_such","model":"x","params":{}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    let reason = resp["error"]["root_cause"][0]["reason"]
        .as_str()
        .unwrap_or("");
    assert!(reason.contains("IndexNotFoundException"), "{resp}");

    // Unknown model.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"sltr":{"store":"s2","model":"nope","params":{}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(
        resp["error"]["root_cause"][0]["type"], "query_shard_exception",
        "{resp}"
    );
    assert!(
        resp["error"]["root_cause"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("ResourceNotFoundException[Unknown model [nope]]"),
        "{resp}"
    );

    // Non-boolean cache.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"sltr":{"store":"s2","model":"nope","params":{},"cache":"yes"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "parsing_exception");

    // Empty log_specs.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"match_all":{}},"ext":{"ltr_log":{"log_specs":[]}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("should define at least one")
    );

    // Log spec without named_query or rescore_index.
    let (st, resp) = srv
        .call(
            "POST",
            "/items/_search",
            r#"{"query":{"match_all":{}},"ext":{"ltr_log":{"log_specs":[{"name":"x"}]}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("Either [named_query] or [rescore_index] must be set.")
    );
}
