//! Three-node cluster test verifying semantic highlighting executes once on the coordinating
//! node that joins shard results, never once per shard (zero sleep, zero internet).

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use quorix_http::ml_runtime::MlHttpNeuralProvider;
use quorix_plugins::quorix_ml::{
    AeadAlgorithm, KeyEncryptionProvider, MockKmsProvider, NodeRoleSet, RemoteClientConfig,
    SsrfPolicy,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::cluster_support::{Cluster, addr, wait_for};

fn sentence_spans(context: &str, question: &str) -> Vec<Value> {
    let q_words: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2)
        .map(str::to_lowercase)
        .collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = context.as_bytes();
    while start < bytes.len() {
        while start < bytes.len() && bytes[start].is_ascii_whitespace() {
            start += 1;
        }
        if start >= bytes.len() {
            break;
        }
        let mut end = start;
        while end < bytes.len() && !matches!(bytes[end], b'.' | b'!' | b'?' | b'\n') {
            end += 1;
        }
        if end < bytes.len() && matches!(bytes[end], b'.' | b'!' | b'?') {
            end += 1;
        }
        let mut trimmed_end = end;
        while trimmed_end > start && bytes[trimmed_end - 1].is_ascii_whitespace() {
            trimmed_end -= 1;
        }
        if trimmed_end > start {
            let low = context[start..trimmed_end].to_lowercase();
            if q_words.iter().any(|w| low.contains(w)) {
                out.push(json!({
                    "start": context[..start].encode_utf16().count(),
                    "end": context[..trimmed_end].encode_utf16().count()
                }));
            }
        }
        start = end;
    }
    out
}

async fn start_fake_hl_server() -> (
    SocketAddr,
    Arc<Mutex<Vec<Value>>>,
    tokio::sync::oneshot::Sender<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let local = listener.local_addr().expect("addr");
    let calls: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let bg = Arc::clone(&calls);
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else { break };
                    let calls = Arc::clone(&bg);
                    tokio::spawn(async move {
                        let mut buf = Vec::with_capacity(2048);
                        let mut tmp = [0u8; 1024];
                        let header_end = loop {
                            let Ok(n) = stream.read(&mut tmp).await else { return };
                            if n == 0 { return; }
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos;
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end]);
                        let content_len: usize = head
                            .lines()
                            .skip(1)
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        let body_start = header_end + 4;
                        while buf.len() < body_start + content_len {
                            let Ok(n) = stream.read(&mut tmp).await else { return };
                            if n == 0 { break; }
                            buf.extend_from_slice(&tmp[..n]);
                        }
                        let payload: Value =
                            serde_json::from_slice(&buf[body_start..]).unwrap_or(Value::Null);
                        calls.lock().expect("lock").push(payload.clone());
                        let inputs = payload
                            .get("inputs")
                            .and_then(Value::as_array)
                            .cloned()
                            .unwrap_or_default();
                        let batch: Vec<Value> = inputs
                            .iter()
                            .map(|item| {
                                let q = item.get("question").and_then(Value::as_str).unwrap_or("");
                                let ctx = item.get("context").and_then(Value::as_str).unwrap_or("");
                                Value::Array(sentence_spans(ctx, q))
                            })
                            .collect();
                        let body = json!({ "highlights": batch }).to_string();
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(reply.as_bytes()).await;
                    });
                }
            }
        }
    });

    (local, calls, stop_tx)
}

async fn call_json(
    cluster: &Cluster,
    node: &str,
    method: &str,
    path: &str,
    body: &Value,
) -> (u16, Value) {
    let reply = quorix_cli::http_request_with(
        addr(cluster.node(node)),
        method,
        path,
        &body.to_string(),
        &[("Content-Type", "application/json")],
    )
    .await
    .expect("http");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_semantic_highlight_runs_once_on_coordinator() {
    let (fake_addr, calls, stop_tx) = start_fake_hl_server().await;
    let cluster = Cluster::start_with("sem-hl", &["cluster_manager"], false).await;
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-sh-cluster", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let pattern = format!("^http://{fake_addr}/.*$");

    for name in cluster.alive() {
        let engine = cluster.node(name).engine().expect("engine");
        engine.set_ml_kms(Arc::clone(&kms));
        engine.set_ml_node_roles(NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: name != "a",
            is_ingest: true,
            is_ml: true,
        });
        engine.ml_runtime().set_client_config(RemoteClientConfig {
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern.clone()]).expect("policy"),
            max_retries: 0,
            ..RemoteClientConfig::default()
        });
        engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
            Arc::clone(engine.ml_state()),
            Arc::clone(engine.ml_runtime()),
        )));
    }

    let (st, conn) = call_json(
        &cluster,
        "a",
        "POST",
        "/_plugins/_ml/connectors/_create",
        &json!({
            "name": "cluster_hl_conn",
            "version": 1,
            "protocol": "http",
            "credential": { "key": "test" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/hl"),
                "headers": { "Content-Type": "application/json" },
                "request_body": r#"{ "inputs": ${parameters.inputs} }"#
            }]
        }),
    )
    .await;
    assert_eq!(st, 200, "{conn}");
    let cid = conn["connector_id"].as_str().unwrap();

    let (st, model) = call_json(
        &cluster,
        "a",
        "POST",
        "/_plugins/_ml/models/_register?deploy=true",
        &json!({
            "name": "cluster_hl_model",
            "function_name": "remote",
            "connector_id": cid
        }),
    )
    .await;
    assert_eq!(st, 200, "{model}");
    let model_id = model["model_id"].as_str().unwrap();

    for name in cluster.alive() {
        wait_for("model replicated", || async {
            cluster
                .node(name)
                .engine()
                .expect("engine")
                .ml_state()
                .get_model(model_id)
                .is_some()
        })
        .await;
    }

    let (st, r) = call_json(
        &cluster,
        "a",
        "PUT",
        "/sh_cluster",
        &json!({
            "settings": { "number_of_shards": 3, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "body": { "type": "text" },
                    "comments": { "type": "nested", "properties": { "text": { "type": "text" } } }
                }
            }
        }),
    )
    .await;
    assert_eq!(st, 200, "{r}");

    for i in 0..6 {
        let (st, d) = call_json(
            &cluster,
            "a",
            "PUT",
            &format!("/sh_cluster/_doc/{i}"),
            &json!({
                "body": format!("Intro {i}. Rust distributed search works. Bye."),
                "comments": [{ "text": format!("Note {i}. Rust is fast.") }]
            }),
        )
        .await;
        assert!(st == 200 || st == 201, "{i}: {st} {d}");
    }
    let _ = call_json(&cluster, "a", "POST", "/sh_cluster/_refresh", &json!({})).await;

    calls.lock().expect("lock").clear();
    let (st, resp) = call_json(
        &cluster,
        "a",
        "POST",
        "/sh_cluster/_search",
        &json!({
            "size": 6,
            "query": { "match": { "body": "rust" } },
            "highlight": {
                "fields": { "body": { "type": "semantic" } },
                "options": { "model_id": model_id }
            }
        }),
    )
    .await;
    assert_eq!(st, 200, "{resp}");
    let recorded = std::mem::take(&mut *calls.lock().expect("lock"));
    assert_eq!(
        recorded.len(),
        1,
        "expected exactly 1 coordinator-side call across 3 shards, got {}",
        recorded.len()
    );
    assert_eq!(recorded[0]["inputs"].as_array().unwrap().len(), 6);
    let hits = resp["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 6);
    for h in hits {
        let frag = h["highlight"]["body"][0].as_str().unwrap();
        assert!(
            frag.contains("<em>Rust distributed search works.</em>"),
            "{frag}"
        );
    }

    let _ = stop_tx.send(());
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_index_semantic_highlight_applies_rules_per_index() {
    use super::cluster_jobs::{basic, setup_with};

    let (fake_addr, calls, stop_tx) = start_fake_hl_server().await;
    let s = setup_with("sem-hl-rules", true).await;
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-sh-rules", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let pattern = format!("^http://{fake_addr}/.*$");

    for name in s.cluster.alive() {
        let engine = s.cluster.node(name).engine().expect("engine");
        engine.set_ml_kms(Arc::clone(&kms));
        engine.set_ml_node_roles(NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: true,
            is_ingest: true,
            is_ml: true,
        });
        engine.ml_runtime().set_client_config(RemoteClientConfig {
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern.clone()]).expect("policy"),
            max_retries: 0,
            ..RemoteClientConfig::default()
        });
        engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
            Arc::clone(engine.ml_state()),
            Arc::clone(engine.ml_runtime()),
        )));
    }

    let conn = s
        .ok(
            s.holder,
            "POST",
            "/_plugins/_ml/connectors/_create",
            json!({
                "name": "rules_hl_conn",
                "version": 1,
                "protocol": "http",
                "credential": { "key": "test" },
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/hl"),
                    "headers": { "Content-Type": "application/json" },
                    "request_body": r#"{ "inputs": ${parameters.inputs} }"#
                }]
            }),
        )
        .await;
    let cid = conn["connector_id"].as_str().unwrap();
    let model = s
        .ok(
            s.holder,
            "POST",
            "/_plugins/_ml/models/_register?deploy=true",
            json!({
                "name": "rules_hl_model",
                "function_name": "remote",
                "connector_id": cid
            }),
        )
        .await;
    let model_id = model["model_id"].as_str().unwrap();
    for name in s.cluster.alive() {
        wait_for("model replicated", || async {
            s.cluster
                .node(name)
                .engine()
                .expect("engine")
                .ml_state()
                .get_model(model_id)
                .is_some()
        })
        .await;
    }

    for idx in ["sh_restricted", "sh_open"] {
        s.ok(
            s.holder,
            "PUT",
            &format!("/{idx}"),
            json!({
                "settings": { "number_of_shards": 2, "number_of_replicas": 0 },
                "mappings": { "properties": { "body": { "type": "text" } } }
            }),
        )
        .await;
        for i in 0..4 {
            s.ok(
                s.holder,
                "PUT",
                &format!("/{idx}/_doc/{i}?refresh=true"),
                json!({ "body": format!("Intro {i}. Rust distributed search works. Bye.") }),
            )
            .await;
        }
    }

    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_security/api/roles/sh_role",
        json!({
            "cluster_permissions": ["cluster_composite_ops", "cluster:admin/opensearch/ml/predict"],
            "index_permissions": [
                {
                    "index_patterns": ["sh_restricted"],
                    "masked_fields": ["body::/\\d+/::*"],
                    "allowed_actions": ["read"]
                },
                {
                    "index_patterns": ["sh_open"],
                    "allowed_actions": ["read"]
                }
            ]
        }),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_security/api/internalusers/sh_user",
        json!({ "password": "sh-password-1" }),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_security/api/rolesmapping/sh_role",
        json!({ "users": ["sh_user"] }),
    )
    .await;
    let auth = basic("sh_user", "sh-password-1");
    for node in s.cluster.alive() {
        wait_for("sh_user ready", || async {
            s.call_as(
                Some(&auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await
            .0 == 200
        })
        .await;
    }

    let other = s
        .cluster
        .alive()
        .into_iter()
        .find(|&n| n != s.holder)
        .unwrap_or(s.holder);
    calls.lock().expect("lock").clear();
    let (st, resp) = s
        .call_as(
            Some(&auth),
            other,
            "POST",
            "/sh_restricted,sh_open/_search",
            &json!({
                "size": 10,
                "query": { "match_all": {} },
                "highlight": {
                    "require_field_match": false,
                    "highlight_query": { "match": { "body": "rust" } },
                    "fields": { "body": { "type": "semantic" } },
                    "options": { "model_id": model_id }
                }
            }),
        )
        .await;
    assert_eq!(st, 200, "{resp}");
    let recorded = std::mem::take(&mut *calls.lock().expect("lock"));
    let sent_inputs: usize = recorded
        .iter()
        .map(|call| call["inputs"].as_array().map_or(0, Vec::len))
        .sum();
    assert_eq!(
        sent_inputs, 4,
        "only the 4 sh_open hits should be sent for semantic highlighting, got {sent_inputs}: {recorded:?}"
    );
    let hits = resp["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 8, "{resp}");
    for hit in hits {
        match hit["_index"].as_str() {
            Some("sh_open") => {
                let frag = hit["highlight"]["body"][0].as_str().unwrap_or("");
                assert!(
                    frag.contains("<em>Rust distributed search works.</em>"),
                    "unrestricted index lost semantic highlight: {hit}"
                );
            }
            Some("sh_restricted") => {
                assert!(
                    hit.get("highlight").is_none(),
                    "restricted index must not receive semantic highlight: {hit}"
                );
            }
            other => panic!("unexpected index {other:?}: {hit}"),
        }
    }

    let _ = stop_tx.send(());
}
