//! Three-node secure cluster test for ML model-group access control on forwarded ingest,
//! bulk, neural search, and response pipeline paths when the entry node holds no copy of the index.

use std::net::SocketAddr;
use std::sync::Arc;

use quorix_http::ml_runtime::MlHttpNeuralProvider;
use quorix_plugins::quorix_ml::{
    AeadAlgorithm, KeyEncryptionProvider, MockKmsProvider, NodeRoleSet, RemoteClientConfig,
    SsrfPolicy,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::cluster_jobs::{ADMIN_PASSWORD, basic, leader_of};
use super::cluster_support::{Cluster, addr, wait_for};

async fn start_fake_ml_server() -> (SocketAddr, tokio::sync::oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fake ml");
    let local = listener.local_addr().expect("local addr");
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else { break };
                    tokio::spawn(async move {
                        let mut buf = Vec::with_capacity(2048);
                        let mut tmp = [0u8; 1024];
                        let header_end = loop {
                            let Ok(n) = stream.read(&mut tmp).await else { return };
                            if n == 0 {
                                return;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos;
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                        let path = head
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .to_owned();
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
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                        }
                        let payload: Value =
                            serde_json::from_slice(&buf[body_start..]).unwrap_or(Value::Null);
                        let resp_json = if path.starts_with("/rerank") {
                            let n = payload
                                .get("documents")
                                .and_then(Value::as_array)
                                .map_or(0, Vec::len);
                            let results: Vec<Value> = (0..n)
                                .map(|i| json!({ "index": i, "relevance_score": 1.0 - (i as f64) * 0.05 }))
                                .collect();
                            json!({ "results": results })
                        } else {
                            let n = payload
                                .get("texts")
                                .and_then(Value::as_array)
                                .map_or(1, Vec::len);
                            let vecs: Vec<Vec<f32>> =
                                (0..n).map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect();
                            json!({ "embeddings": vecs })
                        };
                        let body = resp_json.to_string();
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

    (local, stop_tx)
}

async fn call_http(
    cluster: &Cluster,
    node: &str,
    auth: Option<&str>,
    method: &str,
    path: &str,
    body: &str,
) -> (u16, Value) {
    let mut headers = Vec::new();
    if let Some(auth) = auth {
        headers.push(("Authorization", auth));
    }
    let reply =
        quorix_cli::http_request_with(addr(cluster.node(node)), method, path, body, &headers)
            .await
            .expect("http request");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_forwarded_pipelines_enforce_model_group_access() {
    let (fake_addr, stop_tx) = start_fake_ml_server().await;
    let cluster = Cluster::start_with("ml-access", &["cluster_manager"], true).await;
    let manager = leader_of(&cluster);
    assert_eq!(manager, "a");

    // Verify no irreversible placement version bump past HISTORY_PLACEMENT_VERSION (4),
    // and every node advertises the encrypted ML credentials attribute.
    let state = cluster.node(manager).cluster_core().expect("core").state();
    assert!(
        state.placement_version <= quorix_common::HISTORY_PLACEMENT_VERSION,
        "unexpected placement_version {}",
        state.placement_version
    );
    assert_eq!(state.nodes.len(), 3);
    for node in state.nodes.values() {
        assert!(
            quorix_common::node_supports_encrypted_ml_credentials(node),
            "node {} missing {}",
            node.id,
            quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR
        );
    }

    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let pattern = format!("^http://{fake_addr}/.*$");
    for name in cluster.alive() {
        let engine = cluster.node(name).engine().expect("engine");
        engine.set_ml_kms(Arc::clone(&kms));
        engine.set_ml_node_roles(NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: name != manager,
            is_ingest: true,
            is_ml: true,
        });
        engine.ml_runtime().set_client_config(RemoteClientConfig {
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern.clone()]).expect("policy"),
            ..RemoteClientConfig::default()
        });
        engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
            Arc::clone(engine.ml_state()),
            Arc::clone(engine.ml_runtime()),
        )));
    }

    let admin_engine = Arc::clone(cluster.node(manager).engine().expect("engine"));
    tokio::task::spawn_blocking(move || admin_engine.bootstrap_initial_admin(ADMIN_PASSWORD))
        .await
        .expect("task")
        .expect("bootstrap admin");
    for name in cluster.alive() {
        wait_for("admin replicated", || async {
            !cluster
                .node(name)
                .engine()
                .expect("engine")
                .has_no_internal_users()
        })
        .await;
    }

    let admin_auth = basic("admin", ADMIN_PASSWORD);
    for user in ["alice", "bob"] {
        let (st, resp) = call_http(
            &cluster,
            manager,
            Some(&admin_auth),
            "PUT",
            &format!("/_plugins/_security/api/roles/{user}"),
            &json!({
                "cluster_permissions": ["cluster_all", "indices:data/write/bulk"],
                "index_permissions": [{ "index_patterns": ["*"], "allowed_actions": ["*"] }]
            })
            .to_string(),
        )
        .await;
        assert!((200..300).contains(&st), "role {user}: {st} {resp}");
        let (st, resp) = call_http(
            &cluster,
            manager,
            Some(&admin_auth),
            "PUT",
            &format!("/_plugins/_security/api/internalusers/{user}"),
            &json!({
                "password": format!("{user}-pass"),
                "opendistro_security_roles": [user],
                "backend_roles": [format!("{user}-team")]
            })
            .to_string(),
        )
        .await;
        assert!((200..300).contains(&st), "user {user}: {st} {resp}");
    }
    for name in cluster.alive() {
        wait_for("users replicated", || async {
            let store = cluster
                .node(name)
                .engine()
                .expect("engine")
                .security_config_store();
            store.get_resource("internalusers", "alice").is_some()
                && store.get_resource("internalusers", "bob").is_some()
        })
        .await;
    }

    let alice_auth = basic("alice", "alice-pass");
    let bob_auth = basic("bob", "bob-pass");

    let (st, mg) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/_plugins/_ml/model_groups/_register",
        &json!({ "name": "alice-private", "access_mode": "private" }).to_string(),
    )
    .await;
    assert_eq!(st, 200, "{mg}");
    let mg_id = mg["model_group_id"].as_str().expect("mg_id").to_owned();

    let (st, conn) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/_plugins/_ml/connectors/_create",
        &json!({
            "name": "alice-conn",
            "version": 1,
            "protocol": "http",
            "access_mode": "private",
            "credential": { "api_key": "cluster-secret" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed"),
                "request_body": "{\"texts\": ${parameters.texts}}"
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{conn}");
    let cid = conn["connector_id"].as_str().expect("cid").to_owned();

    let (st, model) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/_plugins/_ml/models/_register?deploy=true",
        &json!({
            "name": "alice-model",
            "function_name": "remote",
            "model_group_id": mg_id,
            "connector_id": cid,
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{model}");
    let mid = model["model_id"].as_str().expect("mid").to_owned();

    let (st, rconn) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/_plugins/_ml/connectors/_create",
        &json!({
            "name": "alice-rerank-conn",
            "version": 1,
            "protocol": "http",
            "access_mode": "private",
            "credential": { "api_key": "cluster-rerank-secret" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/rerank"),
                "request_body": "{\"query\": \"${parameters.query}\", \"documents\": ${parameters.documents}}",
                "pre_process_function": "connector.pre_process.cohere.rerank",
                "post_process_function": "connector.post_process.cohere.rerank"
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{rconn}");
    let (st, rmodel) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/_plugins/_ml/models/_register?deploy=true",
        &json!({
            "name": "alice-rerank",
            "function_name": "remote",
            "model_group_id": mg_id,
            "connector_id": rconn["connector_id"],
            "model_config": { "model_type": "RERANK" }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{rmodel}");
    let rmid = rmodel["model_id"].as_str().expect("rmid").to_owned();

    for name in cluster.alive() {
        wait_for("ml models replicated", || async {
            let st = cluster.node(name).engine().expect("engine").ml_state();
            st.get_model(&mid).is_some() && st.get_model(&rmid).is_some()
        })
        .await;
    }

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "PUT",
        "/_ingest/pipeline/emb-pipe",
        &json!({
            "processors": [{
                "text_embedding": { "model_id": mid, "field_map": { "body": "emb" } }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{resp}");

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "PUT",
        "/_search/pipeline/resp-pipe",
        &json!({
            "response_processors": [{
                "rerank": {
                    "ml_opensearch": { "model_id": rmid },
                    "context": { "document_fields": ["body"] }
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{resp}");

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "PUT",
        "/docs",
        &json!({
            "settings": { "number_of_shards": 2, "number_of_replicas": 0, "index": { "knn": true } },
            "mappings": {
                "properties": {
                    "body": { "type": "text" },
                    "emb": { "type": "knn_vector", "dimension": 4 }
                }
            }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{resp}");
    let _ = cluster.wait_in_sync("docs", 1).await;

    // Confirm entry node `a` holds no copy of any shard of `docs`.
    let state = cluster.node(manager).cluster_core().expect("core").state();
    let meta = state.index_by_name("docs").expect("docs meta");
    let me = cluster
        .node(manager)
        .cluster_core()
        .expect("core")
        .node_id
        .clone();
    assert!(
        meta.unit_allocations().all(
            |(_, copies)| copies.primary.as_ref() != Some(&me) && !copies.in_sync.contains(&me)
        ),
        "entry node {manager} must not hold a copy of docs"
    );

    // Owner succeeds through entry node `a` (forwarded single write, split bulk, response pipeline).
    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "PUT",
        "/docs/_doc/1?pipeline=emb-pipe&refresh=true",
        &json!({ "body": "owner doc" }).to_string(),
    )
    .await;
    assert_eq!(st, 201, "{resp}");

    let bulk_ok = "{\"index\":{\"_index\":\"docs\",\"_id\":\"2\"}}\n{\"body\":\"owner bulk\"}\n";
    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/docs/_bulk?pipeline=emb-pipe&refresh=true",
        bulk_ok,
    )
    .await;
    assert_eq!(st, 200, "{resp}");
    assert_eq!(resp["items"][0]["index"]["status"], 201, "{resp}");

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&alice_auth),
        "POST",
        "/docs/_search?search_pipeline=resp-pipe",
        &json!({
            "query": { "match_all": {} },
            "ext": { "rerank": { "query_context": { "query_text": "owner" } } }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 200, "{resp}");

    // Bob is denied on all forwarded paths through entry node `a`.
    let denied_msg = "User doesn't have privilege to perform this operation on this model";
    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&bob_auth),
        "PUT",
        "/docs/_doc/3?pipeline=emb-pipe",
        &json!({ "body": "bob forbidden" }).to_string(),
    )
    .await;
    assert_eq!(st, 403, "{resp}");
    assert!(resp.to_string().contains(denied_msg), "{resp}");

    let bulk_bob = "{\"index\":{\"_index\":\"docs\",\"_id\":\"4\"}}\n{\"body\":\"bob bulk\"}\n";
    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&bob_auth),
        "POST",
        "/docs/_bulk?pipeline=emb-pipe",
        bulk_bob,
    )
    .await;
    assert_eq!(st, 200, "{resp}");
    assert_eq!(resp["items"][0]["index"]["status"], 403, "{resp}");
    assert!(
        resp["items"][0]["index"].to_string().contains(denied_msg),
        "{resp}"
    );

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&bob_auth),
        "POST",
        "/docs/_search",
        &json!({ "query": { "neural": { "emb": { "query_text": "owner", "model_id": mid, "k": 1 } } } }).to_string(),
    )
    .await;
    assert_eq!(st, 403, "{resp}");
    assert!(resp.to_string().contains(denied_msg), "{resp}");

    let (st, resp) = call_http(
        &cluster,
        manager,
        Some(&bob_auth),
        "POST",
        "/docs/_search?search_pipeline=resp-pipe",
        &json!({
            "query": { "match_all": {} },
            "ext": { "rerank": { "query_context": { "query_text": "owner" } } }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, 403, "{resp}");
    assert!(resp.to_string().contains(denied_msg), "{resp}");

    // Missing caller identity on a clustered node with enforced security must be refused.
    let entry_engine = cluster.node(manager).engine().expect("engine");
    let err = entry_engine
        .run_ingest_pipeline(
            "docs",
            Some("5"),
            None,
            br#"{"body":"no user"}"#,
            Some("emb-pipe"),
            None,
        )
        .expect_err("missing user must be refused");
    assert_eq!(err.status_code(), 403, "{err}");

    let job = quorix_http::engine::RoutedPipelineJob {
        index: "docs",
        id: Some("6"),
        routing: None,
        source: br#"{"body":"no user"}"#,
        override_pipeline: Some("emb-pipe"),
    };
    let batch = entry_engine.run_ingest_pipeline_batch(&[job], None);
    let err = batch[0]
        .as_ref()
        .expect_err("missing user batch must be refused");
    assert_eq!(err.status_code(), 403, "{err}");

    let _ = stop_tx.send(());
}
