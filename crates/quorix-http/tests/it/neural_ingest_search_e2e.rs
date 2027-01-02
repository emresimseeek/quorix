//! End-to-end HTTP integration tests for Neural Search ingest processors (`text_chunking`,
//! `text_embedding`, `text_image_embedding`, `sparse_encoding`), batched `_bulk` embedding
//! throughput, `neural` / `neural_sparse` / `hybrid` search, `rerank`, and
//! `retrieval_augmented_generation` response processors.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, QuorixResult};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_search::NeuralInferenceProvider;
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    handle: ServerHandle,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let info = NodeHandshakeInfo::default();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(10));
        let server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle,
        }
    }

    async fn send(&self, method: Method, path: &str, body: Option<&str>) -> (StatusCode, Value) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let payload = body.map(|b| Bytes::copy_from_slice(b.as_bytes()));
        let req_body = payload.map_or_else(FullBytesBody::empty, FullBytesBody::new);
        let mut builder = Request::builder().method(method).uri(path);
        if body.is_some() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let req = builder.body(req_body).expect("request");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!(
                "invalid json response ({e}): {}",
                String::from_utf8_lossy(&bytes)
            )
        });
        (status, json)
    }

    async fn shutdown(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

/// Deterministic semantic test provider that counts embed calls.
struct TestSemanticProvider {
    embed_calls: Arc<AtomicUsize>,
}

impl TestSemanticProvider {
    fn semantic_vec(text: &str) -> Vec<f32> {
        let lower = text.to_lowercase();
        let mut v = vec![0.0_f32; 4];
        if lower.contains("rust") || lower.contains("systems") || lower.contains("memory") {
            v[0] += 1.0;
        }
        if lower.contains("search") || lower.contains("vector") || lower.contains("hybrid") {
            v[1] += 1.0;
        }
        if lower.contains("pasta") || lower.contains("recipe") || lower.contains("italian") {
            v[2] += 1.0;
        }
        if lower.contains("image") || lower.contains("photo") || lower.contains("cat") {
            v[3] += 1.0;
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            v[0] = 1.0;
        }
        v
    }
}

impl NeuralInferenceProvider for TestSemanticProvider {
    fn embed_dense(&self, _model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        self.embed_calls.fetch_add(1, Ordering::Relaxed);
        Ok(texts.iter().map(|t| Self::semantic_vec(t)).collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        text: Option<&str>,
        image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        let mut combined = vec![0.0_f32; 4];
        if let Some(t) = text {
            for (c, x) in combined.iter_mut().zip(Self::semantic_vec(t)) {
                *c += x;
            }
        }
        if let Some(img) = image_b64 {
            for (c, x) in combined.iter_mut().zip(Self::semantic_vec(img)) {
                *c += x;
            }
        }
        let norm: f32 = combined.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut combined {
                *x /= norm;
            }
        }
        Ok(combined)
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut m = HashMap::new();
                for tok in t.split_whitespace() {
                    *m.entry(tok.to_lowercase()).or_insert(0.0) += 1.5;
                }
                m
            })
            .collect())
    }

    fn rerank(
        &self,
        _model_id: &str,
        _query: &str,
        documents: &[String],
    ) -> QuorixResult<Vec<f32>> {
        // Deliberately boost documents mentioning "rerank_winner" to prove reordering works.
        Ok(documents
            .iter()
            .map(|d| {
                if d.contains("rerank_winner") {
                    0.99
                } else if d.contains("rust") {
                    0.75
                } else {
                    0.10
                }
            })
            .collect())
    }

    fn generate_rag(
        &self,
        model_id: &str,
        prompt: &str,
        context_docs: &[String],
    ) -> QuorixResult<String> {
        Ok(format!(
            "RAG[{model_id}] ({prompt}) => {} docs",
            context_docs.len()
        ))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_neural_ingest_hybrid_rerank_and_rag_e2e() {
    let node = Node::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    node.engine
        .set_neural_provider(Arc::new(TestSemanticProvider {
            embed_calls: Arc::clone(&calls),
        }));

    // 1. Create ingest pipeline with text_chunking + text_embedding + sparse_encoding.
    let ingest_pipe = json!({
        "description": "chunk + embed + sparse",
        "processors": [
            {
                "text_chunking": {
                    "algorithm": {
                        "fixed_token_length": { "token_limit": 4, "overlap_rate": 0.25 }
                    },
                    "field_map": { "body": "chunks" }
                }
            },
            {
                "text_embedding": {
                    "model_id": "test-embed-v1",
                    "field_map": { "body": "body_embedding" }
                }
            },
            {
                "sparse_encoding": {
                    "model_id": "test-sparse-v1",
                    "prune_type": "top_k",
                    "prune_ratio": 3,
                    "field_map": { "body": "body_sparse" }
                }
            }
        ]
    });
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/neural_pipe",
            Some(&ingest_pipe.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 2. Create index with knn_vector field.
    let mapping = json!({
        "mappings": {
            "properties": {
                "title": { "type": "text" },
                "body": { "type": "text" },
                "body_embedding": { "type": "knn_vector", "dimension": 4 }
            }
        }
    });
    let (st, _) = node
        .send(Method::PUT, "/articles", Some(&mapping.to_string()))
        .await;
    assert_eq!(st, StatusCode::OK);

    // 3. Ingest 3 documents via _bulk using neural_pipe (must batch into 1 embed_dense call!).
    let bulk_body = [
        r#"{"index":{"_id":"1"}}"#,
        r#"{"title":"Rust Engine","body":"rust systems memory safe vector search engine fast"}"#,
        r#"{"index":{"_id":"2"}}"#,
        r#"{"title":"Italian Pasta","body":"italian pasta recipe cooking garlic tomato sauce"}"#,
        r#"{"index":{"_id":"3"}}"#,
        r#"{"title":"Hybrid Guide","body":"search vector hybrid guide rerank_winner"}"#,
        "",
    ]
    .join("\n");

    let (st, bulk_resp) = node
        .send(
            Method::POST,
            "/articles/_bulk?pipeline=neural_pipe&refresh=true",
            Some(&bulk_body),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bulk_resp["errors"], false);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "all 3 bulk docs must coalesce into 1 embed_dense call"
    );

    // Verify chunking + embedding + sparse_encoding outputs on doc 1.
    let (st, doc1) = node.send(Method::GET, "/articles/_doc/1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(doc1["_source"]["chunks"].as_array().unwrap().len() >= 2);
    assert_eq!(
        doc1["_source"]["body_embedding"].as_array().unwrap().len(),
        4
    );
    assert!(doc1["_source"]["body_sparse"].as_object().unwrap().len() <= 3);

    // 4. Verify `neural` semantic query ranks doc 1 above doc 2 (pasta).
    let neural_query = json!({
        "query": {
            "neural": {
                "body_embedding": {
                    "query_text": "rust systems memory",
                    "model_id": "test-embed-v1",
                    "k": 3
                }
            }
        }
    });
    let (st, resp) = node
        .send(
            Method::POST,
            "/articles/_search",
            Some(&neural_query.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["hits"]["hits"][0]["_id"], "1");

    // 5. Create search pipeline with RRF + rerank + RAG response processors.
    let search_pipe = json!({
        "phase_results_processors": [
            {
                "score-ranker-processor": {
                    "combination": {
                        "technique": "rrf",
                        "rank_constant": 60
                    }
                }
            }
        ],
        "response_processors": [
            {
                "rerank": {
                    "ml_opensearch": { "model_id": "test-rerank-v1" },
                    "context": { "document_fields": ["body"] }
                }
            },
            {
                "retrieval_augmented_generation": {
                    "model_id": "test-rag-v1",
                    "context_field_list": ["title", "body"],
                    "user_instructions": "Be concise"
                }
            }
        ]
    });
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/hybrid_rerank_rag",
            Some(&search_pipe.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 6. Execute hybrid (BM25 + neural) with RRF + rerank + RAG + verbose telemetry.
    let hybrid_query = json!({
        "query": {
            "hybrid": {
                "queries": [
                    { "match": { "body": "rust search" } },
                    {
                        "neural": {
                            "body_embedding": {
                                "query_text": "rust vector search",
                                "model_id": "test-embed-v1",
                                "k": 3
                            }
                        }
                    }
                ]
            }
        },
        "ext": { "rerank": { "query_context": { "query_text": "rust vector search" } } }
    });
    let (st, resp) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=hybrid_rerank_rag&verbose_pipeline=true",
            Some(&hybrid_query.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let hits = resp["hits"]["hits"].as_array().unwrap();
    assert!(!hits.is_empty());
    // Cross-encoder rerank must promote doc 3 ("rerank_winner") to rank 0!
    assert_eq!(hits[0]["_id"], "3");
    assert!((hits[0]["_score"].as_f64().unwrap() - 0.99).abs() < 1e-4);

    // Verify RAG answer & search_pipeline telemetry coexist under `ext`.
    let rag_answer = resp["ext"]["retrieval_augmented_generation"]["answer"]
        .as_str()
        .expect("RAG answer present");
    assert!(rag_answer.contains("test-rag-v1"));
    assert!(rag_answer.contains("Be concise"));
    assert_eq!(
        resp["ext"]["search_pipeline"]["pipeline_id"],
        "hybrid_rerank_rag"
    );

    // 7. Verify `text_image_embedding` ingest processor end-to-end.
    let mm_pipe = json!({
        "processors": [
            {
                "text_image_embedding": {
                    "model_id": "test-mm-v1",
                    "field_map": { "text": "caption", "image": "img_b64" },
                    "embedding": "mm_vec"
                }
            }
        ]
    });
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/mm_pipe",
            Some(&mm_pipe.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/articles/_doc/mm1?pipeline=mm_pipe&refresh=true",
            Some(r#"{"caption":"cute cat photo","img_b64":"cat image bytes"}"#),
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, mm_doc) = node.send(Method::GET, "/articles/_doc/mm1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(mm_doc["_source"]["mm_vec"].as_array().unwrap().len(), 4);

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_64_doc_text_embedding_uses_one_batched_call() {
    const N_DOCS: usize = 64;
    let node = Node::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    node.engine
        .set_neural_provider(Arc::new(TestSemanticProvider {
            embed_calls: Arc::clone(&calls),
        }));

    let pipe = json!({
        "processors": [
            {
                "text_embedding": {
                    "model_id": "bench-embed",
                    "field_map": { "body": "vec" }
                }
            }
        ]
    });
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/bench_pipe",
            Some(&pipe.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = node
        .send(
            Method::PUT,
            "/bench",
            Some(r#"{"mappings":{"properties":{"body":{"type":"text"},"vec":{"type":"knn_vector","dimension":4}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Unbatched single-doc ingest: one embed call per doc.
    for i in 0..N_DOCS {
        let body = format!(r#"{{"body":"rust vector search doc {i}"}}"#);
        let (st, _) = node
            .send(
                Method::PUT,
                &format!("/bench/_doc/s{i}?pipeline=bench_pipe"),
                Some(&body),
            )
            .await;
        assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    }
    let single_calls = calls.swap(0, Ordering::Relaxed);
    assert_eq!(single_calls, N_DOCS);

    // Batched `_bulk` ingest of 64 docs.
    let mut bulk = String::new();
    for i in 0..N_DOCS {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"b{i}\"}}}}\n"));
        bulk.push_str(&format!("{{\"body\":\"rust vector search doc {i}\"}}\n"));
    }
    let (st, resp) = node
        .send(
            Method::POST,
            "/bench/_bulk?pipeline=bench_pipe",
            Some(&bulk),
        )
        .await;
    let bulk_calls = calls.load(Ordering::Relaxed);

    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false);
    assert_eq!(
        bulk_calls, 1,
        "all 64 bulk docs must issue 1 batched embed_dense call"
    );

    node.shutdown().await;
}

/// Stub model provider that records model IDs used and fails only when input contains `FAIL_NOW`.
struct SelectiveSemanticProvider {
    dense_models: Arc<std::sync::Mutex<Vec<String>>>,
    sparse_models: Arc<std::sync::Mutex<Vec<String>>>,
}

impl NeuralInferenceProvider for SelectiveSemanticProvider {
    fn embed_dense(&self, model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        self.dense_models.lock().unwrap().push(model_id.to_owned());
        if texts.iter().any(|t| t.contains("FAIL_NOW")) {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: "simulated model error".to_owned(),
            });
        }
        Ok(texts
            .iter()
            .map(|t| TestSemanticProvider::semantic_vec(t))
            .collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0, 0.0, 0.0, 0.0])
    }

    fn encode_sparse(
        &self,
        model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        self.sparse_models.lock().unwrap().push(model_id.to_owned());
        if texts.iter().any(|t| t.contains("FAIL_NOW")) {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: "simulated sparse model error".to_owned(),
            });
        }
        Ok(texts
            .iter()
            .map(|t| {
                let mut m = HashMap::new();
                for tok in t.split_whitespace() {
                    *m.entry(tok.to_lowercase()).or_insert(0.0) += 1.5;
                }
                m
            })
            .collect())
    }

    fn rerank(
        &self,
        _model_id: &str,
        _query: &str,
        documents: &[String],
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0; documents.len()])
    }

    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _context_docs: &[String],
    ) -> QuorixResult<String> {
        Ok(String::new())
    }
}

async fn register_test_model(node: &Node, body: Value) -> String {
    let (st, resp) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(&body.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "register failed: {resp}");
    resp["model_id"].as_str().expect("model_id").to_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_field_dense_sparse_chunking_errors_and_fls() {
    let node = Node::start().await;
    let dense_models = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sparse_models = Arc::new(std::sync::Mutex::new(Vec::new()));
    node.engine
        .set_neural_provider(Arc::new(SelectiveSemanticProvider {
            dense_models: Arc::clone(&dense_models),
            sparse_models: Arc::clone(&sparse_models),
        }));

    let dense_id = register_test_model(
        &node,
        json!({
            "name": "dense-v1",
            "function_name": "TEXT_EMBEDDING",
            "model_config": {
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        }),
    )
    .await;
    let dense_search_id = register_test_model(
        &node,
        json!({
            "name": "dense-search-v1",
            "function_name": "REMOTE",
            "model_config": {
                "model_type": "TEXT_EMBEDDING",
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        }),
    )
    .await;
    let dense_dim8_id = register_test_model(
        &node,
        json!({
            "name": "dense-8",
            "function_name": "TEXT_EMBEDDING",
            "model_config": {
                "embedding_dimension": 8,
                "additional_config": { "space_type": "l2" }
            }
        }),
    )
    .await;
    let sparse_id = register_test_model(
        &node,
        json!({
            "name": "sparse-v1",
            "function_name": "SPARSE_ENCODING",
            "model_config": {}
        }),
    )
    .await;
    let bad_algo_id = register_test_model(
        &node,
        json!({
            "name": "qa-model",
            "function_name": "QUESTION_ANSWERING",
            "model_config": {}
        }),
    )
    .await;

    // Unknown, missing, and incompatible model errors.
    let (st, missing_err) = node
        .send(
            Method::PUT,
            "/bad_missing",
            Some(r#"{"mappings":{"properties":{"a":{"type":"semantic"}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        missing_err["error"]["reason"],
        "model_id is required for the semantic field at a"
    );

    let (st, unknown_err) = node
        .send(
            Method::PUT,
            "/bad_unknown",
            Some(r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"no-such-model"}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(unknown_err["error"]["type"], "runtime_exception");
    assert_eq!(
        unknown_err["error"]["reason"],
        "Failed to fetch model [no-such-model]: Failed to find model with the provided model id: no-such-model"
    );

    let (st, _) = node
        .send(
            Method::PUT,
            "/bad_algo",
            Some(
                &json!({
                    "mappings": { "properties": { "a": { "type": "semantic", "model_id": bad_algo_id } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = node
        .send(
            Method::PUT,
            "/bad_dense_on_sparse",
            Some(
                &json!({
                    "mappings": { "properties": { "a": { "type": "semantic", "model_id": sparse_id, "dense_embedding_config": { "method": { "name": "hnsw" } } } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = node
        .send(
            Method::PUT,
            "/bad_sparse_on_dense",
            Some(
                &json!({
                    "settings": { "index.knn": true },
                    "mappings": { "properties": { "a": { "type": "semantic", "model_id": dense_id, "sparse_encoding_config": { "prune_type": "top_k", "prune_ratio": 3 } } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 1. Dense non-chunked index with search_model_id.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense",
            Some(
                &json!({
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "title": { "type": "text" },
                            "passage": {
                                "type": "semantic",
                                "model_id": dense_id,
                                "search_model_id": dense_search_id
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let (st, map_resp) = node.send(Method::GET, "/sem_dense/_mapping", None).await;
    assert_eq!(st, StatusCode::OK);
    let props = &map_resp["sem_dense"]["mappings"]["properties"];
    assert_eq!(props["passage"]["type"], "semantic");
    assert_eq!(props["passage"]["raw_field_type"], "text");
    assert_eq!(
        props["passage_semantic_info"]["properties"]["embedding"]["type"],
        "knn_vector"
    );
    assert_eq!(
        props["passage_semantic_info"]["properties"]["embedding"]["dimension"],
        4
    );
    assert_eq!(
        props["passage_semantic_info"]["properties"]["embedding"]["method"]["name"],
        "hnsw"
    );
    assert_eq!(
        props["passage_semantic_info"]["properties"]["embedding"]["method"]["space_type"],
        "cosinesimil"
    );
    assert_eq!(
        props["passage_semantic_info"]["properties"]["model"]["properties"]["id"]["index"],
        false
    );

    // Updating model_id to a different dimension must fail.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense/_mapping",
            Some(
                &json!({
                    "properties": { "passage": { "type": "semantic", "model_id": dense_dim8_id } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // _doc (with ?pipeline=_none) still embeds; raw text stays searchable.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense/_doc/1?pipeline=_none&refresh=true",
            Some(r#"{"title":"Rust","passage":"rust systems memory safe"}"#),
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, doc1) = node.send(Method::GET, "/sem_dense/_doc/1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["embedding"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["model"]["id"],
        dense_id
    );
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["model"]["type"],
        "TEXT_EMBEDDING"
    );

    // Non-string semantic value fails with 400.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense/_doc/bad",
            Some(r#"{"passage":123}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // _bulk isolates model failure to the failing document only.
    let bulk = [
        r#"{"index":{"_id":"2"}}"#,
        r#"{"title":"Pasta","passage":"italian pasta recipe garlic"}"#,
        r#"{"index":{"_id":"3"}}"#,
        r#"{"title":"Bad","passage":"FAIL_NOW trigger error"}"#,
        "",
    ]
    .join("\n");
    let (st, bresp) = node
        .send(Method::POST, "/sem_dense/_bulk?refresh=true", Some(&bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bresp["errors"], true);
    let items = bresp["items"].as_array().unwrap();
    assert_eq!(items[0]["index"]["status"], 201);
    assert!(items[1]["index"]["status"].as_u64().unwrap() >= 400);

    // _update re-embeds the updated semantic field.
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_dense/_update/2?refresh=true",
            Some(r#"{"doc":{"passage":"cat image photo"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, doc2) = node.send(Method::GET, "/sem_dense/_doc/2", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        doc2["_source"]["passage_semantic_info"]["embedding"][3]
            .as_f64()
            .unwrap()
            > 0.5
    );

    // Raw text match query works.
    let (st, match_resp) = node
        .send(
            Method::POST,
            "/sem_dense/_search",
            Some(r#"{"query":{"match":{"passage":"systems"}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(match_resp["hits"]["hits"][0]["_id"], "1");

    // `neural` query without `model_id` uses `search_model_id`.
    dense_models.lock().unwrap().clear();
    let (st, nresp) = node
        .send(
            Method::POST,
            "/sem_dense/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust memory","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(nresp["hits"]["hits"][0]["_id"], "1");
    assert_eq!(
        dense_models.lock().unwrap().as_slice(),
        std::slice::from_ref(&dense_search_id)
    );

    // FLS hiding `passage` hides `passage_semantic_info` in field_caps and field_mappings.
    let hidden_sec = quorix_common::SecurityContext::unrestricted().with_fls(
        quorix_common::FlsPolicy::Exclude(vec!["passage".to_owned()]),
    );
    let (_, caps) = node
        .engine
        .field_caps(&["sem_dense".to_owned()], &[], &hidden_sec)
        .expect("field_caps fls");
    assert!(caps.contains_key("title"));
    assert!(!caps.contains_key("passage"));
    assert!(!caps.contains_key("passage_semantic_info"));
    assert!(!caps.contains_key("passage_semantic_info.embedding"));
    let fm_fls = node
        .engine
        .field_mappings(
            &["sem_dense".to_owned()],
            &[
                "title".to_owned(),
                "passage".to_owned(),
                "passage_semantic_info.embedding".to_owned(),
            ],
            &hidden_sec,
        )
        .expect("field_mappings fls");
    assert!(fm_fls["sem_dense"].contains_key("title"));
    assert!(!fm_fls["sem_dense"].contains_key("passage"));
    assert!(!fm_fls["sem_dense"].contains_key("passage_semantic_info.embedding"));

    // 2. Dense chunked index.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense_chunk",
            Some(
                &json!({
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "passage": {
                                "type": "semantic",
                                "model_id": dense_id,
                                "chunking": [{
                                    "algorithm": "fixed_token_length",
                                    "parameters": { "token_limit": 3, "overlap_rate": 0.0 }
                                }]
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense_chunk/_doc/c1?refresh=true",
            Some(r#"{"passage":"italian pasta recipe rust systems memory"}"#),
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_dense_chunk/_doc/c2?refresh=true",
            Some(r#"{"passage":"italian pasta recipe garlic tomato sauce"}"#),
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, cdoc) = node
        .send(Method::GET, "/sem_dense_chunk/_doc/c1", None)
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        cdoc["_source"]["passage_semantic_info"]["chunks"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let (st, cnresp) = node
        .send(
            Method::POST,
            "/sem_dense_chunk/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust systems","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cnresp["hits"]["hits"][0]["_id"], "c1");

    // 3. Sparse non-chunked index with custom semantic_info_field_name + pruning.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_sparse",
            Some(
                &json!({
                    "mappings": {
                        "properties": {
                            "body": {
                                "type": "semantic",
                                "model_id": sparse_id,
                                "semantic_info_field_name": "body_sem",
                                "sparse_encoding_config": { "prune_type": "top_k", "prune_ratio": 2 }
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, smap) = node.send(Method::GET, "/sem_sparse/_mapping", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        smap["sem_sparse"]["mappings"]["properties"]["body_sem"]["properties"]["embedding"]["type"],
        "rank_features"
    );
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_sparse/_doc/s1?refresh=true",
            Some(r#"{"body":"alpha beta gamma delta"}"#),
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, sdoc) = node.send(Method::GET, "/sem_sparse/_doc/s1", None).await;
    assert_eq!(st, StatusCode::OK);
    let pruned_emb = sdoc["_source"]["body_sem"]["embedding"]
        .as_object()
        .unwrap();
    assert_eq!(pruned_emb.len(), 2, "{sdoc}");
    assert!(
        pruned_emb.contains_key("alpha") && pruned_emb.contains_key("beta"),
        "{sdoc}"
    );
    let (st, snresp) = node
        .send(
            Method::POST,
            "/sem_sparse/_search",
            Some(r#"{"query":{"neural":{"body":{"query_text":"alpha beta"}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(snresp["hits"]["hits"][0]["_id"], "s1");

    // 4. Sparse chunked index + _reindex into sparse index.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_sparse_chunk",
            Some(
                &json!({
                    "mappings": {
                        "properties": {
                            "body": {
                                "type": "semantic",
                                "model_id": sparse_id,
                                "chunking": true
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::POST,
            "/_reindex?refresh=true",
            Some(r#"{"source":{"index":"sem_sparse"},"dest":{"index":"sem_sparse_chunk"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, scnresp) = node
        .send(
            Method::POST,
            "/sem_sparse_chunk/_search",
            Some(r#"{"query":{"neural":{"body":{"query_text":"alpha"}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(scnresp["hits"]["hits"][0]["_id"], "s1");

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_field_bulk_pipeline_through_write_alias() {
    let node = Node::start().await;
    node.engine
        .set_neural_provider(Arc::new(SelectiveSemanticProvider {
            dense_models: Arc::new(std::sync::Mutex::new(Vec::new())),
            sparse_models: Arc::new(std::sync::Mutex::new(Vec::new())),
        }));
    let dense_id = register_test_model(
        &node,
        json!({
            "name": "dense-alias",
            "function_name": "TEXT_EMBEDDING",
            "model_config": {
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        }),
    )
    .await;
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_backing",
            Some(
                &json!({
                    "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
                    "mappings": {
                        "properties": {
                            "passage": { "type": "semantic", "model_id": dense_id }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::POST,
            "/_aliases",
            Some(
                &json!({
                    "actions": [
                        { "add": { "index": "sem_backing", "alias": "sem_write", "is_write_index": true } }
                    ]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/sem_reroute_alias",
            Some(r#"{"processors":[{"set":{"field":"_index","value":"sem_write"}}]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/sem_tag",
            Some(r#"{"processors":[{"set":{"field":"tag","value":"ok"}}]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let bulk = concat!(
        "{\"index\":{\"_index\":\"sem_write\",\"_id\":\"a1\",\"pipeline\":\"sem_tag\"}}\n",
        "{\"passage\":\"alpha beta\"}\n",
        "{\"index\":{\"_index\":\"raw_in\",\"_id\":\"a2\",\"pipeline\":\"sem_reroute_alias\"}}\n",
        "{\"passage\":\"gamma delta\"}\n",
    );
    let (st, resp) = node
        .send(Method::POST, "/_bulk?refresh=true", Some(bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false, "{resp}");

    for id in ["a1", "a2"] {
        let (st, doc) = node
            .send(Method::GET, &format!("/sem_backing/_doc/{id}"), None)
            .await;
        assert_eq!(st, StatusCode::OK, "id={id}: {doc}");
        assert!(
            doc["_source"]["passage_semantic_info"]["embedding"]
                .as_array()
                .is_some_and(|v| v.len() == 4),
            "id={id}: {doc}"
        );
    }

    node.shutdown().await;
}

fn assert_model_unavailable(status: StatusCode, body: &Value, model_id: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert_eq!(
        body["error"]["type"], "illegal_argument_exception",
        "body={body}"
    );
    let reason = body["error"]["reason"].as_str().unwrap_or_default();
    let expected = format!(
        "model [{model_id}] cannot be called: this node does not support remote models yet"
    );
    assert!(
        reason.contains(&expected),
        "expected [{expected}] in [{reason}] (body={body})"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_provider_rejects_semantic_and_ingest_embeddings_with_partial_bulk_and_on_failure() {
    let node = Node::start().await;
    let dense_id = register_test_model(
        &node,
        json!({
            "name": "remote-dense",
            "function_name": "REMOTE",
            "model_config": {
                "model_type": "TEXT_EMBEDDING",
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        }),
    )
    .await;
    let sparse_id = register_test_model(
        &node,
        json!({
            "name": "remote-sparse",
            "function_name": "REMOTE",
            "model_config": { "model_type": "SPARSE_ENCODING" }
        }),
    )
    .await;

    // Creating, reading, and updating a semantic mapping keep working without a provider.
    let (st, r) = node
        .send(
            Method::PUT,
            "/sem_no_prov",
            Some(
                &json!({
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "title": { "type": "text" },
                            "passage": { "type": "semantic", "model_id": dense_id }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let (st, mapping) = node.send(Method::GET, "/sem_no_prov/_mapping", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        mapping["sem_no_prov"]["mappings"]["properties"]["passage"]["type"],
        "semantic"
    );
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_no_prov/_mapping",
            Some(&json!({ "properties": { "note": { "type": "keyword" } } }).to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Single document needing embedding fails cleanly.
    let (st, err) = node
        .send(
            Method::POST,
            "/sem_no_prov/_doc/need_emb",
            Some(r#"{"passage":"hello world"}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &dense_id);

    // Single documents without a value to embed succeed.
    for (id, doc) in [
        ("missing", r#"{"title":"no passage"}"#),
        ("null_val", r#"{"passage":null}"#),
        ("empty_val", r#"{"passage":""}"#),
    ] {
        let (st, ok) = node
            .send(Method::POST, &format!("/sem_no_prov/_doc/{id}"), Some(doc))
            .await;
        assert_eq!(st, StatusCode::CREATED, "id={id}: {ok}");
    }

    // Mixed bulk fails only the item that needs embedding; the others are written.
    let bulk = concat!(
        "{\"index\":{\"_id\":\"b_fail\"}}\n",
        "{\"passage\":\"needs vector\"}\n",
        "{\"index\":{\"_id\":\"b_missing\"}}\n",
        "{\"title\":\"kept\"}\n",
        "{\"index\":{\"_id\":\"b_null\"}}\n",
        "{\"passage\":null}\n",
        "{\"index\":{\"_id\":\"b_empty\"}}\n",
        "{\"passage\":\"\"}\n",
    );
    let (st, bresp) = node
        .send(Method::POST, "/sem_no_prov/_bulk?refresh=true", Some(bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bresp["errors"], true, "{bresp}");
    let items = bresp["items"].as_array().expect("bulk items");
    assert_eq!(items[0]["index"]["status"], 400, "{items:?}");
    assert_eq!(
        items[0]["index"]["error"]["type"], "illegal_argument_exception",
        "{items:?}"
    );
    assert!(
        items[0]["index"]["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains(&format!(
                "model [{dense_id}] cannot be called: this node does not support remote models yet"
            )),
        "{items:?}"
    );
    for idx in [1, 2, 3] {
        assert_eq!(items[idx]["index"]["status"], 201, "idx={idx}: {items:?}");
    }
    let (st, _) = node
        .send(Method::GET, "/sem_no_prov/_doc/b_fail", None)
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    for id in ["b_missing", "b_null", "b_empty"] {
        let (st, doc) = node
            .send(Method::GET, &format!("/sem_no_prov/_doc/{id}"), None)
            .await;
        assert_eq!(st, StatusCode::OK, "id={id}: {doc}");
        assert!(
            doc["_source"].get("passage_semantic_info").is_none(),
            "id={id}: {doc}"
        );
    }

    // Ingest pipelines fail when embedding is needed, skip empty/null/missing, and honor
    // on_failure / ignore_failure.
    for (pipe_id, body) in [
        (
            "p_dense",
            json!({
                "processors": [{
                    "text_embedding": {
                        "model_id": dense_id,
                        "field_map": { "body": "body_vec" }
                    }
                }]
            }),
        ),
        (
            "p_dense_on_failure",
            json!({
                "processors": [{
                    "text_embedding": {
                        "model_id": dense_id,
                        "field_map": { "body": "body_vec" },
                        "on_failure": [{ "set": { "field": "embed_failed", "value": true } }]
                    }
                }]
            }),
        ),
        (
            "p_dense_ignore",
            json!({
                "processors": [{
                    "text_embedding": {
                        "model_id": dense_id,
                        "field_map": { "body": "body_vec" },
                        "ignore_failure": true
                    }
                }]
            }),
        ),
        (
            "p_sparse",
            json!({
                "processors": [{
                    "sparse_encoding": {
                        "model_id": sparse_id,
                        "field_map": { "body": "body_sparse" }
                    }
                }]
            }),
        ),
        (
            "p_mm",
            json!({
                "processors": [{
                    "text_image_embedding": {
                        "model_id": dense_id,
                        "embedding": "mm_vec",
                        "field_map": { "text": "body" }
                    }
                }]
            }),
        ),
    ] {
        let (st, r) = node
            .send(
                Method::PUT,
                &format!("/_ingest/pipeline/{pipe_id}"),
                Some(&body.to_string()),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "{pipe_id}: {r}");
    }

    let (st, err) = node
        .send(
            Method::POST,
            "/plain_in/_doc/1?pipeline=p_dense",
            Some(r#"{"body":"hello"}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &dense_id);

    for (id, body) in [
        ("m", r#"{"title":"x"}"#),
        ("n", r#"{"body":null}"#),
        ("e", r#"{"body":""}"#),
    ] {
        let (st, ok) = node
            .send(
                Method::POST,
                &format!("/plain_in/_doc/{id}?pipeline=p_dense"),
                Some(body),
            )
            .await;
        assert_eq!(st, StatusCode::CREATED, "id={id}: {ok}");
    }

    let (st, ok) = node
        .send(
            Method::POST,
            "/plain_in/_doc/on_fail?pipeline=p_dense_on_failure",
            Some(r#"{"body":"hello"}"#),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED, "{ok}");
    let (st, doc) = node.send(Method::GET, "/plain_in/_doc/on_fail", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(doc["_source"]["embed_failed"], true, "{doc}");
    assert!(doc["_source"].get("body_vec").is_none(), "{doc}");

    let (st, ok) = node
        .send(
            Method::POST,
            "/plain_in/_doc/ignored?pipeline=p_dense_ignore",
            Some(r#"{"body":"hello"}"#),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED, "{ok}");
    let (st, doc) = node.send(Method::GET, "/plain_in/_doc/ignored", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(doc["_source"].get("body_vec").is_none(), "{doc}");

    let (st, err) = node
        .send(
            Method::POST,
            "/plain_in/_doc/sp?pipeline=p_sparse",
            Some(r#"{"body":"hello"}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &sparse_id);

    let (st, err) = node
        .send(
            Method::POST,
            "/plain_in/_doc/mm?pipeline=p_mm",
            Some(r#"{"body":"hello"}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &dense_id);

    // _simulate and _ml _predict fail with the same error.
    let (st, sim) = node
        .send(
            Method::POST,
            "/_ingest/pipeline/p_dense/_simulate",
            Some(r#"{"docs":[{"_source":{"body":"hello"}}]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{sim}");
    assert_eq!(
        sim["docs"][0]["error"]["type"], "illegal_argument_exception",
        "{sim}"
    );
    assert!(
        sim["docs"][0]["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains(&format!(
                "model [{dense_id}] cannot be called: this node does not support remote models yet"
            )),
        "{sim}"
    );

    let (st, err) = node
        .send(
            Method::POST,
            &format!("/_plugins/_ml/models/{dense_id}/_predict"),
            Some(r#"{"text_docs":["hello"]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body={err}");
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("missing connector_id"),
        "body={err}"
    );

    let (st, err) = node
        .send(
            Method::POST,
            &format!("/_plugins/_ml/_predict/TEXT_EMBEDDING/{dense_id}"),
            Some(r#"{"text_docs":["hello"]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body={err}");
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("missing connector_id"),
        "body={err}"
    );

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_provider_rejects_neural_queries_and_keeps_existing_vectors_readable() {
    let node = Node::start().await;
    let dense_id = register_test_model(
        &node,
        json!({
            "name": "remote-dense-q",
            "function_name": "REMOTE",
            "model_config": {
                "model_type": "TEXT_EMBEDDING",
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        }),
    )
    .await;
    let sparse_id = register_test_model(
        &node,
        json!({
            "name": "remote-sparse-q",
            "function_name": "REMOTE",
            "model_config": { "model_type": "SPARSE_ENCODING" }
        }),
    )
    .await;

    for (idx, model_id, knn) in [
        ("sem_dense_q", &dense_id, true),
        ("sem_sparse_q", &sparse_id, false),
    ] {
        let mut body = json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "passage": { "type": "semantic", "model_id": model_id, "skip_existing_embedding": true }
                }
            }
        });
        if knn {
            body["settings"] = json!({ "index.knn": true });
        }
        let (st, r) = node
            .send(Method::PUT, &format!("/{idx}"), Some(&body.to_string()))
            .await;
        assert_eq!(st, StatusCode::OK, "{idx}: {r}");
    }

    // Seed one document while a provider is explicitly configured, then clear it.
    node.engine
        .set_neural_provider(Arc::new(TestSemanticProvider {
            embed_calls: Arc::new(AtomicUsize::new(0)),
        }));
    let (st, r) = node
        .send(
            Method::POST,
            "/sem_dense_q/_doc/1?refresh=true",
            Some(r#"{"title":"rust","passage":"systems language"}"#),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED, "{r}");
    node.engine.clear_neural_provider();

    // Reading existing vectors and updating an unrelated field keep working with no provider.
    let (st, doc) = node.send(Method::GET, "/sem_dense_q/_doc/1", None).await;
    assert_eq!(st, StatusCode::OK, "{doc}");
    assert_eq!(
        doc["_source"]["passage_semantic_info"]["embedding"]
            .as_array()
            .map(Vec::len),
        Some(4)
    );
    let (st, upd) = node
        .send(
            Method::POST,
            "/sem_dense_q/_update/1?refresh=true",
            Some(r#"{"doc":{"title":"rust-updated"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{upd}");
    let (st, hits) = node
        .send(
            Method::POST,
            "/sem_dense_q/_search",
            Some(r#"{"query":{"match_all":{}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{hits}");
    assert_eq!(hits["hits"]["total"]["value"], 1);

    // Dense and sparse neural queries, and neural_sparse with query_text, fail cleanly.
    let (st, err) = node
        .send(
            Method::POST,
            "/sem_dense_q/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust"}}}}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &dense_id);

    let (st, err) = node
        .send(
            Method::POST,
            "/sem_sparse_q/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust"}}}}"#),
        )
        .await;
    assert_model_unavailable(st, &err, &sparse_id);

    let (st, err) = node
        .send(
            Method::POST,
            "/sem_sparse_q/_search",
            Some(
                &json!({
                    "query": {
                        "neural_sparse": {
                            "passage_semantic_info.embedding": {
                                "query_text": "rust",
                                "model_id": sparse_id
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_model_unavailable(st, &err, &sparse_id);

    // Client-supplied query_tokens still work without a provider.
    let (st, ok) = node
        .send(
            Method::POST,
            "/sem_sparse_q/_search",
            Some(
                r#"{"query":{"neural_sparse":{"passage_semantic_info.embedding":{"query_tokens":{"rust":2.0}}}}}"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{ok}");

    // Response processors requiring a model fail cleanly when no provider is configured, and
    // honor ignore_failure.
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/sp_rerank",
            Some(
                &json!({
                    "response_processors": [{
                        "rerank": {
                            "ml_opensearch": { "model_id": dense_id },
                            "context": { "document_fields": ["title"] }
                        }
                    }]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, err) = node
        .send(
            Method::POST,
            "/sem_dense_q/_search?search_pipeline=sp_rerank",
            Some(
                r#"{"query":{"match_all":{}},"ext":{"rerank":{"query_context":{"query_text":"rust"}}}}"#,
            ),
        )
        .await;
    assert_model_unavailable(st, &err, &dense_id);

    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/sp_rerank_ignore",
            Some(
                &json!({
                    "response_processors": [{
                        "rerank": {
                            "ignore_failure": true,
                            "ml_opensearch": { "model_id": dense_id },
                            "context": { "document_fields": ["title"] }
                        }
                    }]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, ok) = node
        .send(
            Method::POST,
            "/sem_dense_q/_search?search_pipeline=sp_rerank_ignore",
            Some(
                r#"{"query":{"match_all":{}},"ext":{"rerank":{"query_context":{"query_text":"rust"}}}}"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{ok}");

    node.shutdown().await;
}
