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
use std::time::{Duration, Instant};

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
        let engine = SingleNodeEngine::new().expect("engine");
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

/// Deterministic semantic test provider with configurable per-batch latency so we can verify
/// both ranking quality and `_bulk` batch coalescing speedup.
struct TestSemanticProvider {
    embed_calls: Arc<AtomicUsize>,
    per_batch_delay: Duration,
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
        if !self.per_batch_delay.is_zero() {
            std::thread::sleep(self.per_batch_delay);
        }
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
            per_batch_delay: Duration::ZERO,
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
                        "parameters": { "rank_constant": 60 }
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
        }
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
async fn bulk_64_doc_text_embedding_throughput_exceeds_4x() {
    const N_DOCS: usize = 64;
    let node = Node::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    node.engine
        .set_neural_provider(Arc::new(TestSemanticProvider {
            embed_calls: Arc::clone(&calls),
            per_batch_delay: Duration::from_millis(2),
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

    // Unbatched single-doc ingest baseline.
    let t_single = Instant::now();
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
    let single_elapsed = t_single.elapsed();
    let single_calls = calls.swap(0, Ordering::Relaxed);
    assert_eq!(single_calls, N_DOCS);

    // Batched `_bulk` ingest of 64 docs.
    let mut bulk = String::new();
    for i in 0..N_DOCS {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"b{i}\"}}}}\n"));
        bulk.push_str(&format!("{{\"body\":\"rust vector search doc {i}\"}}\n"));
    }
    let t_bulk = Instant::now();
    let (st, resp) = node
        .send(
            Method::POST,
            "/bench/_bulk?pipeline=bench_pipe",
            Some(&bulk),
        )
        .await;
    let bulk_elapsed = t_bulk.elapsed();
    let bulk_calls = calls.load(Ordering::Relaxed);

    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false);
    assert_eq!(
        bulk_calls, 1,
        "all 64 bulk docs must issue 1 batched embed_dense call"
    );

    let speedup = single_elapsed.as_secs_f64() / bulk_elapsed.as_secs_f64().max(1e-6);
    println!(
        "http_bulk_64_docs: single={single_elapsed:?} ({single_calls} calls), \
         bulk={bulk_elapsed:?} ({bulk_calls} calls), speedup={speedup:.2}x"
    );
    assert!(
        speedup >= 4.0,
        "expected _bulk batched embedding speedup >= 4.0x, got {speedup:.2}x"
    );

    node.shutdown().await;
}
