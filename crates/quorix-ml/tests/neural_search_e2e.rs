//! End-to-end integration tests for `QuorixMlNeuralProvider` bridging local `candle` /
//! `MicroBatchScheduler` and remote HTTP `RemoteConnectorClient` into `quorix-search`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use hyper::body::{Body, Bytes, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::QuorixError;
use quorix_ml::{
    ActionType, AeadAlgorithm, BertConfig, BertWeights, CandleBertBackend, Connector,
    ConnectorAction, ConnectorConfig, ConnectorCredentials, ConnectorProtocol, ExecutionProvider,
    HttpMethod, LocalBackendKind, LocalInferenceBackend, MicroBatchConfig, MockKmsProvider,
    ModelTaskType, NodeRoleSet, PoolingStrategy, QuorixMlNeuralProvider, RemoteClientConfig,
    RemoteConnectorClient, SecretRoleScope, SsrfPolicy, TokenizerConfig, WordPieceTokenizer,
    cosine_similarity,
};
use quorix_search::quorix_query::{
    EmbeddingProvider, MatchOperator, MatchQuery, NeuralSparseQuery, Query, TotalHits,
    TotalHitsRelation, ZeroTermsQuery,
};
use quorix_search::{
    NeuralEmbeddingAdapter, NeuralInferenceProvider, SearchHitDocument, SearchPipelineDefinition,
    SearchRequest, SearchResponse, rewrite_neural_sparse_queries,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;

fn sample_vocab() -> Vec<String> {
    vec![
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "rust", "search", "engine", "vector", "database",
        "cooking", "pasta", "recipe", "fast", "memory", "safe", "query", "hybrid", "neural",
        "rerank", "document",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

#[cfg(feature = "candle")]
fn build_candle_backend(task_type: ModelTaskType, seed: u64) -> Arc<dyn LocalInferenceBackend> {
    let vocab = sample_vocab();
    let tok = WordPieceTokenizer::from_vocab_list(
        vocab.clone(),
        TokenizerConfig::default().with_max_seq_len(32),
    )
    .expect("tokenizer");
    let cfg = BertConfig {
        vocab_size: vocab.len(),
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        intermediate_size: 32,
        max_position_embeddings: 32,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        pooling: PoolingStrategy::Mean,
        l2_normalize: true,
        sparse_threshold: 0.01,
    };
    let weights = BertWeights::deterministic(&cfg, seed).expect("deterministic weights");
    Arc::new(CandleBertBackend::new(cfg, &weights, tok, task_type).expect("candle backend"))
}

fn make_hit(id: &str, score: f32, source_json: &str) -> SearchHitDocument {
    SearchHitDocument {
        index: "docs".to_owned(),
        id: id.to_owned(),
        score: Some(score),
        segment_index: 0,
        doc_id: 0,
        source: Some(Bytes::copy_from_slice(source_json.as_bytes())),
        full_source: None,
        sort: Vec::new(),
        fields: BTreeMap::new(),
        explanation: None,
    }
}

fn make_search_response(hits: Vec<SearchHitDocument>) -> SearchResponse {
    let max_score = hits.iter().filter_map(|h| h.score).reduce(f32::max);
    let len = hits.len() as u64;
    SearchResponse {
        took_ms: 1,
        timed_out: false,
        total_hits: TotalHits {
            value: len,
            relation: TotalHitsRelation::Eq,
        },
        max_score,
        hits,
        rag_answer: None,
    }
}

struct FullBytes(Option<Bytes>);

impl Body for FullBytes {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        match self.0.take() {
            Some(b) if !b.is_empty() => {
                std::task::Poll::Ready(Some(Ok(hyper::body::Frame::data(b))))
            }
            _ => std::task::Poll::Ready(None),
        }
    }
}

async fn start_mock_ml_server() -> SocketAddr {
    let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .await
        .expect("bind mock server");
    let addr = listener.local_addr().expect("local addr");

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let svc = service_fn(|req: Request<Incoming>| async move {
                    let path = req.uri().path().to_owned();
                    let mut body = Vec::new();
                    let mut incoming = req.into_body();
                    let mut pinned = pin!(&mut incoming);
                    while let Some(frame_res) =
                        std::future::poll_fn(|cx| pinned.as_mut().poll_frame(cx)).await
                    {
                        if let Ok(frame) = frame_res
                            && let Ok(chunk) = frame.into_data()
                        {
                            body.extend_from_slice(&chunk);
                        }
                    }
                    let payload: Value =
                        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));

                    let resp_json = match path.as_str() {
                        "/embed" => {
                            let count = payload["texts"].as_array().map_or(1, std::vec::Vec::len);
                            let embeddings: Vec<Vec<f32>> = (0..count)
                                .map(|i| vec![(i + 1) as f32, 0.5, 0.25, 0.0])
                                .collect();
                            json!({ "embeddings": embeddings })
                        }
                        "/sparse" => {
                            json!({
                                "sparse": {
                                    "rust": 2.1,
                                    "search": 1.8
                                }
                            })
                        }
                        "/rerank" => {
                            let docs = payload["documents"].as_array().cloned().unwrap_or_default();
                            let scores: Vec<f64> = docs
                                .iter()
                                .map(|d| {
                                    let s = d.as_str().unwrap_or("").to_lowercase();
                                    if s.contains("rust") { 0.99 } else { 0.12 }
                                })
                                .collect();
                            json!({ "scores": scores })
                        }
                        "/rag" => {
                            let ctx = payload["context"].as_str().unwrap_or("");
                            json!({ "answer": format!("REMOTE_RAG_ANSWER: {ctx}") })
                        }
                        _ => json!({ "error": "not found" }),
                    };

                    let bytes = Bytes::from(resp_json.to_string());
                    Ok::<_, std::convert::Infallible>(
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(FullBytes(Some(bytes)))
                            .expect("resp"),
                    )
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    addr
}

#[cfg(feature = "candle")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn candle_local_bridge_dense_sparse_rerank_and_pipeline() {
    let client = RemoteConnectorClient::new(RemoteClientConfig::default());
    let bridge = Arc::new(QuorixMlNeuralProvider::new(client));

    let mb_cfg = MicroBatchConfig::default()
        .with_max_batch_size(16)
        .with_max_wait_ms(3);

    bridge
        .register_local_model(
            "candle-dense",
            build_candle_backend(ModelTaskType::TextEmbedding, 42),
            mb_cfg.clone(),
        )
        .expect("register dense");
    bridge
        .register_local_model(
            "candle-sparse",
            build_candle_backend(ModelTaskType::SparseEncoding, 43),
            mb_cfg.clone(),
        )
        .expect("register sparse");
    bridge
        .register_local_model(
            "candle-rerank",
            build_candle_backend(ModelTaskType::CrossEncoderReranker, 44),
            mb_cfg,
        )
        .expect("register rerank");

    // 1. Dense embeddings via MicroBatchScheduler + EmbeddingProvider adapter.
    let vecs = bridge
        .embed_dense(
            "candle-dense",
            &[
                "rust search engine".to_owned(),
                "rust search engine".to_owned(),
                "cooking pasta recipe".to_owned(),
            ],
        )
        .expect("embed_dense");
    assert_eq!(vecs.len(), 3);
    assert_eq!(vecs[0].len(), 16);
    assert!(cosine_similarity(&vecs[0], &vecs[1]) > 0.9999);

    let adapter = NeuralEmbeddingAdapter(Arc::clone(&bridge) as Arc<dyn NeuralInferenceProvider>);
    let single = adapter
        .embed_text(Some("candle-dense"), "rust search engine")
        .expect("adapter embed_text");
    assert!(cosine_similarity(&vecs[0], &single) > 0.9999);

    // 2. Sparse encoding + neural_sparse query rewrite.
    let sparse_q = Query::NeuralSparse(NeuralSparseQuery {
        field: "sparse_body".to_owned(),
        query_tokens: Vec::new(),
        model_id: Some("candle-sparse".to_owned()),
        query_text: Some("rust vector search".to_owned()),
        max_token_score: Some(5.0),
        method_parameters: None,
        boost: 1.0,
        name: None,
    });
    let (rewritten, count) =
        rewrite_neural_sparse_queries(&sparse_q, bridge.as_ref()).expect("rewrite sparse");
    assert_eq!(count, 1);
    if let Query::NeuralSparse(ns) = rewritten {
        assert!(!ns.query_tokens.is_empty());
    } else {
        panic!("expected NeuralSparse query");
    }

    // 3. Cross-encoder rerank + RAG via SearchPipelineDefinition.
    let pipeline_json = json!({
        "response_processors": [
            {
                "rerank": {
                    "ml_opensearch": { "model_id": "candle-rerank" },
                    "context": { "document_fields": ["title"] }
                }
            },
            {
                "retrieval_augmented_generation": {
                    "model_id": "candle-dense",
                    "context_field_list": ["title"],
                    "user_instructions": "Summarize"
                }
            }
        ]
    });
    let pipeline =
        SearchPipelineDefinition::parse("candle_pipe", pipeline_json.to_string().as_bytes())
            .expect("parse pipeline");

    let req = SearchRequest::new(
        "docs",
        Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: "title".to_owned(),
            query: "rust search engine".to_owned(),
            operator: MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
        }),
    );
    let mut resp = make_search_response(vec![
        make_hit("1", 0.5, r#"{"title":"cooking pasta recipe"}"#),
        make_hit("2", 0.4, r#"{"title":"rust search engine vector"}"#),
    ]);

    pipeline
        .execute_response_processors_with_neural(&mut resp, Some(&req), Some(bridge.as_ref()), None)
        .expect("execute response processors");

    assert_eq!(resp.hits.len(), 2);
    assert!(resp.hits[0].score.unwrap() >= resp.hits[1].score.unwrap());
    assert!(
        resp.rag_answer
            .as_deref()
            .is_some_and(|a| a.contains("candle-dense"))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_http_connector_bridge_e2e_pipeline() {
    let addr = start_mock_ml_server().await;
    let base_url = format!("http://{addr}");

    let pattern = format!(r"^http://127\.0\.0\.1:{}(?:/.*)?$", addr.port());
    let ssrf = SsrfPolicy::for_tests_with_patterns([pattern]).expect("ssrf");
    let client = RemoteConnectorClient::new(RemoteClientConfig {
        ssrf_policy: ssrf,
        max_retries: 0,
        ..Default::default()
    });
    let bridge = Arc::new(QuorixMlNeuralProvider::new(client));
    let kms = Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let roles = NodeRoleSet::ml_only();

    let make_connector = |id: &str, path: &str, body_tmpl: &str, post_path: &str| {
        let cfg = ConnectorConfig {
            name: id.to_owned(),
            description: None,
            version: "1".to_owned(),
            protocol: ConnectorProtocol::Http,
            parameters: BTreeMap::new(),
            actions: vec![ConnectorAction {
                action_type: ActionType::Predict,
                method: HttpMethod::Post,
                url: format!("{base_url}{path}"),
                headers: BTreeMap::from([(
                    "content-type".to_owned(),
                    "application/json".to_owned(),
                )]),
                request_body: Some(body_tmpl.to_owned()),
                pre_process_function: None,
                post_process_function: Some(post_path.to_owned()),
            }],
        };
        Connector::create(
            id,
            cfg,
            &ConnectorCredentials::default(),
            SecretRoleScope::ML.union(SecretRoleScope::INGEST),
            AeadAlgorithm::Aes256Gcm,
            1,
            kms.as_ref(),
        )
        .expect("connector")
    };

    bridge.register_remote_connector(
        "remote-embed",
        make_connector(
            "remote-embed",
            "/embed",
            r#"{"texts":${parameters.texts}}"#,
            "$.embeddings",
        ),
        Arc::clone(&kms) as Arc<dyn quorix_ml::KeyEncryptionProvider>,
        roles,
    );
    bridge.register_remote_connector(
        "remote-sparse",
        make_connector(
            "remote-sparse",
            "/sparse",
            r#"{"text":"${parameters.text}"}"#,
            "$.sparse",
        ),
        Arc::clone(&kms) as Arc<dyn quorix_ml::KeyEncryptionProvider>,
        roles,
    );
    bridge.register_remote_connector(
        "remote-rerank",
        make_connector(
            "remote-rerank",
            "/rerank",
            r#"{"query":"${parameters.query}","documents":${parameters.documents}}"#,
            "$.scores",
        ),
        Arc::clone(&kms) as Arc<dyn quorix_ml::KeyEncryptionProvider>,
        roles,
    );
    bridge.register_remote_connector(
        "remote-rag",
        make_connector(
            "remote-rag",
            "/rag",
            r#"{"prompt":"${parameters.prompt}","context":"${parameters.context}"}"#,
            "$.answer",
        ),
        Arc::clone(&kms) as Arc<dyn quorix_ml::KeyEncryptionProvider>,
        roles,
    );

    let vecs = bridge
        .embed_dense("remote-embed", &["alpha".to_owned(), "beta".to_owned()])
        .expect("remote embed_dense");
    assert_eq!(vecs.len(), 2);
    assert_eq!(vecs[0].len(), 4);

    let sparse = bridge
        .encode_sparse("remote-sparse", &["rust search".to_owned()])
        .expect("remote encode_sparse");
    assert_eq!(sparse.len(), 1);
    assert!(sparse[0].get("rust").copied().unwrap_or(0.0) > 2.0);

    let pipeline_json = json!({
        "response_processors": [
            {
                "rerank": {
                    "ml_opensearch": { "model_id": "remote-rerank" },
                    "context": { "document_fields": ["title"] }
                }
            },
            {
                "retrieval_augmented_generation": {
                    "model_id": "remote-rag",
                    "context_field_list": ["title"]
                }
            }
        ]
    });
    let pipeline =
        SearchPipelineDefinition::parse("remote_pipe", pipeline_json.to_string().as_bytes())
            .expect("parse remote pipeline");

    let req = SearchRequest::new(
        "docs",
        Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: "title".to_owned(),
            query: "rust search".to_owned(),
            operator: MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
        }),
    );
    // Hit "pasta" starts higher than hit "rust"; remote reranker must invert them!
    let mut resp = make_search_response(vec![
        make_hit("pasta", 0.9, r#"{"title":"cooking pasta"}"#),
        make_hit("rust", 0.2, r#"{"title":"rust search engine"}"#),
    ]);

    pipeline
        .execute_response_processors_with_neural(&mut resp, Some(&req), Some(bridge.as_ref()), None)
        .expect("execute remote response processors");

    assert_eq!(resp.hits[0].id, "rust");
    assert!((resp.hits[0].score.unwrap() - 0.99).abs() < 1e-4);
    assert_eq!(resp.hits[1].id, "pasta");
    assert!(
        resp.rag_answer
            .as_deref()
            .is_some_and(|a| a.starts_with("REMOTE_RAG_ANSWER:"))
    );
}

struct LatencySimBackend {
    batch_calls: Arc<AtomicUsize>,
    per_batch_delay: Duration,
}

impl LocalInferenceBackend for LatencySimBackend {
    fn task_type(&self) -> ModelTaskType {
        ModelTaskType::TextEmbedding
    }

    fn backend_kind(&self) -> LocalBackendKind {
        LocalBackendKind::Candle
    }

    fn execution_provider(&self) -> ExecutionProvider {
        ExecutionProvider::Cpu
    }

    fn embed_dense(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(self.per_batch_delay);
        Ok(texts
            .iter()
            .map(|t| vec![t.len() as f32, 1.0, 0.5, 0.25])
            .collect())
    }

    fn encode_sparse(&self, _texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
        Ok(Vec::new())
    }

    fn rerank(&self, _query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
        Ok(vec![0.5; documents.len()])
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn microbatched_64_doc_embed_throughput_exceeds_4x() {
    const N_DOCS: usize = 64;
    let delay = Duration::from_millis(3);

    let batch_calls = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(LatencySimBackend {
        batch_calls: Arc::clone(&batch_calls),
        per_batch_delay: delay,
    });

    let client = RemoteConnectorClient::new(RemoteClientConfig::default());
    let bridge = Arc::new(QuorixMlNeuralProvider::new(client));
    bridge
        .register_local_model(
            "sim-dense",
            backend,
            MicroBatchConfig::default()
                .with_max_batch_size(32)
                .with_max_wait_ms(4)
                .with_length_sort_enabled(false),
        )
        .expect("register sim model");

    let docs: Vec<String> = (0..N_DOCS)
        .map(|i| format!("document number {i} about distributed search"))
        .collect();

    // Unbatched single-doc baseline (64 sequential calls).
    let t_unbatched = Instant::now();
    for doc in &docs {
        let out = bridge
            .embed_dense("sim-dense", std::slice::from_ref(doc))
            .expect("single embed");
        assert_eq!(out.len(), 1);
    }
    let unbatched_elapsed = t_unbatched.elapsed();
    let unbatched_calls = batch_calls.swap(0, Ordering::Relaxed);
    assert_eq!(unbatched_calls, N_DOCS);

    // Micro-batched 64-doc call (all submitted concurrently into MicroBatchScheduler).
    let t_batched = Instant::now();
    let batched_out = bridge
        .embed_dense("sim-dense", &docs)
        .expect("batched embed");
    let batched_elapsed = t_batched.elapsed();
    let batched_calls = batch_calls.load(Ordering::Relaxed);

    assert_eq!(batched_out.len(), N_DOCS);
    assert!(
        batched_calls <= 4,
        "expected <= 4 coalesced micro-batches for {N_DOCS} docs, got {batched_calls}"
    );
    let speedup = unbatched_elapsed.as_secs_f64() / batched_elapsed.as_secs_f64().max(1e-6);
    println!(
        "microbatch_64_docs: unbatched={unbatched_elapsed:?} ({unbatched_calls} calls), \
         batched={batched_elapsed:?} ({batched_calls} calls), speedup={speedup:.2}x"
    );
    assert!(
        speedup >= 4.0,
        "expected micro-batched speedup >= 4.0x, got {speedup:.2}x"
    );
}
