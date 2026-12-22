//! Integration tests for the per-model dynamic micro-batching scheduler.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use quorix_common::{CancellationToken, QuorixError};
use quorix_ml::{
    ExecutionProvider, LocalBackendKind, LocalInferenceBackend, MicroBatchConfig,
    MicroBatchScheduler, ModelTaskType, RequestControl,
};

fn deterministic_embedding(text: &str) -> Vec<f32> {
    let mut vector = [0.0f32; 8];
    for (idx, byte) in text.bytes().enumerate() {
        vector[idx % 8] += f32::from(byte);
    }
    vector[0] += f32::from(u16::try_from(text.len()).unwrap_or(u16::MAX));
    vector[7] += f32::from(u16::try_from(text.chars().count()).unwrap_or(u16::MAX));
    vector.to_vec()
}

fn deterministic_sparse(text: &str) -> HashMap<String, f32> {
    let mut map = HashMap::new();
    for (idx, token) in text.split_whitespace().enumerate() {
        let emb = deterministic_embedding(token);
        let weight = (emb[0] % 97.0) + f32::from(u16::try_from(idx).unwrap_or(u16::MAX)) + 1.0;
        map.insert(token.to_owned(), weight);
    }
    if map.is_empty() {
        map.insert(text.to_owned(), 1.0);
    }
    map
}

fn deterministic_score(query: &str, document: &str) -> f32 {
    let q: f32 = query.bytes().map(f32::from).sum();
    let d: f32 = document.bytes().map(f32::from).sum();
    (q + d) / 100.0
}

struct Gate {
    released: Mutex<bool>,
    condition: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            released: Mutex::new(false),
            condition: Condvar::new(),
        })
    }

    fn release(&self) {
        let mut guard = self
            .released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = true;
        self.condition.notify_all();
    }

    fn wait(&self) {
        let mut guard = self
            .released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*guard {
            guard = self
                .condition
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

fn poisoned(lock: &str) -> QuorixError {
    QuorixError::Internal {
        reason: format!("test backend {lock} lock poisoned"),
        caused_by: None,
    }
}

struct DeterministicBackend {
    calls: AtomicUsize,
    started: AtomicUsize,
    dense_batch_sizes: Mutex<Vec<usize>>,
    total_padding_tokens: AtomicUsize,
    gate: Option<Arc<Gate>>,
    exec_lock: Mutex<()>,
}

impl DeterministicBackend {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            started: AtomicUsize::new(0),
            dense_batch_sizes: Mutex::new(Vec::new()),
            total_padding_tokens: AtomicUsize::new(0),
            gate: None,
            exec_lock: Mutex::new(()),
        }
    }

    fn with_gate(mut self, gate: Arc<Gate>) -> Self {
        self.gate = Some(gate);
        self
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn started(&self) -> usize {
        self.started.load(Ordering::SeqCst)
    }

    fn dense_batch_sizes(&self) -> Vec<usize> {
        self.dense_batch_sizes
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_else(|err| err.into_inner().clone())
    }

    fn total_padding_tokens(&self) -> usize {
        self.total_padding_tokens.load(Ordering::SeqCst)
    }
}

impl LocalInferenceBackend for DeterministicBackend {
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
        self.started.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.wait();
        }
        let _guard = self.exec_lock.lock().map_err(|_| poisoned("exec"))?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.dense_batch_sizes
            .lock()
            .map_err(|_| poisoned("dense_batch_sizes"))?
            .push(texts.len());

        let lengths: Vec<usize> = texts.iter().map(|text| text.chars().count()).collect();
        if let Some(&max_len) = lengths.iter().max() {
            let sum: usize = lengths.iter().sum();
            let padding = max_len.saturating_mul(lengths.len()).saturating_sub(sum);
            self.total_padding_tokens
                .fetch_add(padding, Ordering::Relaxed);
        }

        Ok(texts
            .iter()
            .map(|text| deterministic_embedding(text))
            .collect())
    }

    fn encode_sparse(&self, texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
        let _guard = self.exec_lock.lock().map_err(|_| poisoned("exec"))?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|text| deterministic_sparse(text))
            .collect())
    }

    fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
        let _guard = self.exec_lock.lock().map_err(|_| poisoned("exec"))?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(documents
            .iter()
            .map(|document| deterministic_score(query, document))
            .collect())
    }
}

async fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !predicate() {
        assert!(
            Instant::now() < deadline,
            "condition not satisfied before test timeout"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coalesces_requests_up_to_max_batch_size() {
    let backend = Arc::new(DeterministicBackend::new());
    let config = MicroBatchConfig::default()
        .with_max_batch_size(8)
        .with_max_wait_ms(30_000)
        .with_max_queue_depth(64);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let texts: Vec<String> = (0..8).map(|idx| format!("query-{idx:02}")).collect();
    let mut handles = Vec::new();
    for text in texts.clone() {
        let scheduler = Arc::clone(&scheduler);
        handles.push(tokio::spawn(
            async move { scheduler.embed_dense(text).await },
        ));
    }

    for (text, handle) in texts.iter().zip(handles) {
        let got = handle.await.expect("task join").expect("embed");
        assert_eq!(got, deterministic_embedding(text));
    }

    assert_eq!(backend.calls(), 1);
    assert_eq!(backend.dense_batch_sizes(), vec![8]);
    let stats = scheduler.stats();
    assert_eq!(stats.total_requests, 8);
    assert_eq!(stats.total_batches, 1);
    assert_eq!(stats.avg_batch_size, 8.0);
    scheduler.shutdown().await.expect("graceful shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timer_flushes_partial_batch() {
    let backend = Arc::new(DeterministicBackend::new());
    let config = MicroBatchConfig::default()
        .with_max_batch_size(16)
        .with_max_wait_ms(2)
        .with_max_queue_depth(64);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let got = scheduler
        .embed_dense("single partial batch request")
        .await
        .expect("embed");

    assert_eq!(got, deterministic_embedding("single partial batch request"));
    assert_eq!(backend.calls(), 1);
    assert_eq!(backend.dense_batch_sizes(), vec![1]);
    let stats = scheduler.stats();
    assert_eq!(stats.total_requests, 1);
    assert_eq!(stats.total_batches, 1);
    assert_eq!(stats.avg_batch_size, 1.0);
    scheduler.shutdown().await.expect("graceful shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn length_sort_preserves_bit_exact_results_and_reduces_padding() {
    let inputs = vec![
        "abcd".to_owned(),
        "x".repeat(40),
        "abcde".to_owned(),
        "y".repeat(40),
        "abce".to_owned(),
        "z".repeat(40),
        "abcdf".to_owned(),
        "w".repeat(40),
    ];
    let expected: Vec<Vec<f32>> = inputs
        .iter()
        .map(|text| deterministic_embedding(text))
        .collect();

    let backend = Arc::new(DeterministicBackend::new());
    let sorted_config = MicroBatchConfig::default()
        .with_max_batch_size(8)
        .with_max_wait_ms(30_000)
        .with_max_queue_depth(64);
    let scheduler = Arc::new(
        MicroBatchScheduler::new(backend.clone(), sorted_config).expect("create sorted scheduler"),
    );

    let mut handles = Vec::new();
    for text in inputs.clone() {
        let scheduler = Arc::clone(&scheduler);
        handles.push(tokio::spawn(
            async move { scheduler.embed_dense(text).await },
        ));
    }
    for (idx, handle) in handles.into_iter().enumerate() {
        let got = handle.await.expect("join").expect("sorted embed");
        assert_eq!(
            got, expected[idx],
            "caller {idx} received a different or mis-ordered embedding"
        );
    }

    assert_eq!(backend.calls(), 2);
    assert_eq!(backend.dense_batch_sizes(), vec![4, 4]);
    assert_eq!(backend.total_padding_tokens(), 2);
    let stats = scheduler.stats();
    assert_eq!(stats.total_batches, 2);
    assert_eq!(stats.avg_batch_size, 4.0);
    assert_eq!(
        stats.total_padding_tokens_saved, 140,
        "expected baseline padding 142 - actual padding 2 = 140 saved"
    );
    assert!(backend.total_padding_tokens() < 142);
    scheduler.shutdown().await.expect("shutdown sorted");

    let unsorted_backend = Arc::new(DeterministicBackend::new());
    let unsorted_config = MicroBatchConfig::default()
        .with_max_batch_size(8)
        .with_max_wait_ms(30_000)
        .with_max_queue_depth(64)
        .with_length_sort_enabled(false);
    let unsorted_scheduler = Arc::new(
        MicroBatchScheduler::new(unsorted_backend.clone(), unsorted_config)
            .expect("create unsorted scheduler"),
    );
    let mut handles = Vec::new();
    for text in inputs {
        let scheduler = Arc::clone(&unsorted_scheduler);
        handles.push(tokio::spawn(
            async move { scheduler.embed_dense(text).await },
        ));
    }
    for (idx, handle) in handles.into_iter().enumerate() {
        let got = handle.await.expect("join").expect("unsorted embed");
        assert_eq!(got, expected[idx]);
    }
    assert_eq!(unsorted_backend.calls(), 1);
    assert_eq!(unsorted_backend.total_padding_tokens(), 142);
    assert_eq!(unsorted_scheduler.stats().total_padding_tokens_saved, 0);
    unsorted_scheduler
        .shutdown()
        .await
        .expect("shutdown unsorted");
}

#[tokio::test(start_paused = true)]
async fn expired_cancelled_and_dropped_callers_are_pruned_before_backend() {
    let backend = Arc::new(DeterministicBackend::new());
    let config = MicroBatchConfig::default()
        .with_max_batch_size(8)
        .with_max_wait_ms(30)
        .with_max_queue_depth(16);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let token = CancellationToken::new();
    let cancel_scheduler = Arc::clone(&scheduler);
    let cancel_token = token.clone();
    let cancelled_handle = tokio::spawn(async move {
        cancel_scheduler
            .embed_dense_controlled(
                "cancelled request",
                RequestControl::new().with_cancel_token(cancel_token),
            )
            .await
    });

    let expired_scheduler = Arc::clone(&scheduler);
    let expired_handle = tokio::spawn(async move {
        expired_scheduler
            .embed_dense_controlled(
                "expired request",
                RequestControl::new().with_timeout(Duration::from_millis(2)),
            )
            .await
    });

    let dropped_scheduler = Arc::clone(&scheduler);
    let dropped_handle = tokio::spawn(async move {
        dropped_scheduler
            .embed_dense("dropped caller request")
            .await
    });

    let alive_scheduler = Arc::clone(&scheduler);
    let alive_handle =
        tokio::spawn(async move { alive_scheduler.embed_dense("alive request").await });

    tokio::time::sleep(Duration::from_millis(8)).await;
    token.cancel();
    dropped_handle.abort();

    let cancelled_err = cancelled_handle
        .await
        .expect("cancel join")
        .expect_err("cancelled request must fail");
    assert!(
        matches!(cancelled_err, QuorixError::TaskCancelled { .. }),
        "expected TaskCancelled, got {cancelled_err:?}"
    );

    let expired_err = expired_handle
        .await
        .expect("expired join")
        .expect_err("expired request must fail");
    assert!(
        matches!(expired_err, QuorixError::Timeout { .. }),
        "expected Timeout, got {expired_err:?}"
    );

    let alive_vec = alive_handle
        .await
        .expect("alive join")
        .expect("alive request should succeed");
    assert_eq!(alive_vec, deterministic_embedding("alive request"));

    assert_eq!(backend.calls(), 1);
    assert_eq!(backend.dense_batch_sizes(), vec![1]);
    let stats = scheduler.stats();
    assert_eq!(stats.total_requests, 4);
    assert_eq!(stats.dropped_cancelled, 2);
    assert_eq!(stats.dropped_expired, 1);
    assert_eq!(stats.total_batches, 1);
    assert_eq!(stats.avg_batch_size, 1.0);
    scheduler.shutdown().await.expect("graceful shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_backpressure_returns_structured_429() {
    let gate = Gate::new();
    let backend = Arc::new(DeterministicBackend::new().with_gate(Arc::clone(&gate)));
    let config = MicroBatchConfig::default()
        .with_max_batch_size(1)
        .with_max_wait_ms(5)
        .with_max_queue_depth(3);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let first_scheduler = Arc::clone(&scheduler);
    let first_handle = tokio::spawn(async move { first_scheduler.embed_dense("blocker").await });
    wait_until(|| backend.started() > 0).await;

    let q1_scheduler = Arc::clone(&scheduler);
    let q1_handle = tokio::spawn(async move { q1_scheduler.embed_dense("queued-1").await });
    let q2_scheduler = Arc::clone(&scheduler);
    let q2_handle = tokio::spawn(async move { q2_scheduler.embed_dense("queued-2").await });
    wait_until(|| scheduler.stats().total_requests == 3).await;

    let rejected = scheduler
        .embed_dense("overflow")
        .await
        .expect_err("queue overflow must be rejected");
    assert!(
        matches!(rejected, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking, got {rejected:?}"
    );
    assert_eq!(rejected.status_code(), 429);
    assert_eq!(scheduler.stats().queue_rejected, 1);

    gate.release();
    let first = first_handle.await.expect("join").expect("first");
    assert_eq!(first, deterministic_embedding("blocker"));
    let q1 = q1_handle.await.expect("join").expect("q1");
    assert_eq!(q1, deterministic_embedding("queued-1"));
    let q2 = q2_handle.await.expect("join").expect("q2");
    assert_eq!(q2, deterministic_embedding("queued-2"));
    assert_eq!(backend.calls(), 3);
    scheduler.shutdown().await.expect("graceful shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_drains_queued_requests_and_rejects_new_ones() {
    let backend = Arc::new(DeterministicBackend::new());
    let config = MicroBatchConfig::default()
        .with_max_batch_size(8)
        .with_max_wait_ms(30_000)
        .with_max_queue_depth(16);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let mut handles = Vec::new();
    for idx in 0..3 {
        let scheduler = Arc::clone(&scheduler);
        handles.push(tokio::spawn(async move {
            scheduler.embed_dense(format!("shutdown item {idx}")).await
        }));
    }
    wait_until(|| scheduler.stats().total_requests == 3).await;

    scheduler.shutdown().await.expect("graceful shutdown");

    for (idx, handle) in handles.into_iter().enumerate() {
        let got = handle.await.expect("join").expect("drained request");
        assert_eq!(
            got,
            deterministic_embedding(&format!("shutdown item {idx}"))
        );
    }
    assert_eq!(backend.calls(), 1);
    assert_eq!(backend.dense_batch_sizes(), vec![3]);

    let rejected = scheduler
        .embed_dense("after shutdown")
        .await
        .expect_err("requests after shutdown must fail");
    assert!(
        matches!(rejected, QuorixError::ServiceUnavailable { .. }),
        "expected ServiceUnavailable, got {rejected:?}"
    );
    assert_eq!(scheduler.stats().total_batches, 1);
    scheduler.shutdown().await.expect("idempotent shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batches_sparse_encoding_and_same_query_rerank_requests() {
    let backend = Arc::new(DeterministicBackend::new());
    let config = MicroBatchConfig::default()
        .with_max_batch_size(5)
        .with_max_wait_ms(30_000)
        .with_max_queue_depth(32);
    let scheduler =
        Arc::new(MicroBatchScheduler::new(backend.clone(), config).expect("create scheduler"));

    let sparse_texts = ["rust search", "vector engine", "fast query"];

    let mut sparse_handles = Vec::new();
    for text in sparse_texts {
        let scheduler = Arc::clone(&scheduler);
        sparse_handles.push(tokio::spawn(
            async move { scheduler.encode_sparse(text).await },
        ));
    }

    let query = "rust search";
    let docs0 = vec!["relevant rust search".to_owned(), "other doc".to_owned()];
    let docs1 = vec!["second request doc".to_owned()];
    let s0 = Arc::clone(&scheduler);
    let q0 = query.to_owned();
    let h0 = tokio::spawn(async move { s0.rerank(q0, docs0).await });
    let s1 = Arc::clone(&scheduler);
    let q1 = query.to_owned();
    let h1 = tokio::spawn(async move { s1.rerank(q1, docs1).await });

    // The fifth queued request fills the batch, so all five flush together.
    for (text, handle) in sparse_texts.iter().zip(sparse_handles) {
        let got = handle.await.expect("join").expect("sparse");
        assert_eq!(got, deterministic_sparse(text));
    }
    let scores0 = h0.await.expect("join").expect("rerank0");
    let scores1 = h1.await.expect("join").expect("rerank1");
    assert_eq!(
        scores0,
        vec![
            deterministic_score(query, "relevant rust search"),
            deterministic_score(query, "other doc"),
        ]
    );
    assert_eq!(
        scores1,
        vec![deterministic_score(query, "second request doc")]
    );
    assert_eq!(backend.calls(), 2, "one sparse batch + one rerank batch");
    let stats = scheduler.stats();
    assert_eq!(stats.total_requests, 5);
    assert_eq!(stats.total_batches, 2);
    scheduler.shutdown().await.expect("graceful shutdown");
}

#[cfg(feature = "candle")]
struct RecordingCandleBackend {
    inner: quorix_ml::CandleBertBackend,
    calls: AtomicUsize,
}

#[cfg(feature = "candle")]
impl LocalInferenceBackend for RecordingCandleBackend {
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
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.embed_dense(texts)
    }

    fn encode_sparse(&self, texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
        self.inner.encode_sparse(texts)
    }

    fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
        self.inner.rerank(query, documents)
    }
}

#[cfg(feature = "candle")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_candle_backend_batched_embeddings_match_unbatched_results() {
    use quorix_ml::{
        BertConfig, BertWeights, CandleBertBackend, PoolingStrategy, TokenizerConfig,
        WordPieceTokenizer,
    };

    let vocab: Vec<String> = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "search", "engine", "vector", "banana",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let tokenizer =
        WordPieceTokenizer::from_vocab_list(vocab, TokenizerConfig::default().with_max_seq_len(16))
            .expect("tokenizer");
    let config = BertConfig {
        vocab_size: tokenizer.vocab_size(),
        hidden_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        intermediate_size: 16,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-5,
        pooling: PoolingStrategy::Mean,
        l2_normalize: true,
        sparse_threshold: 0.0,
    };
    let weights = BertWeights::deterministic(&config, 123).expect("weights");
    let inner = CandleBertBackend::new(config, &weights, tokenizer, ModelTaskType::TextEmbedding)
        .expect("candle backend");

    let words = ["search", "engine", "vector", "banana"];
    let texts: Vec<String> = (0..32)
        .map(|idx| {
            let a = words[idx % 4];
            let b = words[(idx / 4) % 4];
            let c = words[(idx / 16) % 4];
            format!("{a} {b} {c}")
        })
        .collect();

    let expected: Vec<Vec<f32>> = texts
        .iter()
        .map(|text| {
            inner
                .embed_dense(&[text.as_str()])
                .expect("unbatched candle")
                .remove(0)
        })
        .collect();

    let backend = Arc::new(RecordingCandleBackend {
        inner,
        calls: AtomicUsize::new(0),
    });
    let scheduler = Arc::new(
        MicroBatchScheduler::new(
            backend.clone(),
            MicroBatchConfig::default()
                .with_max_batch_size(32)
                .with_max_wait_ms(30_000)
                .with_max_queue_depth(128),
        )
        .expect("create scheduler"),
    );

    let mut handles = Vec::new();
    for (idx, text) in texts.into_iter().enumerate() {
        let scheduler = Arc::clone(&scheduler);
        let expected = expected[idx].clone();
        handles.push(tokio::spawn(async move {
            let got = scheduler.embed_dense(text).await.expect("candle batched");
            assert_eq!(got.len(), expected.len());
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "live candle batched embedding diverged from unbatched by {max_diff}"
            );
        }));
    }
    for handle in handles {
        handle.await.expect("join");
    }

    assert_eq!(
        backend.calls.load(Ordering::SeqCst),
        1,
        "expected a single live candle batch for uniform-length inputs"
    );
    let stats = scheduler.stats();
    assert_eq!(stats.total_requests, 32);
    assert_eq!(stats.total_batches, 1);
    assert_eq!(stats.avg_batch_size, 32.0);
    scheduler.shutdown().await.expect("graceful shutdown");
}
