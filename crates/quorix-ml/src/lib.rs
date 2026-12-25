//! Remote ML/LLM connectors, optional pure-Rust `candle`, and dynamic ONNX Runtime micro-batching.

#![deny(unsafe_code)]

pub mod batch;
pub mod blueprints;
pub mod client;
pub mod connector;
pub mod credentials;
pub mod functions;
pub mod local;
pub mod neural_bridge;
pub mod service;
pub mod sigv4;
pub mod ssrf;
pub mod tokenizer;

pub use batch::{
    DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_QUEUE_DEPTH, DEFAULT_MAX_WAIT_MS, MAX_MAX_WAIT_MS,
    MIN_MAX_WAIT_MS, MicroBatchConfig, MicroBatchScheduler, MicroBatchStats, RequestControl,
    estimate_text_length,
};
pub use client::{
    CircuitBreakerState, ConnectorResponse, RemoteClientConfig, RemoteConnectorClient,
    RetrySchedule, compute_retry_backoff,
};
pub use connector::{
    ActionType, Connector, ConnectorAction, ConnectorClientConfig, ConnectorConfig,
    ConnectorProtocol, ConnectorView, DEFAULT_CONNECTION_TIMEOUT_SECS, DEFAULT_MAX_CONNECTION,
    DEFAULT_MAX_RETRY_TIMES, DEFAULT_MUTUAL_TLS_ENABLED, DEFAULT_READ_TIMEOUT_SECS,
    DEFAULT_RETRY_BACKOFF_MILLIS, DEFAULT_RETRY_BACKOFF_POLICY, DEFAULT_RETRY_TIMEOUT_SECONDS,
    DEFAULT_SKIP_SSL_VERIFICATION, HttpMethod, RetryBackoffPolicy, extract_embeddings,
    extract_jsonpath, extract_rerank_scores, extract_sparse_weights, extract_sparse_weights_batch,
    render_json_body_template, render_template,
};
pub use credentials::{
    AeadAlgorithm, ConnectorCredentials, CredentialMetadataView, DEK_LEN, EncryptedCredentialStore,
    EncryptedSecretEnvelope, KeyEncryptionProvider, ML_CONNECTOR_ALLOWED_ROLES, MockKmsProvider,
    NONCE_LEN, NodeRoleSet, SecretRoleScope, TAG_LEN, WrappedDek, ZeroizingDek, ZeroizingSecret,
    build_payload_aad, build_wrap_aad, credential_secret_name, validate_caller_ml_or_ingest,
    validate_connector_role_scope,
};
pub use functions::{
    apply_post_process, apply_pre_process, apply_rerank_pre_process, eval_connector_painless,
    extract_similarity_scores,
};
pub use local::{
    BertConfig, BertLayerWeights, BertWeights, CandleBertBackend, DEFAULT_CHUNK_SIZE,
    ExecutionProvider, LocalBackendKind, LocalInferenceBackend, LocalModelConfig,
    LocalModelRegistry, MlmHeadWeights, ModelArtifactManifest, ModelChunk, ModelChunkStore,
    ModelFormat, ModelLifecycleState, ModelMetadata, ModelTaskType, NodeDeploymentStatus,
    OrtBackend, OrtRuntimeConfig, PoolingStrategy, RerankHeadWeights, StoredModelRecord,
    compute_xxh3_128_hex, cosine_similarity, discover_ort_dylib, l2_normalize_in_place, sigmoid,
};
pub use neural_bridge::{QuorixMlNeuralProvider, RemoteModelBinding};
pub use service::{
    AgentRecord, AgentToolSpec, AgentType, AgenticMemoryEntry, InProcessMlTransport,
    LoadBalanceStrategy, ML_ACTION_PREFIX, MemoryContainerRecord, MemoryRecord, MessageRecord,
    MlClusterRouting, MlNodeInfo, MlNodeRouter, MlService, MlTaskRecord, MlTaskState,
    MlTransportDispatch, ModelController, ModelGroupAccessMode, ModelGroupRecord, ModelRecord,
    ModelState, RateLimiterConfig, ToolDescriptor, TraceRecord,
};
pub use sigv4::{
    AwsCredentials, SigV4SignedHeaders, derive_signing_key, format_amz_date, format_amz_date_now,
    sha256_hex, sign_request,
};
pub use ssrf::{
    ParsedUrl, SsrfPolicy, default_trusted_endpoint_regexes, is_blocked_ip, parse_http_url,
};
pub use tokenizer::{EncodedSequence, TokenizerConfig, WordPieceTokenizer};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-ml";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_vector::CRATE_NAME,
    quorix_search::CRATE_NAME,
];

/// Indicates whether the pure-Rust `candle` local inference backend is compiled in.
pub const CANDLE_BACKEND_SUPPORTED: bool = cfg!(feature = "candle");

/// Indicates whether dynamic `ort` (`dlopen`) support is compiled in for this target.
///
/// Static `musl` builds intentionally disable `ort` at compile time via `#[cfg(not(target_env = "musl"))]`.
pub const ONNX_RUNTIME_SUPPORTED: bool = cfg!(all(feature = "onnx", not(target_env = "musl")));

#[cfg(test)]
mod tests {
    use super::{CRATE_NAME, ONNX_RUNTIME_SUPPORTED};

    #[test]
    fn musl_disables_ort_support() {
        assert_eq!(CRATE_NAME, "quorix-ml");
        assert_eq!(
            std::hint::black_box(ONNX_RUNTIME_SUPPORTED),
            cfg!(all(feature = "onnx", not(target_env = "musl")))
        );
    }
}
