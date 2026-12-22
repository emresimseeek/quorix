//! Local ML inference runtime: unified trait, model registry, pure-Rust `candle` encoder,
//! optional `ort` (`load-dynamic`) runtime, and content-addressed chunk storage.

pub mod candle_backend;
pub mod model_store;
pub mod ort_backend;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use quorix_common::QuorixError;
use serde::{Deserialize, Serialize};

pub use candle_backend::{
    BertConfig, BertLayerWeights, BertWeights, CandleBertBackend, MlmHeadWeights, RerankHeadWeights,
};
pub use model_store::{
    DEFAULT_CHUNK_SIZE, ModelArtifactManifest, ModelChunk, ModelChunkStore, ModelLifecycleState,
    ModelMetadata, NodeDeploymentStatus, StoredModelRecord, compute_xxh3_128_hex,
};
pub use ort_backend::{OrtBackend, OrtRuntimeConfig, discover_ort_dylib};

/// Task type executed by a local inference model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTaskType {
    /// Dense vector embedding model (MiniLM, BGE, E5, etc.).
    TextEmbedding,
    /// Learned sparse retrieval model (SPLADE).
    SparseEncoding,
    /// Pairwise cross-encoder reranker.
    CrossEncoderReranker,
}

/// On-disk serialization format of a local model artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    /// ONNX graph executed via dynamically loaded `libonnxruntime`.
    Onnx,
    /// HuggingFace Safetensors weights.
    Safetensors,
    /// Pure-Rust JSON/f32 BERT weights consumed directly by `CandleBertBackend`.
    CandleWeights,
}

/// Hardware execution provider for local inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// Universal CPU execution (always available, including static `musl` builds).
    #[default]
    Cpu,
    /// NVIDIA CUDA execution provider (Linux/Windows with CUDA libraries present).
    Cuda,
    /// NVIDIA TensorRT execution provider.
    TensorRt,
    /// Apple CoreML execution provider (macOS).
    CoreMl,
}

impl ExecutionProvider {
    /// Human-readable canonical provider name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
            Self::CoreMl => "coreml",
        }
    }

    /// Runtime probe returning the best available execution provider on the current host,
    /// falling back gracefully to [`ExecutionProvider::Cpu`].
    #[must_use]
    pub fn detect_best() -> Self {
        if Self::Cuda.is_likely_available() {
            Self::Cuda
        } else if Self::CoreMl.is_likely_available() {
            Self::CoreMl
        } else {
            Self::Cpu
        }
    }

    /// Lightweight runtime availability check with zero panics and graceful CPU fallback.
    #[must_use]
    pub fn is_likely_available(self) -> bool {
        match self {
            Self::Cpu => true,
            Self::CoreMl => cfg!(target_os = "macos"),
            Self::Cuda => {
                std::env::var_os("CUDA_PATH").is_some()
                    || std::path::Path::new("/usr/local/cuda/lib64/libcudart.so").exists()
                    || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libcuda.so.1").exists()
            }
            Self::TensorRt => {
                std::env::var_os("TENSORRT_PATH").is_some()
                    || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libnvinfer.so").exists()
            }
        }
    }

    /// Resolves a requested provider to the effective provider, falling back to `Cpu` if unavailable.
    #[must_use]
    pub fn resolve_or_fallback(self) -> Self {
        if self.is_likely_available() {
            self
        } else {
            Self::Cpu
        }
    }
}

/// Sequence pooling strategy for dense embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PoolingStrategy {
    /// Mean pooling weighted by `attention_mask` (MiniLM, E5, MPNet).
    #[default]
    Mean,
    /// First token (`[CLS]`) pooling (BGE, BERT).
    Cls,
}

/// Implementation kind backing a [`LocalInferenceBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalBackendKind {
    /// Pure-Rust `candle-core` backend.
    Candle,
    /// Dynamic `ort` (`dlopen`) ONNX Runtime backend.
    OnnxRuntime,
}

/// Configuration descriptor for registering or loading a local model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelConfig {
    /// Unique model identifier.
    pub model_id: String,
    /// Human-readable model name.
    pub name: String,
    /// Model version string.
    pub version: String,
    /// Inference task type.
    pub task_type: ModelTaskType,
    /// Artifact format.
    pub format: ModelFormat,
    /// Pooling strategy for dense embedding models.
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize dense embedding outputs.
    pub l2_normalize: bool,
    /// Maximum sequence length accepted by the tokenizer.
    pub max_seq_len: usize,
    /// Pruning threshold for SPLADE sparse weights.
    pub sparse_threshold: f32,
    /// Requested execution provider (falls back to CPU when unavailable).
    pub execution_provider: ExecutionProvider,
    /// Optional explicit path to `libonnxruntime.so` / `libonnxruntime.dylib`.
    pub dylib_path: Option<PathBuf>,
    /// Optional path to the local model artifact.
    pub model_path: Option<PathBuf>,
}

/// Unified interface implemented by local ML inference backends (`candle` and `ort`).
pub trait LocalInferenceBackend: Send + Sync {
    /// Returns the inference task supported by this loaded model.
    fn task_type(&self) -> ModelTaskType;

    /// Returns the runtime engine powering this backend.
    fn backend_kind(&self) -> LocalBackendKind;

    /// Returns the active execution provider after runtime fallback resolution.
    fn execution_provider(&self) -> ExecutionProvider;

    /// Computes dense embedding vectors for a batch of input texts.
    fn embed_dense(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError>;

    /// Encodes a batch of input texts into sparse SPLADE token-weight maps.
    fn encode_sparse(&self, texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError>;

    /// Scores `(query, document)` pairs using a cross-encoder reranker.
    fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError>;
}

/// L2-normalizes a vector in place. Leaves zero vectors unchanged.
pub fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= f64::EPSILON {
        return;
    }
    let inv = 1.0 / norm_sq.sqrt();
    for v in vec.iter_mut() {
        *v = (f64::from(*v) * inv) as f32;
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Computes cosine similarity between two equal-length vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Thread-safe registry mapping `model_id` to loaded [`LocalInferenceBackend`] instances.
#[derive(Default)]
pub struct LocalModelRegistry {
    models: RwLock<HashMap<String, Arc<dyn LocalInferenceBackend>>>,
}

impl LocalModelRegistry {
    /// Creates an empty local model registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a loaded backend under `model_id`.
    pub fn register(
        &self,
        model_id: impl Into<String>,
        backend: Arc<dyn LocalInferenceBackend>,
    ) -> Result<(), QuorixError> {
        let id = model_id.into();
        if id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id must not be empty".to_string(),
            });
        }
        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "local model registry write lock poisoned".to_string(),
            caused_by: None,
        })?;
        guard.insert(id, backend);
        Ok(())
    }

    /// Looks up a loaded backend by `model_id`.
    pub fn get(
        &self,
        model_id: &str,
    ) -> Result<Option<Arc<dyn LocalInferenceBackend>>, QuorixError> {
        let guard = self.models.read().map_err(|_| QuorixError::Internal {
            reason: "local model registry read lock poisoned".to_string(),
            caused_by: None,
        })?;
        Ok(guard.get(model_id).cloned())
    }

    /// Removes and returns a loaded backend by `model_id`.
    pub fn remove(
        &self,
        model_id: &str,
    ) -> Result<Option<Arc<dyn LocalInferenceBackend>>, QuorixError> {
        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "local model registry write lock poisoned".to_string(),
            caused_by: None,
        })?;
        Ok(guard.remove(model_id))
    }

    /// Returns the number of currently registered backends.
    pub fn len(&self) -> Result<usize, QuorixError> {
        let guard = self.models.read().map_err(|_| QuorixError::Internal {
            reason: "local model registry read lock poisoned".to_string(),
            caused_by: None,
        })?;
        Ok(guard.len())
    }

    /// Returns `true` when no backends are registered.
    pub fn is_empty(&self) -> Result<bool, QuorixError> {
        Ok(self.len()? == 0)
    }

    /// Lists all registered model IDs in sorted order.
    pub fn model_ids(&self) -> Result<Vec<String>, QuorixError> {
        let guard = self.models.read().map_err(|_| QuorixError::Internal {
            reason: "local model registry read lock poisoned".to_string(),
            caused_by: None,
        })?;
        let mut ids: Vec<String> = guard.keys().cloned().collect();
        ids.sort();
        Ok(ids)
    }
}
