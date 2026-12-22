//! Dynamic ONNX Runtime (`ort` with `load-dynamic` / `dlopen`) local inference backend.
//!
//! Static `musl` builds and builds without `--features onnx` compile a zero-dependency stub
//! returning structured [`QuorixError::ServiceUnavailable`] errors. This module never hard-links
//! `libonnxruntime` and never panics when the host shared library is absent.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use quorix_common::QuorixError;
use serde::{Deserialize, Serialize};

use crate::tokenizer::WordPieceTokenizer;

use super::{
    ExecutionProvider, LocalBackendKind, LocalInferenceBackend, ModelTaskType, PoolingStrategy,
};

/// Environment variable honored by `ort` (`load-dynamic`) and [`discover_ort_dylib`].
pub const ORT_DYLIB_PATH_ENV: &str = "ORT_DYLIB_PATH";

/// Configuration for loading an ONNX model through dynamically loaded `libonnxruntime`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrtRuntimeConfig {
    /// Optional explicit path to `libonnxruntime.so` / `libonnxruntime.dylib`.
    pub dylib_path: Option<PathBuf>,
    /// Path to the `.onnx` model file.
    pub model_path: PathBuf,
    /// Task type executed by the ONNX model.
    pub task_type: ModelTaskType,
    /// Pooling strategy for dense embeddings when the model outputs 3D hidden states `[B, S, H]`.
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize dense embeddings.
    pub l2_normalize: bool,
    /// Pruning threshold for SPLADE sparse weights.
    pub sparse_threshold: f32,
    /// Requested execution provider (automatically falls back to `Cpu` when unavailable).
    pub requested_provider: ExecutionProvider,
    /// Optional intra-op thread count override.
    pub intra_op_threads: Option<usize>,
}

/// Candidate shared library paths checked during runtime `dlopen` auto-discovery.
#[must_use]
pub fn default_dylib_candidates() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &[
            "libonnxruntime.dylib",
            "/opt/homebrew/lib/libonnxruntime.dylib",
            "/usr/local/lib/libonnxruntime.dylib",
        ]
    } else if cfg!(target_os = "windows") {
        &["onnxruntime.dll"]
    } else {
        &[
            "libonnxruntime.so",
            "libonnxruntime.so.1",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
            "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
            "/usr/local/lib/libonnxruntime.so",
            "/usr/lib/libonnxruntime.so",
        ]
    }
}

/// Discovers a host `libonnxruntime` shared library path without panicking or loading it.
///
/// Precedence:
/// 1. `explicit` path (if provided and exists on disk)
/// 2. `ORT_DYLIB_PATH` environment variable (if set and exists on disk)
/// 3. Standard Linux / macOS system library paths from [`default_dylib_candidates`]
#[must_use]
pub fn discover_ort_dylib(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit
        && path.is_file()
    {
        return Some(path.to_path_buf());
    }
    if let Some(env_val) = std::env::var_os(ORT_DYLIB_PATH_ENV) {
        let env_path = PathBuf::from(env_val);
        if env_path.is_file() {
            return Some(env_path);
        }
    }
    for candidate in default_dylib_candidates() {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

#[cfg(all(feature = "onnx", not(target_env = "musl")))]
mod inner {
    use std::sync::Mutex;

    use ort::ep::CPU;
    use ort::session::Session;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::value::Tensor;

    use super::*;
    use crate::local::{l2_normalize_in_place, sigmoid};
    use crate::tokenizer::EncodedSequence;

    /// Dynamic `ort` (`load-dynamic`) ONNX Runtime inference backend.
    pub struct OrtBackend {
        config: OrtRuntimeConfig,
        tokenizer: WordPieceTokenizer,
        active_provider: ExecutionProvider,
        dylib_path: PathBuf,
        session: Mutex<Session>,
    }

    impl OrtBackend {
        /// Discovers and dynamically loads `libonnxruntime` (`dlopen`), initializes a session for
        /// `config.model_path`, and resolves execution provider fallback to CPU.
        pub fn load(
            config: OrtRuntimeConfig,
            tokenizer: WordPieceTokenizer,
        ) -> Result<Self, QuorixError> {
            let dylib_path =
                discover_ort_dylib(config.dylib_path.as_deref()).ok_or_else(|| {
                    QuorixError::ServiceUnavailable {
                        reason: format!(
                            "ONNX Runtime shared library not found; set {ORT_DYLIB_PATH_ENV} or install libonnxruntime (checked explicit path and standard system locations)"
                        ),
                    }
                })?;

            if !config.model_path.is_file() {
                return Err(QuorixError::ResourceNotFound {
                    resource_type: "onnx_model".to_string(),
                    resource_id: config.model_path.display().to_string(),
                    reason: format!(
                        "ONNX model file does not exist: {}",
                        config.model_path.display()
                    ),
                });
            }

            let env_builder =
                ort::init_from(&dylib_path).map_err(|err| QuorixError::ServiceUnavailable {
                    reason: format!(
                        "failed to dynamically load ONNX Runtime from '{}': {err}",
                        dylib_path.display()
                    ),
                })?;
            let env = env_builder.build().map_err(ort_err)?;

            let active_provider = config.requested_provider.resolve_or_fallback();

            let mut builder = Session::builder(&env)
                .map_err(ort_err)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(ort_err)?
                .with_execution_providers([CPU::default().build()])
                .map_err(ort_err)?;

            if let Some(threads) = config.intra_op_threads
                && threads > 0
            {
                builder = builder.with_intra_threads(threads).map_err(ort_err)?;
            }

            let session = builder
                .commit_from_file(&config.model_path)
                .map_err(ort_err)?;

            Ok(Self {
                config,
                tokenizer,
                active_provider,
                dylib_path,
                session: Mutex::new(session),
            })
        }

        /// Returns the resolved path of the dynamically loaded `libonnxruntime` library.
        #[must_use]
        pub fn dylib_path(&self) -> &Path {
            &self.dylib_path
        }

        fn run_batch(
            &self,
            batch: &[EncodedSequence],
        ) -> Result<(Vec<usize>, Vec<f32>), QuorixError> {
            let bsz = batch.len();
            let seq_len = batch.first().map(EncodedSequence::len).unwrap_or(0);

            let mut input_ids = Vec::with_capacity(bsz * seq_len);
            let mut attention_mask = Vec::with_capacity(bsz * seq_len);
            let mut token_type_ids = Vec::with_capacity(bsz * seq_len);

            for seq in batch {
                input_ids.extend(seq.input_ids.iter().map(|&v| i64::from(v)));
                attention_mask.extend(seq.attention_mask.iter().map(|&v| i64::from(v)));
                token_type_ids.extend(seq.token_type_ids.iter().map(|&v| i64::from(v)));
            }

            let ids_t = Tensor::from_array(([bsz, seq_len], input_ids)).map_err(ort_err)?;
            let mask_t = Tensor::from_array(([bsz, seq_len], attention_mask)).map_err(ort_err)?;
            let types_t = Tensor::from_array(([bsz, seq_len], token_type_ids)).map_err(ort_err)?;

            let mut session = self.session.lock().map_err(|_| QuorixError::Internal {
                reason: "ONNX session mutex poisoned".to_string(),
                caused_by: None,
            })?;

            let has_token_type_ids = session
                .inputs()
                .iter()
                .any(|inp| inp.name() == "token_type_ids");

            let outputs = if has_token_type_ids {
                session
                    .run(ort::inputs![
                        "input_ids" => ids_t,
                        "attention_mask" => mask_t,
                        "token_type_ids" => types_t,
                    ])
                    .map_err(ort_err)?
            } else {
                session
                    .run(ort::inputs![
                        "input_ids" => ids_t,
                        "attention_mask" => mask_t,
                    ])
                    .map_err(ort_err)?
            };

            let (_name, first_out) =
                outputs.iter().next().ok_or_else(|| QuorixError::Internal {
                    reason: "ONNX session returned zero outputs".to_string(),
                    caused_by: None,
                })?;
            let (shape, data) = first_out.try_extract_tensor::<f32>().map_err(ort_err)?;
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            Ok((dims, data.to_vec()))
        }
    }

    impl LocalInferenceBackend for OrtBackend {
        fn task_type(&self) -> ModelTaskType {
            self.config.task_type
        }

        fn backend_kind(&self) -> LocalBackendKind {
            LocalBackendKind::OnnxRuntime
        }

        fn execution_provider(&self) -> ExecutionProvider {
            self.active_provider
        }

        fn embed_dense(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError> {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let batch = self.tokenizer.encode_batch(texts)?;
            let (dims, data) = self.run_batch(&batch)?;
            let bsz = batch.len();

            let mut embeddings = match dims.as_slice() {
                [b, h] if *b == bsz => data
                    .chunks_exact(*h)
                    .map(|chunk| chunk.to_vec())
                    .collect::<Vec<_>>(),
                [b, s, h] if *b == bsz => {
                    let mut out = Vec::with_capacity(bsz);
                    for (bi, seq) in batch.iter().enumerate() {
                        let base = bi * s * h;
                        let mut vec = vec![0.0f32; *h];
                        match self.config.pooling {
                            PoolingStrategy::Cls => {
                                vec.copy_from_slice(&data[base..base + h]);
                            }
                            PoolingStrategy::Mean => {
                                let mut count = 0.0f32;
                                for (si, &mask) in seq.attention_mask.iter().take(*s).enumerate() {
                                    if mask == 0 {
                                        continue;
                                    }
                                    count += 1.0;
                                    let row = &data[base + si * h..base + (si + 1) * h];
                                    for (dst, &val) in vec.iter_mut().zip(row.iter()) {
                                        *dst += val;
                                    }
                                }
                                let denom = count.max(1e-9);
                                for dst in &mut vec {
                                    *dst /= denom;
                                }
                            }
                        }
                        out.push(vec);
                    }
                    out
                }
                other => {
                    return Err(QuorixError::Internal {
                        reason: format!("unexpected ONNX embedding output shape: {other:?}"),
                        caused_by: None,
                    });
                }
            };

            if self.config.l2_normalize {
                for vec in &mut embeddings {
                    l2_normalize_in_place(vec);
                }
            }
            Ok(embeddings)
        }

        fn encode_sparse(&self, texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let batch = self.tokenizer.encode_batch(texts)?;
            let (dims, data) = self.run_batch(&batch)?;
            let bsz = batch.len();
            let threshold = self.config.sparse_threshold.max(0.0);

            match dims.as_slice() {
                [b, s, v] if *b == bsz => {
                    let mut out = Vec::with_capacity(bsz);
                    for (bi, seq) in batch.iter().enumerate() {
                        let base = bi * s * v;
                        let mut pooled = vec![0.0f32; *v];
                        for (si, &mask) in seq.attention_mask.iter().take(*s).enumerate() {
                            if mask == 0 {
                                continue;
                            }
                            let row = &data[base + si * v..base + (si + 1) * v];
                            for (dst, &logit) in pooled.iter_mut().zip(row.iter()) {
                                let w = (1.0 + logit.max(0.0)).ln();
                                if w > *dst {
                                    *dst = w;
                                }
                            }
                        }
                        let mut map = HashMap::new();
                        for (tok_id, w) in pooled.into_iter().enumerate() {
                            if w > threshold
                                && let Some(tok) = self.tokenizer.id_to_token(tok_id as u32)
                            {
                                map.insert(tok.to_string(), w);
                            }
                        }
                        out.push(map);
                    }
                    Ok(out)
                }
                other => Err(QuorixError::Internal {
                    reason: format!("unexpected ONNX SPLADE output shape: {other:?}"),
                    caused_by: None,
                }),
            }
        }

        fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
            if documents.is_empty() {
                return Ok(Vec::new());
            }
            let batch = self.tokenizer.encode_pair_batch(query, documents)?;
            let (dims, data) = self.run_batch(&batch)?;
            let bsz = batch.len();

            match dims.as_slice() {
                [b] if *b == bsz => Ok(data.into_iter().map(sigmoid).collect()),
                [b, 1] if *b == bsz => Ok(data.into_iter().map(sigmoid).collect()),
                [b, 2] if *b == bsz => Ok(data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| sigmoid(pair[1] - pair[0]))
                    .collect()),
                other => Err(QuorixError::Internal {
                    reason: format!("unexpected ONNX reranker output shape: {other:?}"),
                    caused_by: None,
                }),
            }
        }
    }

    fn ort_err<R>(err: ort::Error<R>) -> QuorixError {
        QuorixError::Internal {
            reason: format!("ONNX Runtime error: {err}"),
            caused_by: None,
        }
    }
}

#[cfg(all(feature = "onnx", not(target_env = "musl")))]
pub use inner::OrtBackend;

#[cfg(not(all(feature = "onnx", not(target_env = "musl"))))]
/// Stub backend compiled when `--features onnx` is disabled or targeting static `musl`.
pub struct OrtBackend;

#[cfg(not(all(feature = "onnx", not(target_env = "musl"))))]
impl OrtBackend {
    /// Returns a structured `ServiceUnavailable` error describing why `ort` is disabled.
    pub fn load(
        _config: OrtRuntimeConfig,
        _tokenizer: WordPieceTokenizer,
    ) -> Result<Self, QuorixError> {
        let reason = if cfg!(target_env = "musl") {
            "ONNX Runtime (ort load-dynamic) is disabled on static musl builds; use the pure-Rust candle backend instead"
        } else {
            "ONNX Runtime (ort load-dynamic) is not enabled; rebuild quorix-ml with --features onnx"
        };
        Err(QuorixError::ServiceUnavailable {
            reason: reason.to_string(),
        })
    }

    /// Always returns `None` on stub builds.
    #[must_use]
    pub fn dylib_path(&self) -> Option<&Path> {
        None
    }
}

#[cfg(not(all(feature = "onnx", not(target_env = "musl"))))]
impl LocalInferenceBackend for OrtBackend {
    fn task_type(&self) -> ModelTaskType {
        ModelTaskType::TextEmbedding
    }

    fn backend_kind(&self) -> LocalBackendKind {
        LocalBackendKind::OnnxRuntime
    }

    fn execution_provider(&self) -> ExecutionProvider {
        ExecutionProvider::Cpu
    }

    fn embed_dense(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "ONNX Runtime backend is unavailable in this build".to_string(),
        })
    }

    fn encode_sparse(&self, _texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "ONNX Runtime backend is unavailable in this build".to_string(),
        })
    }

    fn rerank(&self, _query: &str, _documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "ONNX Runtime backend is unavailable in this build".to_string(),
        })
    }
}
