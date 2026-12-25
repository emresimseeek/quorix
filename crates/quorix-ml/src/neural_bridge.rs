//! Bridge exposing `quorix-ml` local micro-batched inference (`candle`/`ort`) and
//! [`RemoteConnectorClient`] HTTP/SigV4 connectors as a [`quorix_search::NeuralInferenceProvider`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero new external dependencies.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::{Arc, RwLock};

use quorix_common::{QuorixError, QuorixResult};
use quorix_search::NeuralInferenceProvider;
use serde_json::Value;

use crate::batch::{MicroBatchConfig, MicroBatchScheduler, MicroBatchStats};
use crate::client::RemoteConnectorClient;
use crate::connector::{ActionType, Connector, extract_embeddings, extract_sparse_weights_batch};
use crate::credentials::{KeyEncryptionProvider, NodeRoleSet};
use crate::functions::extract_similarity_scores;
use crate::local::{LocalInferenceBackend, l2_normalize_in_place};

/// Registered remote connector binding for a logical `model_id`.
#[derive(Clone)]
pub struct RemoteModelBinding {
    /// Connector blueprint + encrypted credentials.
    pub connector: Connector,
    /// KMS provider used to transiently decrypt connector credentials.
    pub kms: Arc<dyn KeyEncryptionProvider>,
    /// Caller role set asserted when decrypting connector credentials.
    pub caller_roles: NodeRoleSet,
}

/// Production [`NeuralInferenceProvider`] backed by per-model [`MicroBatchScheduler`]
/// instances (local `candle` / `ort`) and [`RemoteConnectorClient`] HTTP/SigV4 connectors.
pub struct QuorixMlNeuralProvider {
    local_schedulers: RwLock<HashMap<String, Arc<MicroBatchScheduler>>>,
    remote_connectors: RwLock<HashMap<String, RemoteModelBinding>>,
    remote_client: RemoteConnectorClient,
    runtime_handle: Option<tokio::runtime::Handle>,
}

impl std::fmt::Debug for QuorixMlNeuralProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let local_count = self
            .local_schedulers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        let remote_count = self
            .remote_connectors
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        f.debug_struct("QuorixMlNeuralProvider")
            .field("local_models", &local_count)
            .field("remote_models", &remote_count)
            .finish_non_exhaustive()
    }
}

impl QuorixMlNeuralProvider {
    /// Creates a new bridge provider backed by `remote_client`.
    #[must_use]
    pub fn new(remote_client: RemoteConnectorClient) -> Self {
        Self {
            local_schedulers: RwLock::new(HashMap::new()),
            remote_connectors: RwLock::new(HashMap::new()),
            remote_client,
            runtime_handle: None,
        }
    }

    /// Attaches an explicit Tokio runtime handle for driving async schedulers and HTTP calls
    /// when invoked from synchronous threads outside a Tokio runtime.
    #[must_use]
    pub fn with_runtime_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.runtime_handle = Some(handle);
        self
    }

    /// Starts a [`MicroBatchScheduler`] for `backend` and registers it under `model_id`.
    pub fn register_local_model(
        &self,
        model_id: impl Into<String>,
        backend: Arc<dyn LocalInferenceBackend>,
        config: MicroBatchConfig,
    ) -> QuorixResult<Arc<MicroBatchScheduler>> {
        let model_id = model_id.into();
        let scheduler = Arc::new(MicroBatchScheduler::new(backend, config)?);
        self.register_local_scheduler(model_id, Arc::clone(&scheduler));
        Ok(scheduler)
    }

    /// Registers an already-running [`MicroBatchScheduler`] under `model_id`.
    pub fn register_local_scheduler(
        &self,
        model_id: impl Into<String>,
        scheduler: Arc<MicroBatchScheduler>,
    ) {
        self.local_schedulers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(model_id.into(), scheduler);
    }

    /// Registers a remote HTTP/SigV4 connector model under `model_id`.
    pub fn register_remote_connector(
        &self,
        model_id: impl Into<String>,
        connector: Connector,
        kms: Arc<dyn KeyEncryptionProvider>,
        caller_roles: NodeRoleSet,
    ) {
        self.remote_connectors
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(
                model_id.into(),
                RemoteModelBinding {
                    connector,
                    kms,
                    caller_roles,
                },
            );
    }

    /// Returns cumulative [`MicroBatchStats`] for a registered local model.
    #[must_use]
    pub fn scheduler_stats(&self, model_id: &str) -> Option<MicroBatchStats> {
        self.local_scheduler(model_id).map(|s| s.stats())
    }

    fn local_scheduler(&self, model_id: &str) -> Option<Arc<MicroBatchScheduler>> {
        self.local_schedulers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
            .cloned()
    }

    fn remote_binding(&self, model_id: &str) -> Option<RemoteModelBinding> {
        self.remote_connectors
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
            .cloned()
    }

    fn block_on<F, T>(&self, fut: F) -> QuorixResult<T>
    where
        F: Future<Output = QuorixResult<T>> + Send + 'static,
        T: Send + 'static,
    {
        if let Ok(current) = tokio::runtime::Handle::try_current() {
            match current.runtime_flavor() {
                tokio::runtime::RuntimeFlavor::MultiThread => {
                    return tokio::task::block_in_place(|| current.block_on(fut));
                }
                _ => {
                    let configured_mt = self.runtime_handle.clone().filter(|h| {
                        h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
                    });
                    let (tx, rx) = std::sync::mpsc::channel();
                    std::thread::spawn(move || {
                        let res = if let Some(handle) = configured_mt {
                            handle.block_on(fut)
                        } else {
                            match tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                            {
                                Ok(rt) => rt.block_on(fut),
                                Err(err) => Err(QuorixError::Internal {
                                    reason: format!(
                                        "failed to build ephemeral tokio runtime for neural bridge: {err}"
                                    ),
                                    caused_by: None,
                                }),
                            }
                        };
                        let _ = tx.send(res);
                    });
                    return rx.recv().map_err(|_| QuorixError::Internal {
                        reason: "neural bridge helper thread dropped result".to_owned(),
                        caused_by: None,
                    })?;
                }
            }
        }
        if let Some(ref handle) = self.runtime_handle {
            return handle.block_on(fut);
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to build ephemeral tokio runtime for neural bridge: {err}"),
                caused_by: None,
            })?;
        rt.block_on(fut)
    }

    fn missing_model_err(model_id: &str) -> QuorixError {
        QuorixError::ResourceNotFound {
            resource_type: "ml_model".to_owned(),
            resource_id: model_id.to_owned(),
            reason: format!("ML model [{model_id}] is not registered in QuorixMlNeuralProvider"),
        }
    }
}

impl NeuralInferenceProvider for QuorixMlNeuralProvider {
    fn embed_dense(&self, model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(scheduler) = self.local_scheduler(model_id) {
            let owned = texts.to_vec();
            return self.block_on(async move {
                let mut set = tokio::task::JoinSet::new();
                for (idx, text) in owned.into_iter().enumerate() {
                    let sched = Arc::clone(&scheduler);
                    set.spawn(async move {
                        let vec = sched.embed_dense(text).await?;
                        Ok::<_, QuorixError>((idx, vec))
                    });
                }
                let mut results: Vec<Option<Vec<f32>>> = vec![None; set.len()];
                while let Some(joined) = set.join_next().await {
                    let (idx, vec) = joined.map_err(|err| QuorixError::Internal {
                        reason: format!("micro-batch embed_dense task join failed: {err}"),
                        caused_by: None,
                    })??;
                    results[idx] = Some(vec);
                }
                results
                    .into_iter()
                    .enumerate()
                    .map(|(i, opt)| {
                        opt.ok_or_else(|| QuorixError::Internal {
                            reason: format!("missing embedding result for index {i}"),
                            caused_by: None,
                        })
                    })
                    .collect()
            });
        }

        if let Some(binding) = self.remote_binding(model_id) {
            let client = self.remote_client.clone();
            let owned = texts.to_vec();
            return self.block_on(async move {
                let action = if binding
                    .connector
                    .config
                    .action(ActionType::BatchPredict)
                    .is_some()
                {
                    ActionType::BatchPredict
                } else {
                    ActionType::Predict
                };
                let mut params = BTreeMap::new();
                params.insert(
                    "texts".to_owned(),
                    Value::Array(owned.iter().map(|t| Value::String(t.clone())).collect()),
                );
                if owned.len() == 1 {
                    params.insert("text".to_owned(), Value::String(owned[0].clone()));
                }
                let resp = client
                    .execute(
                        &binding.connector,
                        action,
                        &params,
                        binding.caller_roles,
                        binding.kms.as_ref(),
                    )
                    .await?;
                let extracted = resp
                    .output
                    .as_ref()
                    .and_then(extract_embeddings)
                    .ok_or_else(|| QuorixError::Parsing {
                        reason: format!(
                            "remote connector [{}] response did not contain embeddings",
                            binding.connector.id
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                if extracted.len() != owned.len() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "remote connector [{}] returned {} embeddings for {} inputs",
                            binding.connector.id,
                            extracted.len(),
                            owned.len()
                        ),
                    });
                }
                Ok(extracted)
            });
        }

        Err(Self::missing_model_err(model_id))
    }

    fn embed_text_image(
        &self,
        model_id: &str,
        text: Option<&str>,
        image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        if text.is_none() && image_b64.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "text_image_embedding requires at least one of [text] or [image]"
                    .to_owned(),
            });
        }
        if let Some(scheduler) = self.local_scheduler(model_id) {
            let text_opt = text.map(str::to_owned);
            let img_opt = image_b64.map(str::to_owned);
            return self.block_on(async move {
                match (text_opt, img_opt) {
                    (Some(t), None) => scheduler.embed_dense(t).await,
                    (None, Some(img)) => scheduler.embed_dense(img).await,
                    (Some(t), Some(img)) => {
                        let tv = scheduler.embed_dense(t).await?;
                        let iv = scheduler.embed_dense(img).await?;
                        if tv.len() != iv.len() {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "multimodal embedding dim mismatch: text={} image={}",
                                    tv.len(),
                                    iv.len()
                                ),
                            });
                        }
                        let mut combined: Vec<f32> = tv
                            .iter()
                            .zip(&iv)
                            .map(|(&a, &b)| 0.5_f32 * (a + b))
                            .collect();
                        l2_normalize_in_place(&mut combined);
                        Ok(combined)
                    }
                    (None, None) => unreachable!("checked above"),
                }
            });
        }

        if let Some(binding) = self.remote_binding(model_id) {
            let client = self.remote_client.clone();
            let text_opt = text.map(str::to_owned);
            let img_opt = image_b64.map(str::to_owned);
            return self.block_on(async move {
                let mut params = BTreeMap::new();
                if let Some(t) = text_opt {
                    params.insert("text".to_owned(), Value::String(t));
                }
                if let Some(img) = img_opt {
                    params.insert("image".to_owned(), Value::String(img));
                }
                let resp = client
                    .execute(
                        &binding.connector,
                        ActionType::Predict,
                        &params,
                        binding.caller_roles,
                        binding.kms.as_ref(),
                    )
                    .await?;
                resp.output
                    .as_ref()
                    .and_then(extract_embeddings)
                    .and_then(|mut v| {
                        if v.is_empty() {
                            None
                        } else {
                            Some(v.remove(0))
                        }
                    })
                    .ok_or_else(|| QuorixError::Parsing {
                        reason: format!(
                            "remote connector [{}] response did not contain multimodal embedding",
                            binding.connector.id
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    })
            });
        }

        Err(Self::missing_model_err(model_id))
    }

    fn encode_sparse(
        &self,
        model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(scheduler) = self.local_scheduler(model_id) {
            let owned = texts.to_vec();
            return self.block_on(async move {
                let mut set = tokio::task::JoinSet::new();
                for (idx, text) in owned.into_iter().enumerate() {
                    let sched = Arc::clone(&scheduler);
                    set.spawn(async move {
                        let map = sched.encode_sparse(text).await?;
                        Ok::<_, QuorixError>((idx, map))
                    });
                }
                let mut results: Vec<Option<HashMap<String, f32>>> = vec![None; set.len()];
                while let Some(joined) = set.join_next().await {
                    let (idx, map) = joined.map_err(|err| QuorixError::Internal {
                        reason: format!("micro-batch encode_sparse task join failed: {err}"),
                        caused_by: None,
                    })??;
                    results[idx] = Some(map);
                }
                results
                    .into_iter()
                    .enumerate()
                    .map(|(i, opt)| {
                        opt.ok_or_else(|| QuorixError::Internal {
                            reason: format!("missing sparse encoding result for index {i}"),
                            caused_by: None,
                        })
                    })
                    .collect()
            });
        }

        if let Some(binding) = self.remote_binding(model_id) {
            let client = self.remote_client.clone();
            let owned = texts.to_vec();
            return self.block_on(async move {
                let action = if binding
                    .connector
                    .config
                    .action(ActionType::BatchPredict)
                    .is_some()
                {
                    ActionType::BatchPredict
                } else {
                    ActionType::Predict
                };
                let mut params = BTreeMap::new();
                let arr = Value::Array(owned.iter().map(|t| Value::String(t.clone())).collect());
                params.insert("text_docs".to_owned(), arr.clone());
                params.insert("texts".to_owned(), arr);
                if owned.len() == 1 {
                    params.insert("text".to_owned(), Value::String(owned[0].clone()));
                }
                let resp = client
                    .execute(
                        &binding.connector,
                        action,
                        &params,
                        binding.caller_roles,
                        binding.kms.as_ref(),
                    )
                    .await?;
                let maps = resp
                    .output
                    .as_ref()
                    .and_then(extract_sparse_weights_batch)
                    .ok_or_else(|| QuorixError::Parsing {
                        reason: format!(
                            "remote connector [{}] response did not contain sparse weights",
                            binding.connector.id
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                if maps.len() != owned.len() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "remote connector [{}] returned {} sparse maps for {} inputs",
                            binding.connector.id,
                            maps.len(),
                            owned.len()
                        ),
                    });
                }
                Ok(maps.into_iter().map(|m| m.into_iter().collect()).collect())
            });
        }

        Err(Self::missing_model_err(model_id))
    }

    fn rerank(&self, model_id: &str, query: &str, documents: &[String]) -> QuorixResult<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(scheduler) = self.local_scheduler(model_id) {
            let q = query.to_owned();
            let docs = documents.to_vec();
            return self.block_on(async move { scheduler.rerank(q, docs).await });
        }

        if let Some(binding) = self.remote_binding(model_id) {
            let client = self.remote_client.clone();
            let q = query.to_owned();
            let docs = documents.to_vec();
            return self.block_on(async move {
                let has_post_process = binding
                    .connector
                    .config
                    .action(ActionType::Predict)
                    .and_then(|a| a.post_process_function.as_deref())
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty());
                let resp = client
                    .execute_text_similarity(
                        &binding.connector,
                        ActionType::Predict,
                        &q,
                        &docs,
                        binding.caller_roles,
                        binding.kms.as_ref(),
                    )
                    .await?;
                extract_similarity_scores(
                    resp.output.as_ref(),
                    has_post_process,
                    &binding.connector.id,
                    docs.len(),
                )
            });
        }

        Err(Self::missing_model_err(model_id))
    }

    fn generate_rag(
        &self,
        model_id: &str,
        prompt: &str,
        context_docs: &[String],
    ) -> QuorixResult<String> {
        if let Some(binding) = self.remote_binding(model_id) {
            let client = self.remote_client.clone();
            let prompt_owned = prompt.to_owned();
            let ctx_owned = context_docs.to_vec();
            return self.block_on(async move {
                let mut params = BTreeMap::new();
                params.insert("prompt".to_owned(), Value::String(prompt_owned));
                params.insert(
                    "context".to_owned(),
                    Value::String(ctx_owned.join("\n---\n")),
                );
                params.insert(
                    "documents".to_owned(),
                    Value::Array(ctx_owned.iter().map(|d| Value::String(d.clone())).collect()),
                );
                let resp = client
                    .execute(
                        &binding.connector,
                        ActionType::Predict,
                        &params,
                        binding.caller_roles,
                        binding.kms.as_ref(),
                    )
                    .await?;
                if let Some(answer) = resp.output.as_ref().and_then(extract_rag_text) {
                    return Ok(answer);
                }
                Ok(String::from_utf8_lossy(&resp.raw_body).into_owned())
            });
        }

        if self.local_scheduler(model_id).is_some() {
            let snippet = context_docs
                .iter()
                .filter(|d| !d.trim().is_empty())
                .take(5)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(" | ");
            return Ok(if snippet.is_empty() {
                format!("[{model_id}] No context available for: {prompt}")
            } else {
                format!("[{model_id}] Answer for '{prompt}': {snippet}")
            });
        }

        Err(Self::missing_model_err(model_id))
    }
}

fn extract_rag_text(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Object(map) => map
            .get("answer")
            .or_else(|| map.get("text"))
            .or_else(|| map.get("output"))
            .or_else(|| map.get("response"))
            .or_else(|| map.get("content"))
            .and_then(extract_rag_text),
        Value::Array(items) => items.first().and_then(extract_rag_text),
        _ => None,
    }
}
