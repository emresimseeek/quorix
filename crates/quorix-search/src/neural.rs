//! Unified Neural Search inference provider trait, query rewrite helpers, and a deterministic
//! test provider.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero new external dependencies.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{AnalyzerRegistry, EmbeddingProvider, Query};

/// Default analyzer used for `neural_sparse` queries when neither `model_id` nor `query_tokens`
/// is provided, matching OpenSearch 3.10.1 (`NeuralSparseQueryBuilder.DEFAULT_ANALYZER`).
pub const DEFAULT_NEURAL_SPARSE_ANALYZER: &str = "bert-uncased";

/// Default vector dimension produced by [`DeterministicNeuralProvider`].
pub const DEFAULT_FALLBACK_DIM: usize = 16;

/// Error returned when model inference is required and no provider is configured on the node.
#[must_use]
pub fn model_unavailable_error(model_id: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "model [{model_id}] cannot be called: this node does not support remote models yet"
        ),
    }
}

/// Object-safe inference provider backing Neural Search ingest processors (`text_embedding`,
/// `text_image_embedding`, `sparse_encoding`), `neural` / `neural_sparse` query rewriting, and
/// search pipeline response processors (`rerank`, `retrieval_augmented_generation`).
pub trait NeuralInferenceProvider: Send + Sync {
    /// Generates dense embedding vectors for a batch of `texts` using `model_id`.
    fn embed_dense(&self, model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>>;

    /// Generates a dense multimodal embedding for optional `text` and/or base64 `image_b64`.
    fn embed_text_image(
        &self,
        model_id: &str,
        text: Option<&str>,
        image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>>;

    /// Encodes a batch of `texts` into sparse `(token -> positive_weight)` maps.
    fn encode_sparse(
        &self,
        model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>>;

    /// Scores each document in `documents` against `query` using a cross-encoder reranker.
    fn rerank(&self, model_id: &str, query: &str, documents: &[String]) -> QuorixResult<Vec<f32>>;

    /// Generates a Retrieval-Augmented Generation (RAG) answer from `prompt` and `context_docs`.
    fn generate_rag(
        &self,
        model_id: &str,
        prompt: &str,
        context_docs: &[String],
    ) -> QuorixResult<String>;
}

/// Adapter exposing any [`Arc<dyn NeuralInferenceProvider>`] as a
/// [`quorix_query::EmbeddingProvider`] for `Query::Neural` -> `Query::Knn` query rewriting.
#[derive(Clone)]
pub struct NeuralEmbeddingAdapter(pub Arc<dyn NeuralInferenceProvider>);

/// The model of a `neural` query; without one the request is refused as in OpenSearch.
fn required_model_id(model_id: Option<&str>) -> QuorixResult<&str> {
    model_id.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "Invalid neural query: model_id must be provided.".to_owned(),
    })
}

impl EmbeddingProvider for NeuralEmbeddingAdapter {
    fn embed_text(&self, model_id: Option<&str>, text: &str) -> QuorixResult<Vec<f32>> {
        let mid = required_model_id(model_id)?;
        let mut out = self.0.embed_dense(mid, &[text.to_owned()])?;
        out.pop().ok_or_else(|| QuorixError::Internal {
            reason: "neural provider returned empty dense embedding batch".to_owned(),
            caused_by: None,
        })
    }

    fn embed_image(&self, model_id: Option<&str>, image: &str) -> QuorixResult<Vec<f32>> {
        let mid = required_model_id(model_id)?;
        self.0.embed_text_image(mid, None, Some(image))
    }

    fn embed_multimodal(
        &self,
        model_id: Option<&str>,
        text: Option<&str>,
        image: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        let mid = required_model_id(model_id)?;
        self.0.embed_text_image(mid, text, image)
    }
}

/// Validates coordinator-level `Query::NeuralSparse` constraints (`model_id` cannot coexist with
/// `analyzer`, and neither `model_id`, `analyzer`, nor `query_text` may be empty when encoding is
/// requested).
pub fn validate_neural_sparse_conflicts(query: &Query) -> QuorixResult<()> {
    match query {
        Query::NeuralSparse(q)
            if !q.query_tokens_present && q.query_tokens.is_empty() && q.query_text.is_some() =>
        {
            if let (Some(model_id), Some(analyzer)) = (&q.model_id, &q.analyzer) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Cannot use both [model_id: {model_id}] and [analyzer: {analyzer}] for neural sparse query tokenization. Specify only one tokenization method. These parameters can be set either in the query or through the neural_query_enricher search processor."
                    ),
                });
            }
            Ok(())
        }
        Query::Hybrid(q) => {
            for sub in &q.queries {
                validate_neural_sparse_conflicts(sub)?;
            }
            if let Some(f) = q.filter.as_deref() {
                validate_neural_sparse_conflicts(f)?;
            }
            Ok(())
        }
        Query::Bool(b) => {
            for c in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                validate_neural_sparse_conflicts(c)?;
            }
            Ok(())
        }
        Query::ConstantScore(cs) => validate_neural_sparse_conflicts(&cs.filter),
        Query::Boosting(b) => {
            validate_neural_sparse_conflicts(&b.positive)?;
            validate_neural_sparse_conflicts(&b.negative)
        }
        Query::DisMax(dm) => {
            for sub in &dm.queries {
                validate_neural_sparse_conflicts(sub)?;
            }
            Ok(())
        }
        Query::FunctionScore(fs) => {
            validate_neural_sparse_conflicts(&fs.query)?;
            for f in &fs.functions {
                if let Some(ref flt) = f.filter {
                    validate_neural_sparse_conflicts(flt)?;
                }
            }
            Ok(())
        }
        Query::Pinned(p) => validate_neural_sparse_conflicts(&p.organic),
        Query::Nested(n) => validate_neural_sparse_conflicts(&n.query),
        Query::HasChild(hc) => validate_neural_sparse_conflicts(&hc.query),
        Query::HasParent(hp) => validate_neural_sparse_conflicts(&hp.query),
        Query::Knn(k) => k
            .filter
            .as_deref()
            .map_or(Ok(()), validate_neural_sparse_conflicts),
        Query::KnnResolved(_) => Ok(()),
        Query::Neural(n) => n
            .filter
            .as_deref()
            .map_or(Ok(()), validate_neural_sparse_conflicts),
        _ => Ok(()),
    }
}

/// Returns `true` when `query` contains any `Query::NeuralSparse` node that requires
/// remote/local model inference (`model_id` set, `query_text` present, and `query_tokens` absent).
///
/// Analyzer-based `neural_sparse` queries (explicit `analyzer` or default `bert-uncased`) return
/// `false` because they require no model provider.
#[must_use]
pub fn contains_pending_neural_sparse(query: &Query) -> bool {
    first_pending_neural_sparse(query).is_some()
}

/// Returns the `model_id` of the first `Query::NeuralSparse` node requiring model inference, if
/// any.
#[must_use]
pub fn pending_neural_sparse_model_id(query: &Query) -> Option<&str> {
    first_pending_neural_sparse(query).and_then(|q| q.model_id.as_deref())
}

fn first_pending_neural_sparse(query: &Query) -> Option<&quorix_query::NeuralSparseQuery> {
    match query {
        Query::NeuralSparse(q)
            if !q.query_tokens_present
                && q.query_tokens.is_empty()
                && q.query_text.is_some()
                && q.model_id.is_some()
                && q.analyzer.is_none() =>
        {
            Some(q)
        }
        Query::Hybrid(q) => q
            .queries
            .iter()
            .find_map(first_pending_neural_sparse)
            .or_else(|| q.filter.as_deref().and_then(first_pending_neural_sparse)),
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .find_map(first_pending_neural_sparse),
        Query::ConstantScore(cs) => first_pending_neural_sparse(&cs.filter),
        Query::Boosting(b) => first_pending_neural_sparse(&b.positive)
            .or_else(|| first_pending_neural_sparse(&b.negative)),
        Query::DisMax(dm) => dm.queries.iter().find_map(first_pending_neural_sparse),
        Query::FunctionScore(fs) => first_pending_neural_sparse(&fs.query).or_else(|| {
            fs.functions
                .iter()
                .find_map(|f| f.filter.as_ref().and_then(first_pending_neural_sparse))
        }),
        Query::Pinned(p) => first_pending_neural_sparse(&p.organic),
        Query::Nested(n) => first_pending_neural_sparse(&n.query),
        Query::HasChild(hc) => first_pending_neural_sparse(&hc.query),
        Query::HasParent(hp) => first_pending_neural_sparse(&hp.query),
        Query::Knn(k) => k.filter.as_deref().and_then(first_pending_neural_sparse),
        Query::KnnResolved(_) => None,
        Query::Neural(n) => n.filter.as_deref().and_then(first_pending_neural_sparse),
        _ => None,
    }
}

/// Recursively resolves `Query::NeuralSparse` clauses that specify `query_text` + `model_id`
/// into explicit `query_tokens` weights via `provider`.
///
/// Returns `(rewritten_query, encoded_count)`.
pub fn rewrite_neural_sparse_queries(
    query: &Query,
    provider: &dyn NeuralInferenceProvider,
) -> QuorixResult<(Query, usize)> {
    rewrite_neural_sparse_queries_with_analyzers(query, None, Some(provider))
}

/// Recursively resolves `Query::NeuralSparse` clauses:
/// - When `query_tokens` was explicitly provided, leaves it unchanged.
/// - When both `model_id` and `analyzer` are set, returns OpenSearch 3.10.1's
///   `illegal_argument_exception`.
/// - When `model_id` is set, encodes `query_text` via `provider` (returning
///   [`model_unavailable_error`] if `provider` is `None`).
/// - Otherwise tokenizes `query_text` with `analyzer` (defaulting to
///   [`DEFAULT_NEURAL_SPARSE_ANALYZER`]) against `analyzers` (returning `query_shard_exception`
///   if the analyzer is missing).
///
/// Returns `(rewritten_query, model_encoded_count)`.
pub fn rewrite_neural_sparse_queries_with_analyzers(
    query: &Query,
    analyzers: Option<&AnalyzerRegistry>,
    provider: Option<&dyn NeuralInferenceProvider>,
) -> QuorixResult<(Query, usize)> {
    match query {
        Query::NeuralSparse(q)
            if !q.query_tokens_present && q.query_tokens.is_empty() && q.query_text.is_some() =>
        {
            if q.model_id.as_deref() == Some("") {
                return Err(QuorixError::IllegalArgument {
                    reason: "model_id field can not be empty".to_owned(),
                });
            }
            if q.analyzer.as_deref() == Some("") {
                return Err(QuorixError::IllegalArgument {
                    reason: "analyzer field can not be empty".to_owned(),
                });
            }
            if q.query_text.as_deref() == Some("") {
                return Err(QuorixError::IllegalArgument {
                    reason: "query_text field can not be empty".to_owned(),
                });
            }
            if let (Some(model_id), Some(analyzer)) = (&q.model_id, &q.analyzer) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Cannot use both [model_id: {model_id}] and [analyzer: {analyzer}] for neural sparse query tokenization. Specify only one tokenization method. These parameters can be set either in the query or through the neural_query_enricher search processor."
                    ),
                });
            }
            let text = q.query_text.as_deref().unwrap_or_default();
            if let Some(model_id) = q.model_id.as_deref() {
                let provider = provider.ok_or_else(|| model_unavailable_error(model_id))?;
                let mut batch = provider.encode_sparse(model_id, &[text.to_owned()])?;
                let weights = batch.pop().ok_or_else(|| QuorixError::Internal {
                    reason: "neural provider returned empty sparse encoding batch".to_owned(),
                    caused_by: None,
                })?;
                let mut tokens: Vec<(String, f32)> = weights
                    .into_iter()
                    .filter(|(_, w)| w.is_finite() && *w > 0.0)
                    .collect();
                tokens.sort_by(|a, b| a.0.cmp(&b.0));
                let mut out = q.clone();
                out.query_tokens = tokens;
                out.query_tokens_present = true;
                Ok((Query::NeuralSparse(out), 1))
            } else {
                let analyzer_name = q
                    .analyzer
                    .as_deref()
                    .unwrap_or(DEFAULT_NEURAL_SPARSE_ANALYZER);
                let Some(registry) = analyzers else {
                    return Err(QuorixError::QueryShard {
                        reason: format!(
                            "failed to create query: Analyzer [{analyzer_name}] not found in shard context. "
                        ),
                        cause: None,
                    });
                };
                let Some(tokens) = registry.analyze_sparse_tokens(analyzer_name, text) else {
                    return Err(QuorixError::QueryShard {
                        reason: format!(
                            "failed to create query: Analyzer [{analyzer_name}] not found in shard context. "
                        ),
                        cause: None,
                    });
                };
                let mut out = q.clone();
                out.analyzer = Some(analyzer_name.to_owned());
                out.query_tokens = tokens;
                out.query_tokens_present = true;
                Ok((Query::NeuralSparse(out), 0))
            }
        }
        Query::Hybrid(q) => {
            let mut out = q.clone();
            let mut count = 0;
            for sub in &mut out.queries {
                let (rw, c) =
                    rewrite_neural_sparse_queries_with_analyzers(sub, analyzers, provider)?;
                *sub = rw;
                count += c;
            }
            if let Some(ref mut f) = out.filter {
                let (rw, c) = rewrite_neural_sparse_queries_with_analyzers(f, analyzers, provider)?;
                **f = rw;
                count += c;
            }
            Ok((Query::Hybrid(out), count))
        }
        Query::Bool(b) => {
            let mut out = b.clone();
            let mut count = 0;
            for clause in out
                .must
                .iter_mut()
                .chain(&mut out.filter)
                .chain(&mut out.should)
                .chain(&mut out.must_not)
            {
                let (rw, c) =
                    rewrite_neural_sparse_queries_with_analyzers(clause, analyzers, provider)?;
                *clause = rw;
                count += c;
            }
            Ok((Query::Bool(out), count))
        }
        Query::ConstantScore(cs) => {
            let mut out = cs.clone();
            let (rw, c) =
                rewrite_neural_sparse_queries_with_analyzers(&out.filter, analyzers, provider)?;
            *out.filter = rw;
            Ok((Query::ConstantScore(out), c))
        }
        Query::Boosting(b) => {
            let mut out = b.clone();
            let (pos, c1) =
                rewrite_neural_sparse_queries_with_analyzers(&out.positive, analyzers, provider)?;
            let (neg, c2) =
                rewrite_neural_sparse_queries_with_analyzers(&out.negative, analyzers, provider)?;
            *out.positive = pos;
            *out.negative = neg;
            Ok((Query::Boosting(out), c1 + c2))
        }
        Query::DisMax(dm) => {
            let mut out = dm.clone();
            let mut count = 0;
            for sub in &mut out.queries {
                let (rw, c) =
                    rewrite_neural_sparse_queries_with_analyzers(sub, analyzers, provider)?;
                *sub = rw;
                count += c;
            }
            Ok((Query::DisMax(out), count))
        }
        Query::FunctionScore(fs) => {
            let mut out = fs.clone();
            let (rw, mut count) =
                rewrite_neural_sparse_queries_with_analyzers(&out.query, analyzers, provider)?;
            *out.query = rw;
            for func in &mut out.functions {
                if let Some(ref mut f) = func.filter {
                    let (rwf, c) =
                        rewrite_neural_sparse_queries_with_analyzers(f, analyzers, provider)?;
                    *f = rwf;
                    count += c;
                }
            }
            Ok((Query::FunctionScore(out), count))
        }
        Query::Pinned(p) => {
            let mut out = p.clone();
            let (rw, c) =
                rewrite_neural_sparse_queries_with_analyzers(&out.organic, analyzers, provider)?;
            *out.organic = rw;
            Ok((Query::Pinned(out), c))
        }
        Query::Nested(n) => {
            let mut out = n.clone();
            let (rw, c) =
                rewrite_neural_sparse_queries_with_analyzers(&out.query, analyzers, provider)?;
            *out.query = rw;
            Ok((Query::Nested(out), c))
        }
        Query::HasChild(hc) => {
            let mut out = hc.clone();
            let (rw, c) =
                rewrite_neural_sparse_queries_with_analyzers(&out.query, analyzers, provider)?;
            *out.query = rw;
            Ok((Query::HasChild(out), c))
        }
        Query::HasParent(hp) => {
            let mut out = hp.clone();
            let (rw, c) =
                rewrite_neural_sparse_queries_with_analyzers(&out.query, analyzers, provider)?;
            *out.query = rw;
            Ok((Query::HasParent(out), c))
        }
        Query::Knn(k) => {
            let mut out = k.clone();
            let mut count = 0;
            if let Some(ref mut f) = out.filter {
                let (rw, c) = rewrite_neural_sparse_queries_with_analyzers(f, analyzers, provider)?;
                **f = rw;
                count = c;
            }
            Ok((Query::Knn(out), count))
        }
        Query::KnnResolved(r) => Ok((Query::KnnResolved(r.clone()), 0)),
        Query::Neural(n) => {
            let mut out = n.clone();
            let mut count = 0;
            if let Some(ref mut f) = out.filter {
                let (rw, c) = rewrite_neural_sparse_queries_with_analyzers(f, analyzers, provider)?;
                **f = rw;
                count = c;
            }
            Ok((Query::Neural(out), count))
        }
        other => Ok((other.clone(), 0)),
    }
}

/// Deterministic zero-dependency [`NeuralInferenceProvider`] for tests only.
///
/// Never used as a production fallback; tests must register it explicitly via
/// `set_neural_provider`.
///
/// Uses bag-of-tokens signed feature hashing for dense vectors so lexically related texts
/// achieve high cosine similarity, token-frequency weights for sparse encoding, Jaccard/overlap
/// scoring for cross-encoder reranking, and grounded snippet assembly for RAG.
#[derive(Debug, Clone)]
pub struct DeterministicNeuralProvider {
    dimension: usize,
}

impl Default for DeterministicNeuralProvider {
    fn default() -> Self {
        Self {
            dimension: DEFAULT_FALLBACK_DIM,
        }
    }
}

impl DeterministicNeuralProvider {
    /// Creates a deterministic fallback provider producing dense vectors of length `dimension`.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension: dimension.max(1),
        }
    }

    fn hash_embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.dimension];
        let mut has_token = false;
        for token in tokenize_lower(text) {
            has_token = true;
            let h = fnv1a_64(token.as_bytes());
            let idx = (h as usize) % self.dimension;
            let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
            vec[idx] += sign;
        }
        if !has_token {
            vec[0] = 1.0;
        }
        l2_normalize(&mut vec);
        vec
    }
}

impl NeuralInferenceProvider for DeterministicNeuralProvider {
    fn embed_dense(&self, _model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.hash_embed(t)).collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        text: Option<&str>,
        image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        match (text, image_b64) {
            (Some(t), None) => Ok(self.hash_embed(t)),
            (None, Some(img)) => Ok(self.hash_embed(img)),
            (Some(t), Some(img)) => {
                let tv = self.hash_embed(t);
                let iv = self.hash_embed(img);
                let mut combined: Vec<f32> = tv
                    .iter()
                    .zip(&iv)
                    .map(|(&a, &b)| 0.5_f32 * (a + b))
                    .collect();
                l2_normalize(&mut combined);
                Ok(combined)
            }
            (None, None) => Err(QuorixError::IllegalArgument {
                reason: "text_image_embedding requires at least one of [text] or [image]"
                    .to_owned(),
            }),
        }
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            let mut weights: HashMap<String, f32> = HashMap::new();
            for token in tokenize_lower(text) {
                *weights.entry(token).or_insert(0.0) += 1.0;
            }
            // Sublinear TF scaling matching sparse encoder positive activations.
            for w in weights.values_mut() {
                *w = 1.0 + w.ln();
            }
            results.push(weights);
        }
        Ok(results)
    }

    fn rerank(&self, _model_id: &str, query: &str, documents: &[String]) -> QuorixResult<Vec<f32>> {
        let q_tokens = tokenize_lower(query);
        let q_set: std::collections::HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
        let mut scores = Vec::with_capacity(documents.len());
        for doc in documents {
            if q_set.is_empty() {
                scores.push(0.0);
                continue;
            }
            let d_tokens = tokenize_lower(doc);
            let d_set: std::collections::HashSet<&str> =
                d_tokens.iter().map(String::as_str).collect();
            let overlap = q_set.intersection(&d_set).count() as f32;
            let raw = overlap / (q_set.len() as f32);
            // Smooth into (0, 1) keeping strict monotonic order with overlap ratio.
            scores.push((raw * 4.0 - 1.0).clamp(-10.0, 10.0));
            let s = scores.last_mut().expect("just pushed");
            *s = 1.0 / (1.0 + (-*s).exp());
        }
        Ok(scores)
    }

    fn generate_rag(
        &self,
        model_id: &str,
        prompt: &str,
        context_docs: &[String],
    ) -> QuorixResult<String> {
        let joined = context_docs
            .iter()
            .filter(|d| !d.trim().is_empty())
            .take(5)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" | ");
        if joined.is_empty() {
            Ok(format!("[{model_id}] No context available for: {prompt}"))
        } else {
            Ok(format!("[{model_id}] Answer for '{prompt}': {joined}"))
        }
    }
}

fn tokenize_lower(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = norm_sq.sqrt().recip();
        for x in v {
            *x *= inv;
        }
    }
}
