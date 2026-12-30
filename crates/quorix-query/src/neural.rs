//! OpenSearch 3.10.1 `neural` query embedding provider trait, deterministic mock provider,
//! and recursive `neural` -> `knn` query rewrite layer.

use std::collections::HashMap;

use quorix_common::{QuorixError, QuorixResult};

use crate::dsl::{KnnQuery, NeuralQuery, Query};

/// Default top-`k` applied when a `neural` query omits `k`, `min_score`, and `max_distance`.
pub const DEFAULT_NEURAL_K: usize = 10;

/// Pluggable `quorix-ml` hook producing dense query embeddings for `neural` queries.
pub trait EmbeddingProvider: Send + Sync {
    /// Generates a dense embedding vector for `text` using optional `model_id`.
    fn embed_text(&self, model_id: Option<&str>, text: &str) -> QuorixResult<Vec<f32>>;

    /// Generates a dense embedding vector for `image` (base64 payload or token) using optional
    /// `model_id`.
    fn embed_image(&self, model_id: Option<&str>, image: &str) -> QuorixResult<Vec<f32>>;

    /// Generates a dense multimodal embedding from optional `text` and/or `image`.
    ///
    /// Defaults to delegating single-modality inputs to [`Self::embed_text`] /
    /// [`Self::embed_image`], or averaging and L2-normalizing both vectors when both are
    /// supplied.
    fn embed_multimodal(
        &self,
        model_id: Option<&str>,
        text: Option<&str>,
        image: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        match (text, image) {
            (Some(t), None) => self.embed_text(model_id, t),
            (None, Some(img)) => self.embed_image(model_id, img),
            (Some(t), Some(img)) => {
                let tv = self.embed_text(model_id, t)?;
                let iv = self.embed_image(model_id, img)?;
                if tv.len() != iv.len() || tv.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "[neural] multimodal embedding dimension mismatch: text={} image={}",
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
                normalize_l2(&mut combined);
                Ok(combined)
            }
            (None, None) => Err(QuorixError::IllegalArgument {
                reason: "[neural] query requires at least one of [query_text] or [query_image]"
                    .to_owned(),
            }),
        }
    }
}

/// Statistics emitted by [`rewrite_neural_queries`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NeuralRewriteStats {
    /// Total number of `Query::Neural` nodes rewritten into `Query::Knn`.
    pub neural_queries_rewritten: usize,
    /// Number of text-only embedding invocations.
    pub text_embeddings: usize,
    /// Number of image-only embedding invocations.
    pub image_embeddings: usize,
    /// Number of multimodal (text + image) embedding invocations.
    pub multimodal_embeddings: usize,
}

impl NeuralRewriteStats {
    /// Returns `true` if no `neural` queries were rewritten.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.neural_queries_rewritten == 0
    }

    /// Accumulates counters from `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.neural_queries_rewritten += other.neural_queries_rewritten;
        self.text_embeddings += other.text_embeddings;
        self.image_embeddings += other.image_embeddings;
        self.multimodal_embeddings += other.multimodal_embeddings;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MockLookupKey {
    model_id: Option<String>,
    input: String,
}

/// Deterministic mock [`EmbeddingProvider`] for tests and local parity harnesses.
///
/// Checks explicit `(model_id, input)` lookup tables first and otherwise produces a deterministic
/// L2-normalized vector of length `dimension` seeded from `(model_id, modality, input)`.
#[derive(Debug, Clone)]
pub struct DeterministicMockEmbeddingProvider {
    dimension: usize,
    text_vectors: HashMap<MockLookupKey, Vec<f32>>,
    image_vectors: HashMap<MockLookupKey, Vec<f32>>,
}

impl DeterministicMockEmbeddingProvider {
    /// Creates a new deterministic mock provider returning vectors of length `dimension`.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension: dimension.max(1),
            text_vectors: HashMap::new(),
            image_vectors: HashMap::new(),
        }
    }

    /// Registers an explicit vector for `(model_id, text)`.
    #[must_use]
    pub fn with_text_embedding(
        mut self,
        model_id: Option<&str>,
        text: &str,
        vector: Vec<f32>,
    ) -> Self {
        self.register_text_embedding(model_id, text, vector);
        self
    }

    /// Registers an explicit vector for `(model_id, image)`.
    #[must_use]
    pub fn with_image_embedding(
        mut self,
        model_id: Option<&str>,
        image: &str,
        vector: Vec<f32>,
    ) -> Self {
        self.register_image_embedding(model_id, image, vector);
        self
    }

    /// Inserts or replaces an explicit vector for `(model_id, text)`.
    pub fn register_text_embedding(
        &mut self,
        model_id: Option<&str>,
        text: &str,
        vector: Vec<f32>,
    ) {
        self.text_vectors.insert(
            MockLookupKey {
                model_id: model_id.map(str::to_owned),
                input: text.to_owned(),
            },
            vector,
        );
    }

    /// Inserts or replaces an explicit vector for `(model_id, image)`.
    pub fn register_image_embedding(
        &mut self,
        model_id: Option<&str>,
        image: &str,
        vector: Vec<f32>,
    ) {
        self.image_vectors.insert(
            MockLookupKey {
                model_id: model_id.map(str::to_owned),
                input: image.to_owned(),
            },
            vector,
        );
    }

    fn lookup_or_synthesize(
        &self,
        table: &HashMap<MockLookupKey, Vec<f32>>,
        modality: u8,
        model_id: Option<&str>,
        input: &str,
    ) -> QuorixResult<Vec<f32>> {
        let key = MockLookupKey {
            model_id: model_id.map(str::to_owned),
            input: input.to_owned(),
        };
        if let Some(vec) = table.get(&key) {
            validate_embedding(vec)?;
            return Ok(vec.clone());
        }
        Ok(deterministic_unit_vector(
            self.dimension,
            modality,
            model_id.unwrap_or(""),
            input,
        ))
    }
}

impl EmbeddingProvider for DeterministicMockEmbeddingProvider {
    fn embed_text(&self, model_id: Option<&str>, text: &str) -> QuorixResult<Vec<f32>> {
        self.lookup_or_synthesize(&self.text_vectors, b'T', model_id, text)
    }

    fn embed_image(&self, model_id: Option<&str>, image: &str) -> QuorixResult<Vec<f32>> {
        self.lookup_or_synthesize(&self.image_vectors, b'I', model_id, image)
    }
}

fn validate_embedding(vec: &[f32]) -> QuorixResult<()> {
    if vec.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "[neural] embedding provider returned an empty vector".to_owned(),
        });
    }
    if vec.iter().any(|v| !v.is_finite()) {
        return Err(QuorixError::IllegalArgument {
            reason: "[neural] embedding provider returned a non-finite coordinate".to_owned(),
        });
    }
    Ok(())
}

fn normalize_l2(vec: &mut [f32]) {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for v in vec {
            *v *= inv;
        }
    }
}

fn fnv1a_64(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn deterministic_unit_vector(dim: usize, modality: u8, model_id: &str, input: &str) -> Vec<f32> {
    let mut seed: u64 = 0xCBF2_9CE4_8422_2325;
    seed = fnv1a_64(seed, &[modality, 0]);
    seed = fnv1a_64(seed, model_id.as_bytes());
    seed = fnv1a_64(seed, &[0]);
    seed = fnv1a_64(seed, input.as_bytes());

    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        // Map top 24 bits uniformly into [-1.0, 1.0].
        let r = splitmix64(&mut seed) >> 40;
        let unit = (r as f32) / ((1_u32 << 24) as f32);
        out.push(unit * 2.0 - 1.0);
    }
    if out.iter().all(|&v| v == 0.0) {
        out[0] = 1.0;
    }
    normalize_l2(&mut out);
    out
}

/// Returns `true` if `query` contains any [`Query::Neural`] node at any nesting depth.
#[must_use]
pub fn contains_neural(query: &Query) -> bool {
    match query {
        Query::Neural(_) => true,
        Query::Bool(b) => {
            b.must.iter().any(contains_neural)
                || b.filter.iter().any(contains_neural)
                || b.should.iter().any(contains_neural)
                || b.must_not.iter().any(contains_neural)
        }
        Query::ConstantScore(cs) => contains_neural(&cs.filter),
        Query::Boosting(b) => contains_neural(&b.positive) || contains_neural(&b.negative),
        Query::DisMax(dm) => dm.queries.iter().any(contains_neural),
        Query::FunctionScore(fs) => {
            contains_neural(&fs.query)
                || fs
                    .functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(contains_neural))
        }
        Query::ScriptScore(ss) => contains_neural(&ss.query),
        Query::Sltr(q) => q
            .model
            .features
            .iter()
            .filter_map(|f| f.query.as_ref())
            .any(contains_neural),
        Query::Pinned(p) => contains_neural(&p.organic),
        Query::Nested(n) => contains_neural(&n.query),
        Query::HasChild(hc) => contains_neural(&hc.query),
        Query::HasParent(hp) => contains_neural(&hp.query),
        Query::Knn(k) => k.filter.as_deref().is_some_and(contains_neural),
        Query::Hybrid(h) => {
            h.queries.iter().any(contains_neural)
                || h.filter.as_deref().is_some_and(contains_neural)
        }
        _ => false,
    }
}

/// Recursively rewrites every [`Query::Neural`] node into [`Query::Knn`] using `provider`,
/// preserving `k`, `min_score`, `max_distance`, recursively rewritten `filter`,
/// `method_parameters.ef_search`, and `boost`.
pub fn rewrite_neural_queries(
    query: &Query,
    provider: &dyn EmbeddingProvider,
) -> QuorixResult<(Query, NeuralRewriteStats)> {
    let mut stats = NeuralRewriteStats::default();
    let rewritten = rewrite_recursive(query, provider, &mut stats)?;
    Ok((rewritten, stats))
}

fn rewrite_single_neural(
    q: &NeuralQuery,
    provider: &dyn EmbeddingProvider,
    stats: &mut NeuralRewriteStats,
) -> QuorixResult<Query> {
    let model_id = q.model_id.as_deref();
    let vector = match (q.query_text.as_deref(), q.query_image.as_deref()) {
        (Some(text), None) => {
            stats.text_embeddings += 1;
            provider.embed_text(model_id, text)?
        }
        (None, Some(image)) => {
            stats.image_embeddings += 1;
            provider.embed_image(model_id, image)?
        }
        (Some(text), Some(image)) => {
            stats.multimodal_embeddings += 1;
            provider.embed_multimodal(model_id, Some(text), Some(image))?
        }
        (None, None) => {
            return Err(QuorixError::IllegalArgument {
                reason: "[neural] query requires at least one of [query_text] or [query_image]"
                    .to_owned(),
            });
        }
    };
    validate_embedding(&vector)?;

    let filter = match q.filter.as_deref() {
        Some(f) => Some(Box::new(rewrite_recursive(f, provider, stats)?)),
        None => None,
    };

    let (k, min_score, max_distance) =
        if q.k.is_none() && q.min_score.is_none() && q.max_distance.is_none() {
            (Some(DEFAULT_NEURAL_K), None, None)
        } else {
            (q.k, q.min_score, q.max_distance)
        };

    stats.neural_queries_rewritten += 1;
    Ok(Query::Knn(Box::new(KnnQuery {
        field: q.field.clone(),
        vector,
        k,
        min_score,
        max_distance,
        filter,
        ef_search: q.method_parameters.as_ref().and_then(|mp| mp.ef_search),
        rescore: None,
        oversample_factor: None,
        expand_nested_docs: q
            .method_parameters
            .as_ref()
            .and_then(|mp| mp.expand_nested_docs)
            .unwrap_or(false),
        boost: q.boost,
    })))
}

fn rewrite_recursive(
    query: &Query,
    provider: &dyn EmbeddingProvider,
    stats: &mut NeuralRewriteStats,
) -> QuorixResult<Query> {
    Ok(match query {
        Query::Neural(q) => rewrite_single_neural(q, provider, stats)?,
        Query::Bool(q) => {
            let mut out = q.clone();
            out.must = q
                .must
                .iter()
                .map(|c| rewrite_recursive(c, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            out.filter = q
                .filter
                .iter()
                .map(|c| rewrite_recursive(c, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            out.should = q
                .should
                .iter()
                .map(|c| rewrite_recursive(c, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            out.must_not = q
                .must_not
                .iter()
                .map(|c| rewrite_recursive(c, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            Query::Bool(out)
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rewrite_recursive(&q.filter, provider, stats)?);
            Query::ConstantScore(out)
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rewrite_recursive(&q.positive, provider, stats)?);
            out.negative = Box::new(rewrite_recursive(&q.negative, provider, stats)?);
            Query::Boosting(out)
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_recursive(c, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            Query::DisMax(out)
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_recursive(&q.query, provider, stats)?);
            for func in &mut out.functions {
                if let Some(ref f) = func.filter {
                    func.filter = Some(rewrite_recursive(f, provider, stats)?);
                }
            }
            Query::FunctionScore(out)
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_recursive(&q.query, provider, stats)?);
            Query::ScriptScore(out)
        }
        Query::Sltr(q) => {
            Query::Sltr(q.try_map_queries(|inner| rewrite_recursive(inner, provider, stats))?)
        }
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rewrite_recursive(&q.organic, provider, stats)?);
            Query::Pinned(out)
        }
        Query::Nested(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_recursive(&q.query, provider, stats)?);
            Query::Nested(out)
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_recursive(&q.query, provider, stats)?);
            Query::HasChild(out)
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_recursive(&q.query, provider, stats)?);
            Query::HasParent(out)
        }
        Query::Knn(q) => {
            let mut out = q.clone();
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_recursive(filter, provider, stats)?));
            }
            Query::Knn(out)
        }
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|sub| rewrite_recursive(sub, provider, stats))
                .collect::<QuorixResult<Vec<_>>>()?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_recursive(filter, provider, stats)?));
            }
            Query::Hybrid(out)
        }
        other => other.clone(),
    })
}

/// Vector payload variants for one `knn_vector` field.
#[derive(Debug, Clone, Copy)]
pub enum KnnVectorDocs<'a> {
    /// Dense FP32 vectors (`data_type: float` or `byte` widened to exact integer `f32`).
    Float(&'a [(u32, Vec<f32>)]),
    /// Packed binary byte vectors (`data_type: binary`, length `dimension / 8` bytes per doc).
    Binary(&'a [(u32, Vec<u8>)]),
}

/// Input batch describing one dense `knn_vector` field to encode into `SectionKind::Vectors`.
#[derive(Debug, Clone, Copy)]
pub struct KnnVectorFieldInput<'a> {
    /// Target `knn_vector` field name.
    pub field_name: &'a str,
    /// Vector dimension (bit count for `data_type: binary`).
    pub dimension: usize,
    /// Space type (`"l2"`, `"cosinesimil"`, `"innerproduct"`, `"hamming"`).
    pub space_type: &'a str,
    /// Configured k-NN engine (used for `ScoreTransform` on binary fields).
    pub engine: quorix_common::KnnEngine,
    /// HNSW maximum bidirectional neighbors per node (`m`, OpenSearch 3.10.1 default `16`).
    pub m: usize,
    /// HNSW build-time candidate list size (`ef_construction`, OpenSearch 3.10.1 default `100`,
    /// or `256` for binary/quantized `8x`/`16x`/`32x`).
    pub ef_construction: usize,
    /// Element data type (`float`, `byte`, or `binary`).
    pub data_type: quorix_common::KnnDataType,
    /// Effective compression level (`1x`..=`32x`; `on_disk` defaults to `32x`).
    pub compression_level: quorix_common::KnnCompressionLevel,
    /// Number of HNSW builder threads granted by the node-wide thread budget.
    pub num_threads: usize,
    /// Optional cooperative cancellation flag checked during graph construction.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
    /// `(doc_id, vector)` pairs to index into the segment vector section.
    pub docs: KnnVectorDocs<'a>,
}

/// Encodes one or more dense `knn_vector` fields into a `.qseg` `SectionKind::Vectors` byte
/// payload backed by FP32 HNSW graphs or packed binary Hamming stores.
pub fn encode_knn_vector_section(fields: &[KnnVectorFieldInput<'_>]) -> QuorixResult<Vec<u8>> {
    use quorix_common::{KnnCompressionLevel, KnnDataType};
    use quorix_index::VectorSectionWriter;
    use quorix_vector::{
        BinaryHammingStore, DistanceMetric, HnswConfig, HnswIndex, HnswQuantization,
    };

    let mut section = VectorSectionWriter::new();
    for field in fields {
        let field_name = field.field_name;
        let dim = field.dimension;
        if dim == 0 {
            continue;
        }
        let docs = match field.docs {
            KnnVectorDocs::Binary(bin_docs) => {
                if bin_docs.is_empty() || !dim.is_multiple_of(8) {
                    continue;
                }
                let bytes_per_vec = dim / 8;
                let mut doc_ids = Vec::with_capacity(bin_docs.len());
                let mut packed = Vec::with_capacity(bin_docs.len() * bytes_per_vec);
                for (doc_id, vec) in bin_docs {
                    if vec.len() != bytes_per_vec {
                        continue;
                    }
                    doc_ids.push(*doc_id);
                    packed.extend_from_slice(vec);
                }
                if doc_ids.is_empty() {
                    continue;
                }
                let store =
                    BinaryHammingStore::new(dim, packed).map_err(|e| QuorixError::Internal {
                        reason: format!("failed to build binary store for [{field_name}]: {e}"),
                        caused_by: None,
                    })?;
                section
                    .add_binary_hamming_field(field_name, doc_ids, store, field.engine)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!(
                            "failed to encode binary vector section for [{field_name}]: {e}"
                        ),
                        caused_by: None,
                    })?;
                continue;
            }
            KnnVectorDocs::Float(float_docs) => {
                if float_docs.is_empty() {
                    continue;
                }
                float_docs
            }
        };
        let space_type = field.space_type;
        let metric = match space_type {
            "cosinesimil" | "cosine" => DistanceMetric::Cosine,
            "innerproduct" | "inner_product" | "dot_product" => DistanceMetric::InnerProduct,
            _ => DistanceMetric::L2,
        };
        let mut doc_ids = Vec::with_capacity(docs.len());
        let mut flat = Vec::with_capacity(docs.len() * dim);
        for (doc_id, vec) in docs {
            if vec.len() != dim || vec.iter().any(|v| !v.is_finite()) {
                continue;
            }
            doc_ids.push(*doc_id);
            flat.extend_from_slice(vec);
        }
        if doc_ids.is_empty() {
            continue;
        }
        let (quantization, store_cold_fp32) = if field.data_type == KnnDataType::Byte {
            // Byte vectors are stored as exact integer f32 without a new wire tag.
            (HnswQuantization::Fp32, false)
        } else {
            // Quantized float levels persist the cold 4KB-aligned FP32 tail for mmap rescoring
            // and lossless merges.
            match field.compression_level {
                KnnCompressionLevel::X1 => (HnswQuantization::Fp32, false),
                KnnCompressionLevel::X2 => (HnswQuantization::Fp16, true),
                KnnCompressionLevel::X4 => (HnswQuantization::Sq8, true),
                KnnCompressionLevel::X8 => (HnswQuantization::RaBitQ4, true),
                KnnCompressionLevel::X16 => (HnswQuantization::RaBitQ2, true),
                KnnCompressionLevel::X32 => (HnswQuantization::RaBitQ1, true),
            }
        };
        let m = field.m.max(2);
        let ef_construction = field.ef_construction.max(1);
        let hnsw = HnswIndex::build_from_flat_cancellable(
            &flat,
            dim,
            HnswConfig {
                m,
                ef_construction,
                metric,
                quantization,
                block_size: 64,
                seed: 42,
                num_threads: field.num_threads.max(1),
            },
            field.cancel,
        )
        .map_err(|e| match e {
            quorix_vector::VectorError::Cancelled => QuorixError::TaskCancelled {
                reason: format!("HNSW graph build cancelled for [{field_name}]"),
            },
            other => QuorixError::Internal {
                reason: format!("failed to build HNSW index for [{field_name}]: {other}"),
                caused_by: None,
            },
        })?;
        let cold_fp32 = store_cold_fp32.then_some(flat.as_slice());
        section
            .add_hnsw_field(field_name, doc_ids, hnsw, cold_fp32)
            .map_err(|e| QuorixError::Internal {
                reason: format!("failed to encode vector section for [{field_name}]: {e}"),
                caused_by: None,
            })?;
    }
    section.encode().map_err(|e| QuorixError::Internal {
        reason: format!("failed to finalize vector section: {e}"),
        caused_by: None,
    })
}
