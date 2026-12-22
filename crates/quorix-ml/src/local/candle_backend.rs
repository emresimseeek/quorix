//! Pure-Rust `candle-core` BERT-family Transformer encoder backend.
//!
//! Works universally on CPU including static `x86_64-unknown-linux-musl` builds with zero
//! C/C++ runtime dependencies and `#![deny(unsafe_code)]`.

use std::collections::HashMap;

use quorix_common::QuorixError;
use serde::{Deserialize, Serialize};

use crate::tokenizer::WordPieceTokenizer;

use super::{
    ExecutionProvider, LocalBackendKind, LocalInferenceBackend, ModelTaskType, PoolingStrategy,
    l2_normalize_in_place, sigmoid,
};

/// Architectural configuration for a BERT-family encoder (MiniLM, BGE, E5, SPLADE, Cross-Encoder).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BertConfig {
    /// Vocabulary size (rows in `word_embeddings`).
    pub vocab_size: usize,
    /// Hidden dimension `H`.
    pub hidden_size: usize,
    /// Number of Transformer encoder layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads `N` (`hidden_size % num_attention_heads == 0`).
    pub num_attention_heads: usize,
    /// Feed-forward intermediate dimension `I`.
    pub intermediate_size: usize,
    /// Maximum positional embedding length.
    pub max_position_embeddings: usize,
    /// Number of token-type segments (typically 2 for BERT).
    pub type_vocab_size: usize,
    /// LayerNorm numerical stability epsilon.
    pub layer_norm_eps: f64,
    /// Dense pooling strategy (`Mean` or `Cls`).
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize dense embedding outputs.
    pub l2_normalize: bool,
    /// Minimum SPLADE sparse weight kept after pruning.
    pub sparse_threshold: f32,
}

impl BertConfig {
    /// Validates architectural invariants.
    pub fn validate(&self) -> Result<(), QuorixError> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.intermediate_size == 0
            || self.max_position_embeddings == 0
            || self.type_vocab_size == 0
        {
            return Err(QuorixError::IllegalArgument {
                reason: "BERT config dimensions must all be > 0".to_string(),
            });
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "hidden_size ({}) must be divisible by num_attention_heads ({})",
                    self.hidden_size, self.num_attention_heads
                ),
            });
        }
        if self.layer_norm_eps <= 0.0 || !self.layer_norm_eps.is_finite() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "layer_norm_eps must be finite and > 0, got {}",
                    self.layer_norm_eps
                ),
            });
        }
        Ok(())
    }

    /// Head dimension `hidden_size / num_attention_heads`.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Weights for a single BERT Transformer encoder layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BertLayerWeights {
    /// Query projection weight `[H, H]`.
    pub q_weight: Vec<f32>,
    /// Query projection bias `[H]`.
    pub q_bias: Vec<f32>,
    /// Key projection weight `[H, H]`.
    pub k_weight: Vec<f32>,
    /// Key projection bias `[H]`.
    pub k_bias: Vec<f32>,
    /// Value projection weight `[H, H]`.
    pub v_weight: Vec<f32>,
    /// Value projection bias `[H]`.
    pub v_bias: Vec<f32>,
    /// Attention output projection weight `[H, H]`.
    pub attn_out_weight: Vec<f32>,
    /// Attention output projection bias `[H]`.
    pub attn_out_bias: Vec<f32>,
    /// Attention residual LayerNorm weight `[H]`.
    pub attn_ln_weight: Vec<f32>,
    /// Attention residual LayerNorm bias `[H]`.
    pub attn_ln_bias: Vec<f32>,
    /// FFN expansion weight `[I, H]`.
    pub ffn_up_weight: Vec<f32>,
    /// FFN expansion bias `[I]`.
    pub ffn_up_bias: Vec<f32>,
    /// FFN contraction weight `[H, I]`.
    pub ffn_down_weight: Vec<f32>,
    /// FFN contraction bias `[H]`.
    pub ffn_down_bias: Vec<f32>,
    /// FFN residual LayerNorm weight `[H]`.
    pub ffn_ln_weight: Vec<f32>,
    /// FFN residual LayerNorm bias `[H]`.
    pub ffn_ln_bias: Vec<f32>,
}

/// Optional masked-language-model (MLM) projection head used by SPLADE sparse encoders.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlmHeadWeights {
    /// Transform dense weight `[H, H]`.
    pub transform_weight: Vec<f32>,
    /// Transform dense bias `[H]`.
    pub transform_bias: Vec<f32>,
    /// Transform LayerNorm weight `[H]`.
    pub ln_weight: Vec<f32>,
    /// Transform LayerNorm bias `[H]`.
    pub ln_bias: Vec<f32>,
    /// Vocabulary decoder weight `[vocab_size, H]`.
    pub decoder_weight: Vec<f32>,
    /// Vocabulary decoder bias `[vocab_size]`.
    pub decoder_bias: Vec<f32>,
}

/// Optional cross-encoder scalar classification head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankHeadWeights {
    /// Linear weight `[H]`.
    pub weight: Vec<f32>,
    /// Scalar bias.
    pub bias: f32,
}

/// Full BERT-family weight bundle loadable from JSON or deterministic initialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BertWeights {
    /// Token embedding table `[vocab_size, H]`.
    pub word_embeddings: Vec<f32>,
    /// Positional embedding table `[max_position_embeddings, H]`.
    pub position_embeddings: Vec<f32>,
    /// Token-type embedding table `[type_vocab_size, H]`.
    pub token_type_embeddings: Vec<f32>,
    /// Embedding LayerNorm weight `[H]`.
    pub embeddings_ln_weight: Vec<f32>,
    /// Embedding LayerNorm bias `[H]`.
    pub embeddings_ln_bias: Vec<f32>,
    /// Ordered Transformer encoder layers.
    pub layers: Vec<BertLayerWeights>,
    /// Optional pooler dense weight `[H, H]` (applied to `[CLS]` with `tanh`).
    pub pooler_weight: Option<Vec<f32>>,
    /// Optional pooler dense bias `[H]`.
    pub pooler_bias: Option<Vec<f32>>,
    /// Optional MLM head for SPLADE sparse encoding.
    pub mlm_head: Option<MlmHeadWeights>,
    /// Optional classification head for cross-encoder reranking.
    pub rerank_head: Option<RerankHeadWeights>,
}

impl BertWeights {
    /// Generates deterministic pseudo-random weights using a splitmix64 PRNG so tests are
    /// completely reproducible with zero external downloads.
    pub fn deterministic(config: &BertConfig, seed: u64) -> Result<Self, QuorixError> {
        config.validate()?;
        let mut rng = SplitMix64::new(seed);
        let h = config.hidden_size;
        let i = config.intermediate_size;
        let v = config.vocab_size;
        let scale = 0.08_f32;

        let word_embeddings = rng.vec(v * h, scale);
        let position_embeddings = rng.vec(config.max_position_embeddings * h, scale);
        let token_type_embeddings = rng.vec(config.type_vocab_size * h, scale * 0.5);
        let embeddings_ln_weight = vec![1.0; h];
        let embeddings_ln_bias = vec![0.0; h];

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(BertLayerWeights {
                q_weight: rng.vec(h * h, scale),
                q_bias: rng.vec(h, scale * 0.25),
                k_weight: rng.vec(h * h, scale),
                k_bias: rng.vec(h, scale * 0.25),
                v_weight: rng.vec(h * h, scale),
                v_bias: rng.vec(h, scale * 0.25),
                attn_out_weight: rng.vec(h * h, scale),
                attn_out_bias: rng.vec(h, scale * 0.25),
                attn_ln_weight: vec![1.0; h],
                attn_ln_bias: vec![0.0; h],
                ffn_up_weight: rng.vec(i * h, scale),
                ffn_up_bias: rng.vec(i, scale * 0.25),
                ffn_down_weight: rng.vec(h * i, scale),
                ffn_down_bias: rng.vec(h, scale * 0.25),
                ffn_ln_weight: vec![1.0; h],
                ffn_ln_bias: vec![0.0; h],
            });
        }

        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            embeddings_ln_weight,
            embeddings_ln_bias,
            layers,
            pooler_weight: Some(rng.vec(h * h, scale)),
            pooler_bias: Some(rng.vec(h, scale * 0.25)),
            mlm_head: Some(MlmHeadWeights {
                transform_weight: rng.vec(h * h, scale),
                transform_bias: rng.vec(h, scale * 0.25),
                ln_weight: vec![1.0; h],
                ln_bias: vec![0.0; h],
                decoder_weight: rng.vec(v * h, scale),
                decoder_bias: rng.vec(v, scale * 0.1),
            }),
            rerank_head: Some(RerankHeadWeights {
                weight: rng.vec(h, scale),
                bias: 0.0,
            }),
        })
    }

    /// Parses weights from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, QuorixError> {
        serde_json::from_str(json).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse BertWeights JSON: {err}"),
            line: Some(err.line() as u32),
            col: Some(err.column() as u32),
            caused_by: None,
        })
    }

    /// Serializes weights to a JSON string.
    pub fn to_json(&self) -> Result<String, QuorixError> {
        serde_json::to_string(self).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize BertWeights JSON: {err}"),
            caused_by: None,
        })
    }

    /// Validates all tensor element counts against `config`.
    pub fn validate(&self, config: &BertConfig) -> Result<(), QuorixError> {
        config.validate()?;
        let h = config.hidden_size;
        let i = config.intermediate_size;
        let v = config.vocab_size;

        check_len("word_embeddings", self.word_embeddings.len(), v * h)?;
        check_len(
            "position_embeddings",
            self.position_embeddings.len(),
            config.max_position_embeddings * h,
        )?;
        check_len(
            "token_type_embeddings",
            self.token_type_embeddings.len(),
            config.type_vocab_size * h,
        )?;
        check_len("embeddings_ln_weight", self.embeddings_ln_weight.len(), h)?;
        check_len("embeddings_ln_bias", self.embeddings_ln_bias.len(), h)?;

        if self.layers.len() != config.num_hidden_layers {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "expected {} encoder layers, got {}",
                    config.num_hidden_layers,
                    self.layers.len()
                ),
            });
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            check_len(
                &format!("layer[{idx}].q_weight"),
                layer.q_weight.len(),
                h * h,
            )?;
            check_len(&format!("layer[{idx}].q_bias"), layer.q_bias.len(), h)?;
            check_len(
                &format!("layer[{idx}].k_weight"),
                layer.k_weight.len(),
                h * h,
            )?;
            check_len(&format!("layer[{idx}].k_bias"), layer.k_bias.len(), h)?;
            check_len(
                &format!("layer[{idx}].v_weight"),
                layer.v_weight.len(),
                h * h,
            )?;
            check_len(&format!("layer[{idx}].v_bias"), layer.v_bias.len(), h)?;
            check_len(
                &format!("layer[{idx}].attn_out_weight"),
                layer.attn_out_weight.len(),
                h * h,
            )?;
            check_len(
                &format!("layer[{idx}].attn_out_bias"),
                layer.attn_out_bias.len(),
                h,
            )?;
            check_len(
                &format!("layer[{idx}].attn_ln_weight"),
                layer.attn_ln_weight.len(),
                h,
            )?;
            check_len(
                &format!("layer[{idx}].attn_ln_bias"),
                layer.attn_ln_bias.len(),
                h,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_up_weight"),
                layer.ffn_up_weight.len(),
                i * h,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_up_bias"),
                layer.ffn_up_bias.len(),
                i,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_down_weight"),
                layer.ffn_down_weight.len(),
                h * i,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_down_bias"),
                layer.ffn_down_bias.len(),
                h,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_ln_weight"),
                layer.ffn_ln_weight.len(),
                h,
            )?;
            check_len(
                &format!("layer[{idx}].ffn_ln_bias"),
                layer.ffn_ln_bias.len(),
                h,
            )?;
        }
        if let (Some(pw), Some(pb)) = (&self.pooler_weight, &self.pooler_bias) {
            check_len("pooler_weight", pw.len(), h * h)?;
            check_len("pooler_bias", pb.len(), h)?;
        } else if self.pooler_weight.is_some() != self.pooler_bias.is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "pooler_weight and pooler_bias must both be present or both absent"
                    .to_string(),
            });
        }
        if let Some(mlm) = &self.mlm_head {
            check_len("mlm.transform_weight", mlm.transform_weight.len(), h * h)?;
            check_len("mlm.transform_bias", mlm.transform_bias.len(), h)?;
            check_len("mlm.ln_weight", mlm.ln_weight.len(), h)?;
            check_len("mlm.ln_bias", mlm.ln_bias.len(), h)?;
            check_len("mlm.decoder_weight", mlm.decoder_weight.len(), v * h)?;
            check_len("mlm.decoder_bias", mlm.decoder_bias.len(), v)?;
        }
        if let Some(head) = &self.rerank_head {
            check_len("rerank_head.weight", head.weight.len(), h)?;
        }
        Ok(())
    }
}

fn check_len(name: &str, actual: usize, expected: usize) -> Result<(), QuorixError> {
    if actual != expected {
        return Err(QuorixError::IllegalArgument {
            reason: format!("weight '{name}' length mismatch: expected {expected}, got {actual}"),
        });
    }
    Ok(())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        // Maps uniformly into [-scale, +scale].
        let unit = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

#[cfg(feature = "candle")]
mod inner {
    use candle_core::{Device, Tensor};

    use super::*;
    use crate::tokenizer::EncodedSequence;

    struct LayerTensors {
        q_w: Tensor,
        q_b: Tensor,
        k_w: Tensor,
        k_b: Tensor,
        v_w: Tensor,
        v_b: Tensor,
        out_w: Tensor,
        out_b: Tensor,
        attn_ln_w: Tensor,
        attn_ln_b: Tensor,
        ffn_up_w: Tensor,
        ffn_up_b: Tensor,
        ffn_down_w: Tensor,
        ffn_down_b: Tensor,
        ffn_ln_w: Tensor,
        ffn_ln_b: Tensor,
    }

    struct MlmTensors {
        transform_w: Tensor,
        transform_b: Tensor,
        ln_w: Tensor,
        ln_b: Tensor,
        decoder_w: Tensor,
        decoder_b: Tensor,
    }

    struct RerankTensors {
        weight: Tensor,
        bias: f32,
    }

    /// Pure-Rust `candle-core` BERT-family encoder executing on `Device::Cpu`.
    pub struct CandleBertBackend {
        config: BertConfig,
        task_type: ModelTaskType,
        tokenizer: WordPieceTokenizer,
        device: Device,
        word_embeddings: Tensor,
        position_embeddings: Tensor,
        token_type_embeddings: Tensor,
        embeddings_ln_w: Tensor,
        embeddings_ln_b: Tensor,
        layers: Vec<LayerTensors>,
        pooler: Option<(Tensor, Tensor)>,
        mlm: Option<MlmTensors>,
        rerank_head: Option<RerankTensors>,
    }

    impl CandleBertBackend {
        /// Builds a CPU-backed `CandleBertBackend` from validated config, weights, and tokenizer.
        pub fn new(
            config: BertConfig,
            weights: &BertWeights,
            tokenizer: WordPieceTokenizer,
            task_type: ModelTaskType,
        ) -> Result<Self, QuorixError> {
            weights.validate(&config)?;
            let device = Device::Cpu;
            let h = config.hidden_size;
            let i = config.intermediate_size;
            let v = config.vocab_size;

            let word_embeddings =
                tensor_from_vec(weights.word_embeddings.clone(), (v, h), &device)?;
            let position_embeddings = tensor_from_vec(
                weights.position_embeddings.clone(),
                (config.max_position_embeddings, h),
                &device,
            )?;
            let token_type_embeddings = tensor_from_vec(
                weights.token_type_embeddings.clone(),
                (config.type_vocab_size, h),
                &device,
            )?;
            let embeddings_ln_w =
                tensor_from_vec(weights.embeddings_ln_weight.clone(), h, &device)?;
            let embeddings_ln_b = tensor_from_vec(weights.embeddings_ln_bias.clone(), h, &device)?;

            let mut layers = Vec::with_capacity(weights.layers.len());
            for l in &weights.layers {
                layers.push(LayerTensors {
                    q_w: tensor_from_vec(l.q_weight.clone(), (h, h), &device)?,
                    q_b: tensor_from_vec(l.q_bias.clone(), h, &device)?,
                    k_w: tensor_from_vec(l.k_weight.clone(), (h, h), &device)?,
                    k_b: tensor_from_vec(l.k_bias.clone(), h, &device)?,
                    v_w: tensor_from_vec(l.v_weight.clone(), (h, h), &device)?,
                    v_b: tensor_from_vec(l.v_bias.clone(), h, &device)?,
                    out_w: tensor_from_vec(l.attn_out_weight.clone(), (h, h), &device)?,
                    out_b: tensor_from_vec(l.attn_out_bias.clone(), h, &device)?,
                    attn_ln_w: tensor_from_vec(l.attn_ln_weight.clone(), h, &device)?,
                    attn_ln_b: tensor_from_vec(l.attn_ln_bias.clone(), h, &device)?,
                    ffn_up_w: tensor_from_vec(l.ffn_up_weight.clone(), (i, h), &device)?,
                    ffn_up_b: tensor_from_vec(l.ffn_up_bias.clone(), i, &device)?,
                    ffn_down_w: tensor_from_vec(l.ffn_down_weight.clone(), (h, i), &device)?,
                    ffn_down_b: tensor_from_vec(l.ffn_down_bias.clone(), h, &device)?,
                    ffn_ln_w: tensor_from_vec(l.ffn_ln_weight.clone(), h, &device)?,
                    ffn_ln_b: tensor_from_vec(l.ffn_ln_bias.clone(), h, &device)?,
                });
            }

            let pooler = match (&weights.pooler_weight, &weights.pooler_bias) {
                (Some(pw), Some(pb)) => Some((
                    tensor_from_vec(pw.clone(), (h, h), &device)?,
                    tensor_from_vec(pb.clone(), h, &device)?,
                )),
                _ => None,
            };

            let mlm = match &weights.mlm_head {
                Some(m) => Some(MlmTensors {
                    transform_w: tensor_from_vec(m.transform_weight.clone(), (h, h), &device)?,
                    transform_b: tensor_from_vec(m.transform_bias.clone(), h, &device)?,
                    ln_w: tensor_from_vec(m.ln_weight.clone(), h, &device)?,
                    ln_b: tensor_from_vec(m.ln_bias.clone(), h, &device)?,
                    decoder_w: tensor_from_vec(m.decoder_weight.clone(), (v, h), &device)?,
                    decoder_b: tensor_from_vec(m.decoder_bias.clone(), v, &device)?,
                }),
                None => None,
            };

            let rerank_head = weights
                .rerank_head
                .as_ref()
                .map(|r| -> Result<RerankTensors, QuorixError> {
                    Ok(RerankTensors {
                        weight: tensor_from_vec(r.weight.clone(), (1, h), &device)?,
                        bias: r.bias,
                    })
                })
                .transpose()?;

            Ok(Self {
                config,
                task_type,
                tokenizer,
                device,
                word_embeddings,
                position_embeddings,
                token_type_embeddings,
                embeddings_ln_w,
                embeddings_ln_b,
                layers,
                pooler,
                mlm,
                rerank_head,
            })
        }

        /// Returns the model configuration.
        #[must_use]
        pub fn config(&self) -> &BertConfig {
            &self.config
        }

        /// Runs the BERT encoder on a padded batch of tokenized sequences and returns
        /// `[batch, seq_len, hidden_size]`.
        fn forward_encoder(
            &self,
            batch: &[EncodedSequence],
        ) -> Result<(Tensor, Tensor), QuorixError> {
            let bsz = batch.len();
            let seq_len = batch.first().map(EncodedSequence::len).unwrap_or(0);
            if seq_len > self.config.max_position_embeddings {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "sequence length {seq_len} exceeds max_position_embeddings {}",
                        self.config.max_position_embeddings
                    ),
                });
            }

            let mut flat_ids = Vec::with_capacity(bsz * seq_len);
            let mut flat_types = Vec::with_capacity(bsz * seq_len);
            let mut flat_mask = Vec::with_capacity(bsz * seq_len);

            for seq in batch {
                if seq.len() != seq_len {
                    return Err(QuorixError::IllegalArgument {
                        reason: "batch sequences must be padded to equal length".to_string(),
                    });
                }
                for &id in &seq.input_ids {
                    if id as usize >= self.config.vocab_size {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "token id {id} exceeds vocab_size {}",
                                self.config.vocab_size
                            ),
                        });
                    }
                    flat_ids.push(id);
                }
                for &tt in &seq.token_type_ids {
                    if tt as usize >= self.config.type_vocab_size {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "token_type_id {tt} exceeds type_vocab_size {}",
                                self.config.type_vocab_size
                            ),
                        });
                    }
                    flat_types.push(tt);
                }
                for &m in &seq.attention_mask {
                    flat_mask.push(m as f32);
                }
            }

            let ids_t =
                Tensor::from_vec(flat_ids, bsz * seq_len, &self.device).map_err(candle_err)?;
            let types_t =
                Tensor::from_vec(flat_types, bsz * seq_len, &self.device).map_err(candle_err)?;
            let mask_t =
                Tensor::from_vec(flat_mask, (bsz, seq_len), &self.device).map_err(candle_err)?;

            let h = self.config.hidden_size;
            let word_emb = self
                .word_embeddings
                .index_select(&ids_t, 0)
                .map_err(candle_err)?
                .reshape((bsz, seq_len, h))
                .map_err(candle_err)?;
            let type_emb = self
                .token_type_embeddings
                .index_select(&types_t, 0)
                .map_err(candle_err)?
                .reshape((bsz, seq_len, h))
                .map_err(candle_err)?;
            let pos_emb = self
                .position_embeddings
                .narrow(0, 0, seq_len)
                .map_err(candle_err)?
                .unsqueeze(0)
                .map_err(candle_err)?;

            let sum_emb = word_emb
                .add(&type_emb)
                .map_err(candle_err)?
                .broadcast_add(&pos_emb)
                .map_err(candle_err)?;

            let mut hidden = layer_norm(
                &sum_emb,
                &self.embeddings_ln_w,
                &self.embeddings_ln_b,
                self.config.layer_norm_eps,
            )?;

            // Build additive attention mask [B, 1, 1, S]: 0.0 for real tokens, -1e9 for pad.
            let neg_inf_mask = mask_t
                .affine(-1.0, 1.0)
                .map_err(candle_err)?
                .affine(-1e9, 0.0)
                .map_err(candle_err)?
                .unsqueeze(1)
                .map_err(candle_err)?
                .unsqueeze(1)
                .map_err(candle_err)?;

            let num_heads = self.config.num_attention_heads;
            let head_dim = self.config.head_dim();
            let scale = 1.0 / (head_dim as f64).sqrt();

            for layer in &self.layers {
                let q = linear_3d(&hidden, &layer.q_w, &layer.q_b)?
                    .reshape((bsz, seq_len, num_heads, head_dim))
                    .map_err(candle_err)?
                    .transpose(1, 2)
                    .map_err(candle_err)?
                    .contiguous()
                    .map_err(candle_err)?;
                let k = linear_3d(&hidden, &layer.k_w, &layer.k_b)?
                    .reshape((bsz, seq_len, num_heads, head_dim))
                    .map_err(candle_err)?
                    .transpose(1, 2)
                    .map_err(candle_err)?
                    .contiguous()
                    .map_err(candle_err)?;
                let v = linear_3d(&hidden, &layer.v_w, &layer.v_b)?
                    .reshape((bsz, seq_len, num_heads, head_dim))
                    .map_err(candle_err)?
                    .transpose(1, 2)
                    .map_err(candle_err)?
                    .contiguous()
                    .map_err(candle_err)?;

                let k_t = k
                    .transpose(2, 3)
                    .map_err(candle_err)?
                    .contiguous()
                    .map_err(candle_err)?;
                let scores = q
                    .matmul(&k_t)
                    .map_err(candle_err)?
                    .affine(scale, 0.0)
                    .map_err(candle_err)?
                    .broadcast_add(&neg_inf_mask)
                    .map_err(candle_err)?;

                let probs = softmax_last_dim(&scores)?;
                let ctx = probs
                    .matmul(&v)
                    .map_err(candle_err)?
                    .transpose(1, 2)
                    .map_err(candle_err)?
                    .contiguous()
                    .map_err(candle_err)?
                    .reshape((bsz, seq_len, h))
                    .map_err(candle_err)?;

                let attn_out = linear_3d(&ctx, &layer.out_w, &layer.out_b)?;
                let attn_res = hidden.add(&attn_out).map_err(candle_err)?;
                let attn_norm = layer_norm(
                    &attn_res,
                    &layer.attn_ln_w,
                    &layer.attn_ln_b,
                    self.config.layer_norm_eps,
                )?;

                let ffn_mid = linear_3d(&attn_norm, &layer.ffn_up_w, &layer.ffn_up_b)?
                    .gelu_erf()
                    .map_err(candle_err)?;
                let ffn_out = linear_3d(&ffn_mid, &layer.ffn_down_w, &layer.ffn_down_b)?;
                let ffn_res = attn_norm.add(&ffn_out).map_err(candle_err)?;
                hidden = layer_norm(
                    &ffn_res,
                    &layer.ffn_ln_w,
                    &layer.ffn_ln_b,
                    self.config.layer_norm_eps,
                )?;
            }

            Ok((hidden, mask_t))
        }

        /// Computes raw cross-encoder logits prior to sigmoid activation.
        pub fn rerank_logits(
            &self,
            query: &str,
            documents: &[&str],
        ) -> Result<Vec<f32>, QuorixError> {
            if documents.is_empty() {
                return Ok(Vec::new());
            }
            let head = self
                .rerank_head
                .as_ref()
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "model weights do not include a cross-encoder rerank_head".to_string(),
                })?;
            let batch = self.tokenizer.encode_pair_batch(query, documents)?;
            let (hidden, _mask) = self.forward_encoder(&batch)?;
            // Extract [CLS] token representations [B, H].
            let mut cls = hidden
                .narrow(1, 0, 1)
                .map_err(candle_err)?
                .squeeze(1)
                .map_err(candle_err)?;
            if let Some((pw, pb)) = &self.pooler {
                cls = linear_2d(&cls, pw, pb)?.tanh().map_err(candle_err)?;
            }
            let w_t = head.weight.t().map_err(candle_err)?;
            let logits = cls
                .matmul(&w_t)
                .map_err(candle_err)?
                .squeeze(1)
                .map_err(candle_err)?
                .affine(1.0, f64::from(head.bias))
                .map_err(candle_err)?;
            logits.to_vec1::<f32>().map_err(candle_err)
        }
    }

    impl LocalInferenceBackend for CandleBertBackend {
        fn task_type(&self) -> ModelTaskType {
            self.task_type
        }

        fn backend_kind(&self) -> LocalBackendKind {
            LocalBackendKind::Candle
        }

        fn execution_provider(&self) -> ExecutionProvider {
            ExecutionProvider::Cpu
        }

        fn embed_dense(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError> {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let batch = self.tokenizer.encode_batch(texts)?;
            let (hidden, mask_t) = self.forward_encoder(&batch)?;

            let pooled = match self.config.pooling {
                PoolingStrategy::Cls => hidden
                    .narrow(1, 0, 1)
                    .map_err(candle_err)?
                    .squeeze(1)
                    .map_err(candle_err)?,
                PoolingStrategy::Mean => {
                    let mask_exp = mask_t.unsqueeze(2).map_err(candle_err)?;
                    let weighted = hidden.broadcast_mul(&mask_exp).map_err(candle_err)?;
                    let summed = weighted.sum(1).map_err(candle_err)?;
                    let counts = mask_exp
                        .sum(1)
                        .map_err(candle_err)?
                        .clamp(1e-9_f64, f64::MAX)
                        .map_err(candle_err)?;
                    summed.broadcast_div(&counts).map_err(candle_err)?
                }
            };

            let mut vectors = pooled.to_vec2::<f32>().map_err(candle_err)?;
            if self.config.l2_normalize {
                for vec in &mut vectors {
                    l2_normalize_in_place(vec);
                }
            }
            Ok(vectors)
        }

        fn encode_sparse(&self, texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            let mlm = self
                .mlm
                .as_ref()
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "model weights do not include an MLM head required for SPLADE encoding"
                        .to_string(),
                })?;
            let batch = self.tokenizer.encode_batch(texts)?;
            let (hidden, mask_t) = self.forward_encoder(&batch)?;

            let transformed = linear_3d(&hidden, &mlm.transform_w, &mlm.transform_b)?
                .gelu_erf()
                .map_err(candle_err)?;
            let normed = layer_norm(
                &transformed,
                &mlm.ln_w,
                &mlm.ln_b,
                self.config.layer_norm_eps,
            )?;
            let logits = linear_3d(&normed, &mlm.decoder_w, &mlm.decoder_b)?;

            // SPLADE activation: log(1 + ReLU(x)), masked by attention_mask, max-pooled over seq_len.
            let relu = logits.relu().map_err(candle_err)?;
            let activated = relu
                .affine(1.0, 1.0)
                .map_err(candle_err)?
                .log()
                .map_err(candle_err)?;
            let mask_exp = mask_t.unsqueeze(2).map_err(candle_err)?;
            let masked = activated.broadcast_mul(&mask_exp).map_err(candle_err)?;
            let pooled = masked.max(1).map_err(candle_err)?;

            let rows = pooled.to_vec2::<f32>().map_err(candle_err)?;
            let threshold = self.config.sparse_threshold.max(0.0);
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let mut map = HashMap::new();
                for (tok_id, weight) in row.into_iter().enumerate() {
                    if weight > threshold
                        && let Some(tok) = self.tokenizer.id_to_token(tok_id as u32)
                    {
                        map.insert(tok.to_string(), weight);
                    }
                }
                results.push(map);
            }
            Ok(results)
        }

        fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
            let logits = self.rerank_logits(query, documents)?;
            Ok(logits.into_iter().map(sigmoid).collect())
        }
    }

    fn tensor_from_vec<S: Into<candle_core::Shape>>(
        data: Vec<f32>,
        shape: S,
        device: &Device,
    ) -> Result<Tensor, QuorixError> {
        Tensor::from_vec(data, shape, device).map_err(candle_err)
    }

    fn linear_2d(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor, QuorixError> {
        let w_t = weight.t().map_err(candle_err)?;
        x.matmul(&w_t)
            .map_err(candle_err)?
            .broadcast_add(bias)
            .map_err(candle_err)
    }

    fn linear_3d(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor, QuorixError> {
        let (b, s, in_dim) = x.dims3().map_err(candle_err)?;
        let out_dim = weight.dim(0).map_err(candle_err)?;
        let x2 = x.reshape((b * s, in_dim)).map_err(candle_err)?;
        let y2 = linear_2d(&x2, weight, bias)?;
        y2.reshape((b, s, out_dim)).map_err(candle_err)
    }

    fn layer_norm(
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        eps: f64,
    ) -> Result<Tensor, QuorixError> {
        let last_dim = x.rank().saturating_sub(1);
        let mean = x.mean_keepdim(last_dim).map_err(candle_err)?;
        let centered = x.broadcast_sub(&mean).map_err(candle_err)?;
        let var = centered
            .sqr()
            .map_err(candle_err)?
            .mean_keepdim(last_dim)
            .map_err(candle_err)?;
        let denom = var
            .affine(1.0, eps)
            .map_err(candle_err)?
            .sqrt()
            .map_err(candle_err)?;
        let norm = centered.broadcast_div(&denom).map_err(candle_err)?;
        norm.broadcast_mul(gamma)
            .map_err(candle_err)?
            .broadcast_add(beta)
            .map_err(candle_err)
    }

    fn softmax_last_dim(x: &Tensor) -> Result<Tensor, QuorixError> {
        let last_dim = x.rank().saturating_sub(1);
        let max_val = x.max_keepdim(last_dim).map_err(candle_err)?;
        let shifted = x.broadcast_sub(&max_val).map_err(candle_err)?;
        let exp = shifted.exp().map_err(candle_err)?;
        let sum = exp.sum_keepdim(last_dim).map_err(candle_err)?;
        exp.broadcast_div(&sum).map_err(candle_err)
    }

    fn candle_err(err: candle_core::Error) -> QuorixError {
        QuorixError::Internal {
            reason: format!("candle inference error: {err}"),
            caused_by: None,
        }
    }
}

#[cfg(feature = "candle")]
pub use inner::CandleBertBackend;

#[cfg(not(feature = "candle"))]
/// Stub backend compiled when the `candle` feature is disabled.
pub struct CandleBertBackend;

#[cfg(not(feature = "candle"))]
impl CandleBertBackend {
    /// Returns `ServiceUnavailable` because the `candle` feature is not enabled.
    pub fn new(
        _config: BertConfig,
        _weights: &BertWeights,
        _tokenizer: WordPieceTokenizer,
        _task_type: ModelTaskType,
    ) -> Result<Self, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "candle backend is disabled; rebuild quorix-ml with feature 'candle'"
                .to_string(),
        })
    }

    /// Returns `ServiceUnavailable` because the `candle` feature is not enabled.
    pub fn rerank_logits(
        &self,
        _query: &str,
        _documents: &[&str],
    ) -> Result<Vec<f32>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "candle backend is disabled".to_string(),
        })
    }
}

#[cfg(not(feature = "candle"))]
impl LocalInferenceBackend for CandleBertBackend {
    fn task_type(&self) -> ModelTaskType {
        ModelTaskType::TextEmbedding
    }

    fn backend_kind(&self) -> LocalBackendKind {
        LocalBackendKind::Candle
    }

    fn execution_provider(&self) -> ExecutionProvider {
        ExecutionProvider::Cpu
    }

    fn embed_dense(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "candle backend is disabled".to_string(),
        })
    }

    fn encode_sparse(&self, _texts: &[&str]) -> Result<Vec<HashMap<String, f32>>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "candle backend is disabled".to_string(),
        })
    }

    fn rerank(&self, _query: &str, _documents: &[&str]) -> Result<Vec<f32>, QuorixError> {
        Err(QuorixError::ServiceUnavailable {
            reason: "candle backend is disabled".to_string(),
        })
    }
}
