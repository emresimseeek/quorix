//! Integration tests for local ML inference backends (`candle`, `ort`), pure-Rust WordPiece
//! tokenization, and content-addressed `XXH3-128` model chunk storage.

use std::path::PathBuf;
use std::sync::Arc;

use quorix_common::QuorixError;
use quorix_ml::{
    BertConfig, BertWeights, CANDLE_BACKEND_SUPPORTED, CandleBertBackend, DEFAULT_CHUNK_SIZE,
    ExecutionProvider, LocalBackendKind, LocalInferenceBackend, LocalModelRegistry, ModelChunk,
    ModelChunkStore, ModelFormat, ModelLifecycleState, ModelMetadata, ModelTaskType, OrtBackend,
    OrtRuntimeConfig, PoolingStrategy, TokenizerConfig, WordPieceTokenizer, compute_xxh3_128_hex,
    cosine_similarity, discover_ort_dylib, l2_normalize_in_place, sigmoid,
};

fn sample_vocab_tokens() -> Vec<String> {
    vec![
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "hello",
        "world",
        "rust",
        "##y",
        "search",
        "##ing",
        "cafe",
        "naive",
        "uber",
        "vector",
        "query",
        "doc",
        "relevant",
        "unrelated",
        "apple",
        "banana",
        "fast",
        "engine",
        ".",
        ",",
        "!",
        "中",
        "文",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn sample_tokenizer(max_seq_len: usize) -> WordPieceTokenizer {
    WordPieceTokenizer::from_vocab_list(
        sample_vocab_tokens(),
        TokenizerConfig::default().with_max_seq_len(max_seq_len),
    )
    .expect("valid sample vocab")
}

#[test]
fn tokenizer_vocab_txt_wordpiece_and_accents() {
    let vocab_txt = sample_vocab_tokens().join("\n");
    let tok = WordPieceTokenizer::from_vocab_txt(
        &vocab_txt,
        TokenizerConfig::default().with_max_seq_len(16),
    )
    .expect("load vocab.txt");

    let seq = tok
        .encode("Café naïve, searching rusty! 中文 unknownwordxyz")
        .expect("encode");

    assert_eq!(
        seq.tokens,
        vec![
            "[CLS]", "cafe", "naive", ",", "search", "##ing", "rust", "##y", "!", "中", "文",
            "[UNK]", "[SEP]",
        ]
    );
    assert_eq!(seq.input_ids.len(), seq.attention_mask.len());
    assert_eq!(seq.input_ids.len(), seq.token_type_ids.len());
    assert!(seq.attention_mask.iter().all(|&m| m == 1));
    assert!(seq.token_type_ids.iter().all(|&t| t == 0));
}

#[test]
fn tokenizer_json_and_pair_truncation() {
    let json = r###"{
        "normalizer": { "lowercase": true, "strip_accents": true },
        "truncation": { "max_length": 8 },
        "added_tokens": [
            { "id": 0, "content": "[PAD]" },
            { "id": 1, "content": "[UNK]" },
            { "id": 2, "content": "[CLS]" },
            { "id": 3, "content": "[SEP]" }
        ],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "rust": 4,
                "search": 5,
                "fast": 6,
                "vector": 7,
                "engine": 8,
                "query": 9
            }
        }
    }"###;

    let tok = WordPieceTokenizer::from_tokenizer_json(json, 32).expect("parse tokenizer.json");
    assert_eq!(tok.config().max_seq_len, 8);

    // Pair fits 8 - 3 = 5 content tokens total; longest-first truncation trims doc.
    let pair = tok
        .encode_pair("rust query", "fast vector search engine rust")
        .expect("encode pair");
    assert_eq!(pair.len(), 8);
    assert_eq!(pair.tokens[0], "[CLS]");
    assert_eq!(pair.tokens[3], "[SEP]");
    assert_eq!(pair.tokens[7], "[SEP]");
    assert_eq!(pair.token_type_ids, vec![0, 0, 0, 0, 1, 1, 1, 1]);
}

#[test]
fn tokenizer_batch_padding() {
    let tok = sample_tokenizer(16);
    let batch = tok
        .encode_batch(&["rust", "fast vector search"])
        .expect("batch");
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].len(), 5);
    assert_eq!(batch[1].len(), 5);
    assert_eq!(batch[0].attention_mask, vec![1, 1, 1, 0, 0]);
    assert_eq!(batch[0].input_ids[3], tok.pad_id());
    assert_eq!(batch[0].input_ids[4], tok.pad_id());
}

// --- Independent pure-scalar BERT reference implementation for parity verification ---

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun formula 7.1.26 (max error ~1.5e-7).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn scalar_gelu_erf(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + erf_approx(xf / std::f64::consts::SQRT_2))) as f32
}

fn scalar_linear(x: &[f32], w: &[f32], b: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = f64::from(b[o]);
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += f64::from(x[i]) * f64::from(row[i]);
        }
        out[o] = acc as f32;
    }
    out
}

fn scalar_layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f64) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            ((f64::from(v) - mean) * inv * f64::from(gamma[i]) + f64::from(beta[i])) as f32
        })
        .collect()
}

fn scalar_forward_encoder(
    cfg: &BertConfig,
    weights: &BertWeights,
    input_ids: &[u32],
    token_type_ids: &[u32],
    attention_mask: &[u32],
) -> Vec<Vec<f32>> {
    let seq_len = input_ids.len();
    let h = cfg.hidden_size;
    let i_dim = cfg.intermediate_size;
    let num_heads = cfg.num_attention_heads;
    let head_dim = cfg.head_dim();
    let scale = 1.0 / (head_dim as f64).sqrt();

    let mut hidden: Vec<Vec<f32>> = (0..seq_len)
        .map(|s| {
            let tid = input_ids[s] as usize;
            let tt = token_type_ids[s] as usize;
            let sum: Vec<f32> = (0..h)
                .map(|d| {
                    weights.word_embeddings[tid * h + d]
                        + weights.position_embeddings[s * h + d]
                        + weights.token_type_embeddings[tt * h + d]
                })
                .collect();
            scalar_layer_norm(
                &sum,
                &weights.embeddings_ln_weight,
                &weights.embeddings_ln_bias,
                cfg.layer_norm_eps,
            )
        })
        .collect();

    for layer in &weights.layers {
        let q: Vec<Vec<f32>> = hidden
            .iter()
            .map(|row| scalar_linear(row, &layer.q_weight, &layer.q_bias, h, h))
            .collect();
        let k: Vec<Vec<f32>> = hidden
            .iter()
            .map(|row| scalar_linear(row, &layer.k_weight, &layer.k_bias, h, h))
            .collect();
        let v: Vec<Vec<f32>> = hidden
            .iter()
            .map(|row| scalar_linear(row, &layer.v_weight, &layer.v_bias, h, h))
            .collect();

        let mut attn_ctx = vec![vec![0.0f32; h]; seq_len];
        for head in 0..num_heads {
            let off = head * head_dim;
            for sq in 0..seq_len {
                let mut scores = vec![0.0f64; seq_len];
                let mut max_s = f64::NEG_INFINITY;
                for sk in 0..seq_len {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[sq][off + d]) * f64::from(k[sk][off + d]);
                    }
                    let mask_bias = if attention_mask[sk] == 0 { -1e9 } else { 0.0 };
                    let s = dot * scale + mask_bias;
                    scores[sk] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for sk in 0..seq_len {
                        acc += (exps[sk] / sum_e) * f64::from(v[sk][off + d]);
                    }
                    attn_ctx[sq][off + d] = acc as f32;
                }
            }
        }

        let mut next_hidden = Vec::with_capacity(seq_len);
        for s in 0..seq_len {
            let proj = scalar_linear(
                &attn_ctx[s],
                &layer.attn_out_weight,
                &layer.attn_out_bias,
                h,
                h,
            );
            let res: Vec<f32> = (0..h).map(|d| hidden[s][d] + proj[d]).collect();
            let norm1 = scalar_layer_norm(
                &res,
                &layer.attn_ln_weight,
                &layer.attn_ln_bias,
                cfg.layer_norm_eps,
            );
            let mid: Vec<f32> =
                scalar_linear(&norm1, &layer.ffn_up_weight, &layer.ffn_up_bias, i_dim, h)
                    .into_iter()
                    .map(scalar_gelu_erf)
                    .collect();
            let down = scalar_linear(&mid, &layer.ffn_down_weight, &layer.ffn_down_bias, h, i_dim);
            let res2: Vec<f32> = (0..h).map(|d| norm1[d] + down[d]).collect();
            next_hidden.push(scalar_layer_norm(
                &res2,
                &layer.ffn_ln_weight,
                &layer.ffn_ln_bias,
                cfg.layer_norm_eps,
            ));
        }
        hidden = next_hidden;
    }

    hidden
}

#[test]
fn candle_bert_dense_embedding_matches_scalar_reference() {
    assert!(std::hint::black_box(CANDLE_BACKEND_SUPPORTED));
    let tok = sample_tokenizer(16);
    let cfg = BertConfig {
        vocab_size: tok.vocab_size(),
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-5,
        pooling: PoolingStrategy::Mean,
        l2_normalize: true,
        sparse_threshold: 0.0,
    };
    let weights = BertWeights::deterministic(&cfg, 42).expect("deterministic weights");

    // Round-trip weights through JSON to verify loader parity.
    let json = weights.to_json().expect("serialize weights");
    let loaded_weights = BertWeights::from_json(&json).expect("deserialize weights");

    let backend = CandleBertBackend::new(
        cfg.clone(),
        &loaded_weights,
        tok.clone(),
        ModelTaskType::TextEmbedding,
    )
    .expect("create candle backend");
    assert_eq!(backend.backend_kind(), LocalBackendKind::Candle);
    assert_eq!(backend.execution_provider(), ExecutionProvider::Cpu);

    let texts = ["rust search", "fast vector search engine"];
    let got = backend.embed_dense(&texts).expect("embed dense");
    assert_eq!(got.len(), 2);

    let encoded_batch = tok.encode_batch(&texts).expect("encode batch");
    let mut max_abs_diff = 0.0f32;
    for (idx, seq) in encoded_batch.iter().enumerate() {
        let hidden = scalar_forward_encoder(
            &cfg,
            &loaded_weights,
            &seq.input_ids,
            &seq.token_type_ids,
            &seq.attention_mask,
        );
        let mut expected = vec![0.0f32; cfg.hidden_size];
        let mut count = 0.0f32;
        for (s, &m) in seq.attention_mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            count += 1.0;
            for d in 0..cfg.hidden_size {
                expected[d] += hidden[s][d];
            }
        }
        for val in &mut expected {
            *val /= count;
        }
        l2_normalize_in_place(&mut expected);

        let cos = cosine_similarity(&got[idx], &expected);
        assert!(
            (1.0 - cos).abs() < 1e-4,
            "cosine mismatch for text {idx}: cos={cos}"
        );
        let norm: f32 = got[idx].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "output not L2-normalized: {norm}"
        );

        for (&a, &b) in got[idx].iter().zip(expected.iter()) {
            max_abs_diff = max_abs_diff.max((a - b).abs());
        }
    }
    assert!(
        max_abs_diff < 1e-5,
        "max abs diff exceeded 1e-5: {max_abs_diff}"
    );

    // Padding invariance: single short text must match batched short text.
    let single = backend.embed_dense(&["rust search"]).expect("single");
    let pad_diff = single[0]
        .iter()
        .zip(got[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(pad_diff < 1e-5, "padding invariance failed: {pad_diff}");
}

#[test]
fn candle_bert_cls_pooling_and_splade_sparse() {
    let tok = sample_tokenizer(16);
    let cfg = BertConfig {
        vocab_size: tok.vocab_size(),
        hidden_size: 12,
        num_hidden_layers: 1,
        num_attention_heads: 3,
        intermediate_size: 24,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-5,
        pooling: PoolingStrategy::Cls,
        l2_normalize: false,
        sparse_threshold: 0.01,
    };
    let weights = BertWeights::deterministic(&cfg, 99).expect("weights");
    let backend = CandleBertBackend::new(
        cfg.clone(),
        &weights,
        tok.clone(),
        ModelTaskType::SparseEncoding,
    )
    .expect("backend");

    // Verify CLS pooling.
    let cls_vec = backend.embed_dense(&["vector query"]).expect("cls embed");
    let seq = tok.encode("vector query").expect("encode");
    let hidden = scalar_forward_encoder(
        &cfg,
        &weights,
        &seq.input_ids,
        &seq.token_type_ids,
        &seq.attention_mask,
    );
    let max_cls_diff = cls_vec[0]
        .iter()
        .zip(hidden[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_cls_diff < 1e-5, "CLS pooling diff: {max_cls_diff}");

    // Verify SPLADE sparse encoding against scalar reference.
    let mlm = weights.mlm_head.as_ref().expect("mlm head");
    let mut expected_sparse = vec![0.0f32; cfg.vocab_size];
    for (s, &m) in seq.attention_mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let transformed: Vec<f32> = scalar_linear(
            &hidden[s],
            &mlm.transform_weight,
            &mlm.transform_bias,
            cfg.hidden_size,
            cfg.hidden_size,
        )
        .into_iter()
        .map(scalar_gelu_erf)
        .collect();
        let normed = scalar_layer_norm(
            &transformed,
            &mlm.ln_weight,
            &mlm.ln_bias,
            cfg.layer_norm_eps,
        );
        let logits = scalar_linear(
            &normed,
            &mlm.decoder_weight,
            &mlm.decoder_bias,
            cfg.vocab_size,
            cfg.hidden_size,
        );
        for (v_idx, logit) in logits.into_iter().enumerate() {
            let w = (1.0 + logit.max(0.0)).ln();
            if w > expected_sparse[v_idx] {
                expected_sparse[v_idx] = w;
            }
        }
    }

    let sparse_out = backend.encode_sparse(&["vector query"]).expect("splade");
    assert_eq!(sparse_out.len(), 1);
    assert!(!sparse_out[0].is_empty());

    let mut expected_count = 0usize;
    for (vid, expected_w) in expected_sparse.into_iter().enumerate() {
        let token = tok.id_to_token(vid as u32).expect("token");
        if expected_w > cfg.sparse_threshold {
            expected_count += 1;
            let got_w = sparse_out[0]
                .get(token)
                .copied()
                .expect("expected token missing from sparse output");
            assert!(got_w >= 0.0);
            assert!(
                (got_w - expected_w).abs() < 1e-5,
                "SPLADE weight mismatch for {token}: got={got_w}, expected={expected_w}"
            );
        }
    }
    assert_eq!(sparse_out[0].len(), expected_count);
}

#[test]
fn candle_bert_cross_encoder_reranker_orders_relevant_higher() {
    let tok = sample_tokenizer(16);
    let cfg = BertConfig {
        vocab_size: tok.vocab_size(),
        hidden_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        intermediate_size: 16,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        layer_norm_eps: 1e-5,
        pooling: PoolingStrategy::Cls,
        l2_normalize: false,
        sparse_threshold: 0.0,
    };
    let mut weights = BertWeights::deterministic(&cfg, 7).expect("weights");

    // Probe the encoder outputs for (query, relevant) and (query, irrelevant) and align the
    // linear classification head with (cls_rel - cls_irrel) so the test deterministically checks
    // both ranking order and sigmoid parity.
    let query = "rust search";
    let docs = ["relevant rust search engine", "unrelated apple banana"];
    let pairs = tok.encode_pair_batch(query, &docs).expect("pair batch");
    let h0 = scalar_forward_encoder(
        &cfg,
        &weights,
        &pairs[0].input_ids,
        &pairs[0].token_type_ids,
        &pairs[0].attention_mask,
    )[0]
    .clone();
    let h1 = scalar_forward_encoder(
        &cfg,
        &weights,
        &pairs[1].input_ids,
        &pairs[1].token_type_ids,
        &pairs[1].attention_mask,
    )[0]
    .clone();
    weights.pooler_weight = None;
    weights.pooler_bias = None;
    let direction: Vec<f32> = h0
        .iter()
        .zip(h1.iter())
        .map(|(a, b)| (a - b) * 5.0)
        .collect();
    let expected_logit_0: f32 = h0.iter().zip(direction.iter()).map(|(a, b)| a * b).sum();
    let expected_logit_1: f32 = h1.iter().zip(direction.iter()).map(|(a, b)| a * b).sum();
    weights.rerank_head = Some(quorix_ml::RerankHeadWeights {
        weight: direction,
        bias: 0.0,
    });

    let backend = CandleBertBackend::new(cfg, &weights, tok, ModelTaskType::CrossEncoderReranker)
        .expect("reranker backend");

    let scores = backend.rerank(query, &docs).expect("rerank");
    assert_eq!(scores.len(), 2);
    assert!(
        scores[0] > scores[1],
        "expected relevant doc ({}) > irrelevant doc ({})",
        scores[0],
        scores[1]
    );
    assert!((scores[0] - sigmoid(expected_logit_0)).abs() < 1e-5);
    assert!((scores[1] - sigmoid(expected_logit_1)).abs() < 1e-5);

    // Registry round-trip.
    let registry = LocalModelRegistry::new();
    registry
        .register("reranker-v1", Arc::new(backend))
        .expect("register");
    assert_eq!(registry.len().expect("len"), 1);
    assert_eq!(registry.model_ids().expect("ids"), vec!["reranker-v1"]);
    assert!(registry.get("reranker-v1").expect("get").is_some());
    assert!(registry.remove("reranker-v1").expect("remove").is_some());
    assert!(registry.is_empty().expect("empty"));
}

#[test]
fn ort_backend_handles_missing_dylib_gracefully() {
    let tok = sample_tokenizer(16);
    let missing_dylib = PathBuf::from("/nonexistent/quorix/libonnxruntime.missing.dylib");
    assert_eq!(discover_ort_dylib(Some(&missing_dylib)), None);

    let err = match OrtBackend::load(
        OrtRuntimeConfig {
            dylib_path: Some(missing_dylib),
            model_path: PathBuf::from("/nonexistent/quorix/model.onnx"),
            task_type: ModelTaskType::TextEmbedding,
            pooling: PoolingStrategy::Mean,
            l2_normalize: true,
            sparse_threshold: 0.0,
            requested_provider: ExecutionProvider::Cuda,
            intra_op_threads: Some(2),
        },
        tok,
    ) {
        Ok(_) => panic!("expected graceful ServiceUnavailable when dylib is absent"),
        Err(err) => err,
    };
    assert!(
        matches!(err, QuorixError::ServiceUnavailable { .. }),
        "expected ServiceUnavailable, got {err:?}"
    );
    assert!(ExecutionProvider::Cpu.resolve_or_fallback() == ExecutionProvider::Cpu);
}

#[test]
fn model_chunk_store_split_verify_corrupt_and_lifecycle() {
    assert_eq!(DEFAULT_CHUNK_SIZE, 4 * 1024 * 1024);
    let payload: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
    let (manifest, chunks) = ModelChunkStore::build_manifest_and_chunks(
        "minilm-l6-v2",
        "1.0.0",
        ModelFormat::CandleWeights,
        ModelTaskType::TextEmbedding,
        &payload,
        4096,
    )
    .expect("build manifest");

    assert_eq!(manifest.chunk_count, 3);
    assert_eq!(
        manifest.artifact_checksum_xxh3_128,
        compute_xxh3_128_hex(&payload)
    );

    let mut store = ModelChunkStore::new();
    store
        .register_model(ModelMetadata {
            model_id: "minilm-l6-v2".to_string(),
            name: "all-MiniLM-L6-v2".to_string(),
            version: "1.0.0".to_string(),
            manifest,
        })
        .expect("register model");

    // Incomplete reassembly fails cleanly.
    assert!(store.reassemble_and_verify("minilm-l6-v2").is_err());

    // Tampered chunk fails XXH3-128 verification.
    let mut bad_chunk = chunks[0].clone();
    bad_chunk.data[0] ^= 0xFF;
    let err = store
        .put_chunk("minilm-l6-v2", bad_chunk)
        .expect_err("corruption detected");
    assert!(matches!(err, QuorixError::StorageCorruption { .. }));

    // Recomputed digest that disagrees with manifest also fails.
    let wrong_chunk = ModelChunk::new(0, vec![0xAB; 4096]);
    let err = store
        .put_chunk("minilm-l6-v2", wrong_chunk)
        .expect_err("manifest mismatch detected");
    assert!(matches!(err, QuorixError::StorageCorruption { .. }));

    // Upload valid chunks out of order and reassemble.
    store
        .put_chunk("minilm-l6-v2", chunks[2].clone())
        .expect("chunk 2");
    store
        .put_chunk("minilm-l6-v2", chunks[0].clone())
        .expect("chunk 0");
    store
        .put_chunk("minilm-l6-v2", chunks[1].clone())
        .expect("chunk 1");

    let reassembled = store
        .reassemble_and_verify("minilm-l6-v2")
        .expect("reassemble");
    assert_eq!(reassembled, payload);

    // Lifecycle transitions across two ML nodes.
    let nodes = vec!["ml-node-1".to_string(), "ml-node-2".to_string()];
    store
        .begin_deploy("minilm-l6-v2", &nodes)
        .expect("begin deploy");
    assert_eq!(
        store.get_record("minilm-l6-v2").unwrap().state,
        ModelLifecycleState::Deploying
    );

    store
        .mark_node_deployed("minilm-l6-v2", "ml-node-1")
        .expect("node 1 deployed");
    assert_eq!(
        store.get_record("minilm-l6-v2").unwrap().state,
        ModelLifecycleState::Deploying
    );

    store
        .mark_node_deployed("minilm-l6-v2", "ml-node-2")
        .expect("node 2 deployed");
    let rec = store.get_record("minilm-l6-v2").unwrap();
    assert_eq!(rec.state, ModelLifecycleState::Deployed);
    assert_eq!(rec.deployed_nodes(), vec!["ml-node-1", "ml-node-2"]);

    // Undeploy single node leaves global state Deployed.
    store
        .undeploy("minilm-l6-v2", Some("ml-node-1"))
        .expect("undeploy node 1");
    let rec = store.get_record("minilm-l6-v2").unwrap();
    assert_eq!(rec.state, ModelLifecycleState::Deployed);
    assert_eq!(rec.deployed_nodes(), vec!["ml-node-2"]);

    // Undeploy remaining node transitions global state to Undeployed.
    store.undeploy("minilm-l6-v2", None).expect("undeploy all");
    assert_eq!(
        store.get_record("minilm-l6-v2").unwrap().state,
        ModelLifecycleState::Undeployed
    );

    // Redeploy failure transitions to DeployFailed.
    store
        .begin_deploy("minilm-l6-v2", &["ml-node-1".to_string()])
        .expect("redeploy");
    store
        .mark_node_failed("minilm-l6-v2", "ml-node-1", "out of memory")
        .expect("mark failed");
    assert!(matches!(
        store.get_record("minilm-l6-v2").unwrap().state,
        ModelLifecycleState::DeployFailed { .. }
    ));
}
