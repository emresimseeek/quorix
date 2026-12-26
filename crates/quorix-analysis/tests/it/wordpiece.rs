//! Tests for built-in `bert-uncased` and `mbert-uncased` WordPiece analyzers and tokenizers,
//! matching OpenSearch 3.10.1 (`ml-commons` `HFModelTokenizer`).

use quorix_analysis::{AnalyzeRequest, AnalyzerRegistry, WordPieceModel, WordPieceTokenizer};
use serde_json::{Value, json};

fn tokens(registry: &AnalyzerRegistry, req: Value) -> Vec<(String, u64, u64, String, u64)> {
    let parsed: AnalyzeRequest = serde_json::from_value(req).expect("request");
    let resp = registry.analyze_without_index(&parsed).expect("analyze");
    resp.tokens
        .expect("tokens")
        .into_iter()
        .map(|t| {
            (
                t.token,
                u64::from(t.start_offset),
                u64::from(t.end_offset),
                t.token_type,
                u64::from(t.position),
            )
        })
        .collect()
}

#[test]
fn bert_and_mbert_tokenization_matches_opensearch_3_10_1() {
    let reg = AnalyzerRegistry::with_builtins();

    assert_eq!(
        tokens(
            &reg,
            json!({"analyzer": "bert-uncased", "text": "Hello, world! Running café 東京"})
        ),
        vec![
            ("hello".into(), 0, 5, "word".into(), 0),
            (",".into(), 5, 6, "word".into(), 1),
            ("world".into(), 7, 12, "word".into(), 2),
            ("!".into(), 12, 13, "word".into(), 3),
            ("running".into(), 14, 21, "word".into(), 4),
            ("cafe".into(), 22, 26, "word".into(), 5),
            ("東".into(), 27, 28, "word".into(), 6),
            ("京".into(), 28, 29, "word".into(), 7),
        ]
    );

    assert_eq!(
        tokens(
            &reg,
            json!({"analyzer": "bert-uncased", "text": "zzxxyyqq123456"})
        ),
        vec![
            ("z".into(), 0, 1, "word".into(), 0),
            ("##z".into(), 1, 2, "word".into(), 1),
            ("##xx".into(), 2, 4, "word".into(), 2),
            ("##y".into(), 4, 5, "word".into(), 3),
            ("##y".into(), 5, 6, "word".into(), 4),
            ("##q".into(), 6, 7, "word".into(), 5),
            ("##q".into(), 7, 8, "word".into(), 6),
            ("##12".into(), 8, 10, "word".into(), 7),
            ("##34".into(), 10, 12, "word".into(), 8),
            ("##56".into(), 12, 14, "word".into(), 9),
        ]
    );

    // > 100 chars collapses to a single [UNK]; 100 chars still splits into subwords.
    let over_100 = "a".repeat(101);
    assert_eq!(
        tokens(&reg, json!({"analyzer": "bert-uncased", "text": over_100})),
        vec![("[UNK]".into(), 0, 101, "word".into(), 0)]
    );
    let exact_100 = "a".repeat(100);
    let exact_toks = tokens(&reg, json!({"analyzer": "bert-uncased", "text": exact_100}));
    assert!(exact_toks.len() > 1 && exact_toks[0].0 == "aaa");

    // Added tokens are case-sensitive and preserved unnormalized.
    assert_eq!(
        tokens(
            &reg,
            json!({"analyzer": "bert-uncased", "text": "[PAD][UNK][CLS][SEP][MASK] [cls]"})
        ),
        vec![
            ("[PAD]".into(), 0, 5, "word".into(), 0),
            ("[UNK]".into(), 5, 10, "word".into(), 1),
            ("[CLS]".into(), 10, 15, "word".into(), 2),
            ("[SEP]".into(), 15, 20, "word".into(), 3),
            ("[MASK]".into(), 20, 26, "word".into(), 4),
            ("[".into(), 27, 28, "word".into(), 5),
            ("cl".into(), 28, 30, "word".into(), 6),
            ("##s".into(), 30, 31, "word".into(), 7),
            ("]".into(), 31, 32, "word".into(), 8),
        ]
    );

    // Control characters are stripped; Unicode Zs/Zl/Zp whitespace splits tokens.
    assert_eq!(
        tokens(
            &reg,
            json!({"analyzer": "bert-uncased", "text": "a\x00b\x07c\x08d\x0be\x0cf\x1fg\x7fh\u{fffd}i\u{2028}j\u{00a0}k"})
        ),
        vec![
            ("abc".into(), 0, 5, "word".into(), 0),
            ("##de".into(), 6, 9, "word".into(), 1),
            ("##f".into(), 10, 11, "word".into(), 2),
            ("##ghi".into(), 12, 17, "word".into(), 3),
            ("j".into(), 18, 19, "word".into(), 4),
            ("k".into(), 20, 21, "word".into(), 5),
        ]
    );

    // CJK and Hangul NFD decomposition differ between bert-uncased and mbert-uncased.
    let cjk = "你好世界";
    assert_eq!(
        tokens(&reg, json!({"analyzer": "bert-uncased", "text": cjk}))
            .into_iter()
            .map(|t| t.0)
            .collect::<Vec<_>>(),
        vec!["[UNK]", "[UNK]", "世", "[UNK]"]
    );
    assert_eq!(
        tokens(&reg, json!({"analyzer": "mbert-uncased", "text": cjk}))
            .into_iter()
            .map(|t| t.0)
            .collect::<Vec<_>>(),
        vec!["你", "好", "世", "界"]
    );
    // CJK compatibility ideographs decompose via NFD before CJK lookup.
    assert_eq!(
        tokens(&reg, json!({"analyzer": "mbert-uncased", "text": "豈更車"}))
            .into_iter()
            .map(|t| t.0)
            .collect::<Vec<_>>(),
        vec!["豈", "更", "車"]
    );

    // Emoji uses scalar value (char) offsets matching HF tokenizers.
    assert_eq!(
        tokens(
            &reg,
            json!({"analyzer": "bert-uncased", "text": "a 🚀 b café"})
        ),
        vec![
            ("a".into(), 0, 1, "word".into(), 0),
            ("[UNK]".into(), 2, 3, "word".into(), 1),
            ("b".into(), 4, 5, "word".into(), 2),
            ("cafe".into(), 6, 10, "word".into(), 3),
        ]
    );

    // Tokenizer form in _analyze and direct API.
    assert_eq!(
        tokens(&reg, json!({"tokenizer": "mbert-uncased", "text": "你好"})),
        vec![
            ("你".into(), 0, 1, "word".into(), 0),
            ("好".into(), 1, 2, "word".into(), 1),
        ]
    );
    let direct = WordPieceTokenizer::new(WordPieceModel::BertUncased).tokenize("İstanbul ß");
    assert_eq!(direct[0].text, "istanbul");
    assert_eq!(direct[1].text, "ß");
}

#[test]
fn sparse_weights_match_opensearch_idf_and_deduplicate() {
    let reg = AnalyzerRegistry::with_builtins();
    let toks = reg
        .analyze_sparse_tokens("bert-uncased", "hello world hello")
        .expect("bert-uncased exists");
    assert_eq!(toks.len(), 2);
    assert_eq!(toks[0].0, "hello");
    assert!((toks[0].1 - 6.937_756_5).abs() < 1e-5, "got {}", toks[0].1);
    assert_eq!(toks[1].0, "world");
    assert!((toks[1].1 - 3.420_868_6).abs() < 1e-5, "got {}", toks[1].1);

    // Standard analyzer has no IDF table -> weight 1.0, deduplicated.
    let std_toks = reg
        .analyze_sparse_tokens("standard", "Hello World hello")
        .expect("standard exists");
    assert_eq!(
        std_toks,
        vec![("hello".to_owned(), 1.0), ("world".to_owned(), 1.0)]
    );

    assert!(
        reg.analyze_sparse_tokens("no_such_analyzer", "hi")
            .is_none()
    );
}
