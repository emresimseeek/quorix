//! Golden OpenSearch 3.10.1 `POST /_analyze` parity, custom analyzer composition, `explain: true`,
//! runtime extension hooks, and `400 illegal_argument_exception` envelope tests.

use std::sync::Arc;

use quorix_analysis::{
    AnalyzeRequest, AnalyzeText, Analyzer, AnalyzerConfig, AnalyzerRegistry, ComponentConfig,
    ComponentSpec, CustomAnalyzerConfig, DEFAULT_POSITION_INCREMENT_GAP, ENGLISH_STOP_WORDS,
    IndexAnalysisSettings, LowercaseTokenFilter, TokenEmitter, TokenFilter, TokenRef,
    WhitespaceTokenizer,
};
use quorix_common::{OpenSearchErrorEnvelope, QuorixError};
use serde_json::{Value, json};

fn analyze_json(registry: &AnalyzerRegistry, request_json: Value) -> Value {
    let req: AnalyzeRequest = serde_json::from_value(request_json).expect("valid AnalyzeRequest");
    let resp = registry.analyze(&req).expect("analyze succeeds");
    serde_json::to_value(resp).expect("serialize AnalyzeResponse")
}

fn assert_illegal_argument_envelope(err: QuorixError, expected_substr: &str) {
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "illegal_argument_exception");
    let envelope = OpenSearchErrorEnvelope::from(&err);
    let json = envelope.to_json_string().expect("serialize error envelope");
    let parsed: Value = serde_json::from_str(&json).expect("valid error JSON");
    assert_eq!(parsed["status"], 400);
    assert_eq!(parsed["error"]["type"], "illegal_argument_exception");
    assert_eq!(
        parsed["error"]["root_cause"][0]["type"],
        "illegal_argument_exception"
    );
    let reason = parsed["error"]["reason"].as_str().expect("reason string");
    assert!(
        reason.contains(expected_substr),
        "expected reason {reason:?} to contain {expected_substr:?}"
    );
    assert_eq!(parsed["error"]["root_cause"][0]["reason"], reason);
}

#[test]
fn golden_opensearch_3_10_1_all_five_builtin_analyzers() {
    let registry = AnalyzerRegistry::with_builtins();
    let sample = "The 2 QUICK Brown-Foxes jumped over the lazy dog's bone.";

    // 1. standard
    let standard = analyze_json(&registry, json!({ "analyzer": "standard", "text": sample }));
    assert_eq!(
        standard,
        json!({
            "tokens": [
                { "token": "the", "start_offset": 0, "end_offset": 3, "type": "<ALPHANUM>", "position": 0 },
                { "token": "2", "start_offset": 4, "end_offset": 5, "type": "<NUM>", "position": 1 },
                { "token": "quick", "start_offset": 6, "end_offset": 11, "type": "<ALPHANUM>", "position": 2 },
                { "token": "brown", "start_offset": 12, "end_offset": 17, "type": "<ALPHANUM>", "position": 3 },
                { "token": "foxes", "start_offset": 18, "end_offset": 23, "type": "<ALPHANUM>", "position": 4 },
                { "token": "jumped", "start_offset": 24, "end_offset": 30, "type": "<ALPHANUM>", "position": 5 },
                { "token": "over", "start_offset": 31, "end_offset": 35, "type": "<ALPHANUM>", "position": 6 },
                { "token": "the", "start_offset": 36, "end_offset": 39, "type": "<ALPHANUM>", "position": 7 },
                { "token": "lazy", "start_offset": 40, "end_offset": 44, "type": "<ALPHANUM>", "position": 8 },
                { "token": "dog's", "start_offset": 45, "end_offset": 50, "type": "<ALPHANUM>", "position": 9 },
                { "token": "bone", "start_offset": 51, "end_offset": 55, "type": "<ALPHANUM>", "position": 10 }
            ]
        })
    );

    // 2. simple
    let simple = analyze_json(&registry, json!({ "analyzer": "simple", "text": sample }));
    assert_eq!(
        simple,
        json!({
            "tokens": [
                { "token": "the", "start_offset": 0, "end_offset": 3, "type": "word", "position": 0 },
                { "token": "quick", "start_offset": 6, "end_offset": 11, "type": "word", "position": 1 },
                { "token": "brown", "start_offset": 12, "end_offset": 17, "type": "word", "position": 2 },
                { "token": "foxes", "start_offset": 18, "end_offset": 23, "type": "word", "position": 3 },
                { "token": "jumped", "start_offset": 24, "end_offset": 30, "type": "word", "position": 4 },
                { "token": "over", "start_offset": 31, "end_offset": 35, "type": "word", "position": 5 },
                { "token": "the", "start_offset": 36, "end_offset": 39, "type": "word", "position": 6 },
                { "token": "lazy", "start_offset": 40, "end_offset": 44, "type": "word", "position": 7 },
                { "token": "dog", "start_offset": 45, "end_offset": 48, "type": "word", "position": 8 },
                { "token": "s", "start_offset": 49, "end_offset": 50, "type": "word", "position": 9 },
                { "token": "bone", "start_offset": 51, "end_offset": 55, "type": "word", "position": 10 }
            ]
        })
    );

    // 3. whitespace
    let whitespace = analyze_json(
        &registry,
        json!({ "analyzer": "whitespace", "text": sample }),
    );
    assert_eq!(
        whitespace,
        json!({
            "tokens": [
                { "token": "The", "start_offset": 0, "end_offset": 3, "type": "word", "position": 0 },
                { "token": "2", "start_offset": 4, "end_offset": 5, "type": "word", "position": 1 },
                { "token": "QUICK", "start_offset": 6, "end_offset": 11, "type": "word", "position": 2 },
                { "token": "Brown-Foxes", "start_offset": 12, "end_offset": 23, "type": "word", "position": 3 },
                { "token": "jumped", "start_offset": 24, "end_offset": 30, "type": "word", "position": 4 },
                { "token": "over", "start_offset": 31, "end_offset": 35, "type": "word", "position": 5 },
                { "token": "the", "start_offset": 36, "end_offset": 39, "type": "word", "position": 6 },
                { "token": "lazy", "start_offset": 40, "end_offset": 44, "type": "word", "position": 7 },
                { "token": "dog's", "start_offset": 45, "end_offset": 50, "type": "word", "position": 8 },
                { "token": "bone.", "start_offset": 51, "end_offset": 56, "type": "word", "position": 9 }
            ]
        })
    );

    // 4. keyword
    let keyword = analyze_json(&registry, json!({ "analyzer": "keyword", "text": sample }));
    assert_eq!(
        keyword,
        json!({
            "tokens": [
                { "token": sample, "start_offset": 0, "end_offset": 56, "type": "word", "position": 0 }
            ]
        })
    );

    // 5. stop
    let stop = analyze_json(&registry, json!({ "analyzer": "stop", "text": sample }));
    assert_eq!(
        stop,
        json!({
            "tokens": [
                { "token": "quick", "start_offset": 6, "end_offset": 11, "type": "word", "position": 1 },
                { "token": "brown", "start_offset": 12, "end_offset": 17, "type": "word", "position": 2 },
                { "token": "foxes", "start_offset": 18, "end_offset": 23, "type": "word", "position": 3 },
                { "token": "jumped", "start_offset": 24, "end_offset": 30, "type": "word", "position": 4 },
                { "token": "over", "start_offset": 31, "end_offset": 35, "type": "word", "position": 5 },
                { "token": "lazy", "start_offset": 40, "end_offset": 44, "type": "word", "position": 7 },
                { "token": "dog", "start_offset": 45, "end_offset": 48, "type": "word", "position": 8 },
                { "token": "s", "start_offset": 49, "end_offset": 50, "type": "word", "position": 9 },
                { "token": "bone", "start_offset": 51, "end_offset": 55, "type": "word", "position": 10 }
            ]
        })
    );

    // Confirm default analyzer matches standard and canonical English stop-word count.
    assert_eq!(ENGLISH_STOP_WORDS.len(), 33);
    assert_eq!(analyze_json(&registry, json!({ "text": sample })), standard);
    assert_eq!(
        analyze_json(&registry, json!({ "analyzer": "default", "text": sample })),
        standard
    );
}

#[test]
fn stopwords_positions_empty_nbsp_emoji_and_multivalue_gaps() {
    let registry = AnalyzerRegistry::with_builtins();

    // Leading, middle, consecutive, and trailing stopwords.
    let stop_edges = analyze_json(
        &registry,
        json!({ "analyzer": "stop", "text": "The quick and of fox is" }),
    );
    assert_eq!(
        stop_edges,
        json!({
            "tokens": [
                { "token": "quick", "start_offset": 4, "end_offset": 9, "type": "word", "position": 1 },
                { "token": "fox", "start_offset": 17, "end_offset": 20, "type": "word", "position": 4 }
            ]
        })
    );

    // Empty string and empty array; omitted text is a 400 validation error.
    for analyzer in ["standard", "simple", "whitespace", "keyword", "stop"] {
        let expected_empty = if analyzer == "keyword" {
            json!({
                "tokens": [
                    { "token": "", "start_offset": 0, "end_offset": 0, "type": "word", "position": 0 }
                ]
            })
        } else {
            json!({ "tokens": [] })
        };
        assert_eq!(
            analyze_json(&registry, json!({ "analyzer": analyzer, "text": "" })),
            expected_empty
        );
        assert_eq!(
            analyze_json(&registry, json!({ "analyzer": analyzer, "text": [] })),
            json!({ "tokens": [] })
        );
    }
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("standard".to_owned()),
                ..Default::default()
            })
            .unwrap_err(),
        "text is missing",
    );

    // Unicode NBSP, figure space, narrow NBSP stay inside whitespace tokens; ASCII separators split.
    let nbsp = analyze_json(
        &registry,
        json!({
            "analyzer": "whitespace",
            "text": "foo\u{00A0}bar\u{2007}baz\u{202F}qux\x1Cnext\u{3000}last"
        }),
    );
    assert_eq!(
        nbsp,
        json!({
            "tokens": [
                { "token": "foo\u{00A0}bar\u{2007}baz\u{202F}qux", "start_offset": 0, "end_offset": 15, "type": "word", "position": 0 },
                { "token": "next", "start_offset": 16, "end_offset": 20, "type": "word", "position": 1 },
                { "token": "last", "start_offset": 21, "end_offset": 25, "type": "word", "position": 2 }
            ]
        })
    );

    // Surrogate-pair emoji UTF-16 offsets under standard, whitespace, and keyword.
    let emoji = "🚀 go 👨‍👩‍👧‍👦 ok";
    let emoji_ws = analyze_json(
        &registry,
        json!({ "analyzer": "whitespace", "text": emoji }),
    );
    assert_eq!(
        emoji_ws,
        json!({
            "tokens": [
                { "token": "🚀", "start_offset": 0, "end_offset": 2, "type": "word", "position": 0 },
                { "token": "go", "start_offset": 3, "end_offset": 5, "type": "word", "position": 1 },
                { "token": "👨‍👩‍👧‍👦", "start_offset": 6, "end_offset": 17, "type": "word", "position": 2 },
                { "token": "ok", "start_offset": 18, "end_offset": 20, "type": "word", "position": 3 }
            ]
        })
    );
    let emoji_kw = analyze_json(&registry, json!({ "analyzer": "keyword", "text": emoji }));
    assert_eq!(
        emoji_kw,
        json!({
            "tokens": [
                { "token": emoji, "start_offset": 0, "end_offset": 20, "type": "word", "position": 0 }
            ]
        })
    );

    // Multi-value text array with default position_increment_gap (100) and +1 UTF-16 offset gap.
    let multi = analyze_json(
        &registry,
        json!({ "analyzer": "stop", "text": ["the fox", "a dog"] }),
    );
    assert_eq!(DEFAULT_POSITION_INCREMENT_GAP, 100);
    assert_eq!(
        multi,
        json!({
            "tokens": [
                { "token": "fox", "start_offset": 4, "end_offset": 7, "type": "word", "position": 1 },
                { "token": "dog", "start_offset": 10, "end_offset": 13, "type": "word", "position": 103 }
            ]
        })
    );

    // Trailing stopword in first array element advances position before gap is applied.
    let multi_trailing = analyze_json(
        &registry,
        json!({ "analyzer": "stop", "text": ["fox the", "dog"] }),
    );
    assert_eq!(
        multi_trailing,
        json!({
            "tokens": [
                { "token": "fox", "start_offset": 0, "end_offset": 3, "type": "word", "position": 0 },
                { "token": "dog", "start_offset": 8, "end_offset": 11, "type": "word", "position": 102 }
            ]
        })
    );

    // max_token_length: whitespace and standard chunk oversized tokens identically.
    let ws_chunk = analyze_json(
        &registry,
        json!({
            "tokenizer": { "type": "whitespace", "max_token_length": 4 },
            "text": "abcdefgh ok"
        }),
    );
    assert_eq!(
        ws_chunk,
        json!({
            "tokens": [
                { "token": "abcd", "start_offset": 0, "end_offset": 4, "type": "word", "position": 0 },
                { "token": "efgh", "start_offset": 4, "end_offset": 8, "type": "word", "position": 1 },
                { "token": "ok", "start_offset": 9, "end_offset": 11, "type": "word", "position": 2 }
            ]
        })
    );
    let std_chunk = analyze_json(
        &registry,
        json!({
            "tokenizer": { "type": "standard", "max_token_length": 4 },
            "text": "abcdefgh ok"
        }),
    );
    assert_eq!(
        std_chunk,
        json!({
            "tokens": [
                { "token": "abcd", "start_offset": 0, "end_offset": 4, "type": "<ALPHANUM>", "position": 0 },
                { "token": "efgh", "start_offset": 4, "end_offset": 8, "type": "<ALPHANUM>", "position": 1 },
                { "token": "ok", "start_offset": 9, "end_offset": 11, "type": "<ALPHANUM>", "position": 2 }
            ]
        })
    );

    // Filter-only ad-hoc request defaults tokenizer to keyword.
    let filter_only = analyze_json(
        &registry,
        json!({
            "filter": ["lowercase"],
            "text": "Hello WORLD"
        }),
    );
    assert_eq!(
        filter_only,
        json!({
            "tokens": [
                { "token": "hello world", "start_offset": 0, "end_offset": 11, "type": "word", "position": 0 }
            ]
        })
    );
}

#[test]
fn custom_analyzer_settings_overrides_explain_and_extension_hooks() {
    let mut registry = AnalyzerRegistry::with_builtins();
    let settings = json!({
        "analysis": {
            "char_filter": {
                "amp_cf": {
                    "type": "mapping",
                    "mappings": ["& => and", "ph => f"]
                }
            },
            "tokenizer": {
                "ws_short": {
                    "type": "whitespace",
                    "max_token_length": 6
                }
            },
            "filter": {
                "my_stop": {
                    "type": "stop",
                    "stopwords": ["and", "the"]
                }
            },
            "analyzer": {
                "my_custom": {
                    "type": "custom",
                    "char_filter": ["amp_cf"],
                    "tokenizer": "ws_short",
                    "filter": ["lowercase", "my_stop"],
                    "position_increment_gap": 10
                },
                "std_with_stop": {
                    "type": "standard",
                    "max_token_length": 12,
                    "stopwords": "_english_"
                },
                "default": {
                    "type": "whitespace"
                }
            }
        }
    });
    registry
        .apply_index_settings_json(&settings)
        .expect("apply settings");

    assert_eq!(registry.position_increment_gap("my_custom"), Some(10));

    // Overridden default analyzer is used when request omits analyzer/components.
    let default_resp = analyze_json(&registry, json!({ "text": "Keep Case." }));
    assert_eq!(
        default_resp,
        json!({
            "tokens": [
                { "token": "Keep", "start_offset": 0, "end_offset": 4, "type": "word", "position": 0 },
                { "token": "Case.", "start_offset": 5, "end_offset": 10, "type": "word", "position": 1 }
            ]
        })
    );

    // Parameterized built-in standard override with _english_ stopwords.
    let std_stop = analyze_json(
        &registry,
        json!({ "analyzer": "std_with_stop", "text": "The Quorix Engine" }),
    );
    assert_eq!(
        std_stop,
        json!({
            "tokens": [
                { "token": "quorix", "start_offset": 4, "end_offset": 10, "type": "<ALPHANUM>", "position": 1 },
                { "token": "engine", "start_offset": 11, "end_offset": 17, "type": "<ALPHANUM>", "position": 2 }
            ]
        })
    );

    // Custom analyzer explain: true breakdown with charfilters, tokenizer, and tokenfilters.
    let explained = analyze_json(
        &registry,
        json!({
            "analyzer": "my_custom",
            "text": ["PH & Go", "THE End"],
            "explain": true
        }),
    );
    assert_eq!(explained["detail"]["custom_analyzer"], true);
    assert!(explained["tokens"].is_null());
    assert!(explained["detail"]["analyzer"].is_null());
    assert_eq!(
        explained["detail"]["charfilters"],
        json!([{ "name": "amp_cf", "filtered_text": ["PH and Go", "THE End"] }])
    );
    assert_eq!(explained["detail"]["tokenizer"]["name"], "ws_short");
    assert_eq!(
        explained["detail"]["tokenizer"]["tokens"]
            .as_array()
            .unwrap()
            .len(),
        5
    );
    assert_eq!(explained["detail"]["tokenfilters"][0]["name"], "lowercase");
    assert_eq!(explained["detail"]["tokenfilters"][1]["name"], "my_stop");
    assert_eq!(
        explained["detail"]["tokenfilters"][1]["tokens"],
        json!([
            { "token": "ph", "start_offset": 0, "end_offset": 2, "type": "word", "position": 0, "bytes": "[70 68]", "positionLength": 1, "termFrequency": 1 },
            { "token": "go", "start_offset": 5, "end_offset": 7, "type": "word", "position": 2, "bytes": "[67 6f]", "positionLength": 1, "termFrequency": 1 },
            { "token": "end", "start_offset": 12, "end_offset": 15, "type": "word", "position": 14, "bytes": "[65 6e 64]", "positionLength": 1, "termFrequency": 1 }
        ])
    );

    // Built-in explain: true with attributes filter.
    let builtin_explain = analyze_json(
        &registry,
        json!({
            "analyzer": "simple",
            "text": "Hi!",
            "explain": true,
            "attributes": ["bytes", "keyword"]
        }),
    );
    assert_eq!(
        builtin_explain,
        json!({
            "detail": {
                "custom_analyzer": false,
                "analyzer": {
                    "name": "simple",
                    "tokens": [
                        { "token": "hi", "start_offset": 0, "end_offset": 2, "type": "word", "position": 0, "bytes": "[68 69]" }
                    ]
                }
            }
        })
    );

    // Ad-hoc lowercase tokenizer applies implicit lowercasing inside tokenizer explain stage.
    let lc_explain = analyze_json(
        &registry,
        json!({
            "tokenizer": "lowercase",
            "filter": [{ "type": "stop", "stopwords": ["the"] }],
            "text": "THE Fox",
            "explain": true
        }),
    );
    assert_eq!(lc_explain["detail"]["tokenizer"]["name"], "lowercase");
    assert_eq!(
        lc_explain["detail"]["tokenizer"]["tokens"][0]["token"],
        "the"
    );
    assert_eq!(
        lc_explain["detail"]["tokenizer"]["tokens"][1]["token"],
        "fox"
    );
    assert_eq!(
        lc_explain["detail"]["tokenfilters"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        lc_explain["detail"]["tokenfilters"][0]["tokens"][0]["token"],
        "fox"
    );
    assert_eq!(
        lc_explain["detail"]["tokenfilters"][0]["tokens"][0]["position"],
        1
    );

    // Runtime extension hook simulating Turkish lowercase filter registration.
    struct MockTurkishLowercase;
    impl TokenFilter for MockTurkishLowercase {
        fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
            out.emit_mapped_text(token, |arena| {
                for ch in token.text.chars() {
                    match ch {
                        'İ' => arena.push('i'),
                        'I' => arena.push('ı'),
                        other => {
                            for lower in other.to_lowercase() {
                                arena.push(lower);
                            }
                        }
                    }
                }
            });
        }
    }

    registry.register_token_filter_factory(
        "turkish_lowercase",
        Arc::new(|_params| Ok(Box::new(MockTurkishLowercase))),
    );
    registry.register_analyzer(
        "pre_built",
        Arc::new(
            Analyzer::builder(WhitespaceTokenizer::new())
                .token_filter(LowercaseTokenFilter::new())
                .build(),
        ),
    );
    let tr_settings = IndexAnalysisSettings {
        normalizer: Default::default(),
        char_filter: Default::default(),
        tokenizer: Default::default(),
        filter: [(
            "tr_lc".to_owned(),
            ComponentConfig {
                component_type: "turkish_lowercase".to_owned(),
                params: Default::default(),
            },
        )]
        .into_iter()
        .collect(),
        analyzer: [(
            "tr_custom".to_owned(),
            AnalyzerConfig::Custom(CustomAnalyzerConfig {
                char_filter: Vec::new(),
                tokenizer: "whitespace".to_owned(),
                filter: vec!["tr_lc".to_owned()],
                position_increment_gap: None,
                position_offset_gap: None,
            }),
        )]
        .into_iter()
        .collect(),
    };
    registry.apply_index_settings(&tr_settings).unwrap();
    let tr_resp = analyze_json(
        &registry,
        json!({ "analyzer": "tr_custom", "text": "İSTANBUL ISPARTA" }),
    );
    assert_eq!(
        tr_resp,
        json!({
            "tokens": [
                { "token": "istanbul", "start_offset": 0, "end_offset": 8, "type": "word", "position": 0 },
                { "token": "ısparta", "start_offset": 9, "end_offset": 16, "type": "word", "position": 1 }
            ]
        })
    );
    assert!(registry.contains_analyzer("pre_built"));
}

#[test]
fn invalid_configs_unknown_components_and_conflicts_return_400_envelopes() {
    let mut registry = AnalyzerRegistry::with_builtins();

    // Unknown analyzer.
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("missing_analyzer".to_owned()),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "missing_analyzer",
    );

    // Unknown tokenizer, filter, char_filter.
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::from("missing_tok")),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "missing_tok",
    );
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::from("whitespace")),
                filter: Some(vec![ComponentSpec::from("missing_filter")]),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "missing_filter",
    );
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                char_filter: Some(vec![ComponentSpec::from("missing_cf")]),
                tokenizer: Some(ComponentSpec::from("whitespace")),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "missing_cf",
    );

    // Conflicting analyzer + tokenizer / filter / char_filter.
    assert!(matches!(
        registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("standard".to_owned()),
                tokenizer: Some(ComponentSpec::from("whitespace")),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        QuorixError::ActionRequestValidation { .. }
    ));

    assert!(matches!(
        registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("standard".to_owned()),
                filter: Some(vec![ComponentSpec::from("lowercase")]),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        QuorixError::ActionRequestValidation { .. }
    ));

    assert!(matches!(
        registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("standard".to_owned()),
                char_filter: Some(vec![ComponentSpec::from("mapping")]),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        QuorixError::ActionRequestValidation { .. }
    ));

    // Invalid max_token_length, buffer_size, and stopword sentinel.
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::Inline(
                    json!({ "type": "whitespace", "max_token_length": 0 })
                        .as_object()
                        .unwrap()
                        .clone(),
                )),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "maxTokenLen must be greater than 0",
    );
    assert_illegal_argument_envelope(
        registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::Inline(
                    json!({ "type": "keyword", "buffer_size": 0 })
                        .as_object()
                        .unwrap()
                        .clone(),
                )),
                text: Some(AnalyzeText::from("hi")),
                ..Default::default()
            })
            .unwrap_err(),
        "maxTokenLen must be greater than 0",
    );
    // An unknown `_name_` stop list is taken as a literal word, as in OpenSearch.
    registry
        .apply_index_settings_json(&json!({
            "analyzer": {
                "literal_stop": { "type": "stop", "stopwords": "_unknown_" }
            }
        }))
        .expect("unknown stop list name is a literal word");
    assert_illegal_argument_envelope(
        registry
            .apply_index_settings_json(&json!("not_an_object"))
            .unwrap_err(),
        "JSON object",
    );
    assert_illegal_argument_envelope(registry.resolve("nope").unwrap_err(), "nope");
}
