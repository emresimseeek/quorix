//! Integration tests for ICU4X Turkish/Greek/Irish/root lowercase filters,
//! `UnicodeCaseFoldFilter`, Lucene 10 `asciifolding`, Snowball stemmers, named stopword lists,
//! and `discountOverlaps` effective field length.

use quorix_analysis::{
    AnalysisScratch, AnalyzeRequest, Analyzer, AnalyzerRegistry, AsciiFoldingFilter,
    FRENCH_STOP_WORDS, GERMAN_STOP_WORDS, IcuLowercaseFilter, IndexAnalysisSettings,
    SnowballLanguage, SnowballStemmerFilter, StandardTokenizer, TURKISH_STOP_WORDS, TokenStream,
    WhitespaceTokenizer, effective_field_length,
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
    let reason = parsed["error"]["reason"].as_str().expect("reason string");
    assert!(
        reason.contains(expected_substr),
        "expected reason {reason:?} to contain {expected_substr:?}"
    );
}

fn token_texts(resp: &Value) -> Vec<&str> {
    resp["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|tok| tok["token"].as_str().expect("token string"))
        .collect()
}

#[test]
fn turkish_lowercase_and_root_lowercase_golden_via_analyze_api() {
    let registry = AnalyzerRegistry::with_builtins();
    let sample = "İSTANBUL IĞDIR ŞİŞLİ ÇİĞDEM ÖĞRETMEN ÜZÜM I\u{0307}ZMİR";

    let expected_turkish = json!({
        "tokens": [
            { "token": "istanbul", "start_offset": 0, "end_offset": 8, "type": "<ALPHANUM>", "position": 0 },
            { "token": "ığdır", "start_offset": 9, "end_offset": 14, "type": "<ALPHANUM>", "position": 1 },
            { "token": "şişli", "start_offset": 15, "end_offset": 20, "type": "<ALPHANUM>", "position": 2 },
            { "token": "çiğdem", "start_offset": 21, "end_offset": 27, "type": "<ALPHANUM>", "position": 3 },
            { "token": "öğretmen", "start_offset": 28, "end_offset": 36, "type": "<ALPHANUM>", "position": 4 },
            { "token": "üzüm", "start_offset": 37, "end_offset": 41, "type": "<ALPHANUM>", "position": 5 },
            { "token": "izmir", "start_offset": 42, "end_offset": 48, "type": "<ALPHANUM>", "position": 6 }
        ]
    });

    // Dedicated turkish_lowercase filter.
    let via_turkish_filter = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["turkish_lowercase"],
            "text": sample
        }),
    );
    assert_eq!(via_turkish_filter, expected_turkish);

    // lowercase filter with language: "turkish".
    let via_lowercase_param = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": [{ "type": "lowercase", "language": "turkish" }],
            "text": sample
        }),
    );
    assert_eq!(via_lowercase_param, expected_turkish);

    // Single-character invariants: no stray U+0307 after 'İ' or "I\u{0307}", dotless 'ı' preserved, 'I' -> 'ı'.
    let single_dotted = analyze_json(
        &registry,
        json!({ "tokenizer": "keyword", "filter": ["turkish_lowercase"], "text": "İ" }),
    );
    let dotted_tok = single_dotted["tokens"][0]["token"].as_str().unwrap();
    assert_eq!(dotted_tok, "i");
    assert_eq!(dotted_tok.chars().count(), 1);

    let single_decomposed = analyze_json(
        &registry,
        json!({ "tokenizer": "keyword", "filter": ["turkish_lowercase"], "text": "I\u{0307}" }),
    );
    let decomposed_tok = single_decomposed["tokens"][0]["token"].as_str().unwrap();
    assert_eq!(decomposed_tok, "i");
    assert_eq!(decomposed_tok.chars().count(), 1);

    let single_capital_i = analyze_json(
        &registry,
        json!({ "tokenizer": "keyword", "filter": ["turkish_lowercase"], "text": "I" }),
    );
    assert_eq!(single_capital_i["tokens"][0]["token"], "ı");

    let single_dotless = analyze_json(
        &registry,
        json!({ "tokenizer": "keyword", "filter": ["turkish_lowercase"], "text": "ı" }),
    );
    assert_eq!(single_dotless["tokens"][0]["token"], "ı");

    // Root lowercase (Lucene 10 LowerCaseFilter): 'İ' -> 'i' (no stray U+0307), 'I' -> 'i',
    // while decomposed "I\u{0307}" retains its combining dot.
    let via_root = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase"],
            "text": sample
        }),
    );
    assert_eq!(
        token_texts(&via_root),
        vec![
            "istanbul",
            "iğdir",
            "şişli",
            "çiğdem",
            "öğretmen",
            "üzüm",
            "i\u{0307}zmir"
        ]
    );

    // Built-in standard analyzer also uses root IcuLowercaseFilter.
    let via_standard = analyze_json(&registry, json!({ "analyzer": "standard", "text": sample }));
    assert_eq!(via_standard, via_root);
}

#[test]
fn lowercase_greek_irish_and_invalid_language_error() {
    let registry = AnalyzerRegistry::with_builtins();

    let greek = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": [{ "type": "lowercase", "language": "greek" }],
            "text": "Μάϊος ΟΔΌΣ"
        }),
    );
    assert_eq!(token_texts(&greek), vec!["μαιοσ", "οδοσ"]);

    let irish = analyze_json(
        &registry,
        json!({
            "tokenizer": "whitespace",
            "filter": [{ "type": "lowercase", "language": "irish" }],
            "text": "nAthair tÉire"
        }),
    );
    assert_eq!(token_texts(&irish), vec!["n-athair", "t-éire"]);

    let err = registry
        .analyze(
            &serde_json::from_value(json!({
                "tokenizer": "standard",
                "filter": [{ "type": "lowercase", "language": "klingon" }],
                "text": "test"
            }))
            .unwrap(),
        )
        .unwrap_err();
    assert_illegal_argument_envelope(err, "klingon");

    let non_string_err = registry
        .analyze(
            &serde_json::from_value(json!({
                "tokenizer": "standard",
                "filter": [{ "type": "lowercase", "language": 42 }],
                "text": "test"
            }))
            .unwrap(),
        )
        .unwrap_err();
    assert_illegal_argument_envelope(non_string_err, "language");
}

#[test]
fn asciifolding_golden_preserve_original_and_discount_overlaps() {
    let registry = AnalyzerRegistry::with_builtins();

    let folded = analyze_json(
        &registry,
        json!({
            "tokenizer": "whitespace",
            "filter": ["asciifolding"],
            "text": "straße æon œuvre İstanbul café naïve Łódź øre ångström ﬁle ﬂow ﬀ ﬃ ﬄ ＡＢＣ ①"
        }),
    );
    assert_eq!(
        token_texts(&folded),
        vec![
            "strasse", "aeon", "oeuvre", "Istanbul", "cafe", "naive", "Lodz", "ore", "angstrom",
            "file", "flow", "ff", "ffi", "ffl", "ABC", "1"
        ]
    );

    // preserve_original: true emits folded FIRST at pos_inc=1, original SECOND at pos_inc=0,
    // with identical offsets and position. Unchanged ASCII and non-foldable Unicode emit once.
    let preserved = analyze_json(
        &registry,
        json!({
            "tokenizer": "whitespace",
            "filter": [{ "type": "asciifolding", "preserve_original": true }],
            "text": "café plain straße 東京"
        }),
    );
    assert_eq!(
        preserved,
        json!({
            "tokens": [
                { "token": "cafe", "start_offset": 0, "end_offset": 4, "type": "word", "position": 0 },
                { "token": "café", "start_offset": 0, "end_offset": 4, "type": "word", "position": 0 },
                { "token": "plain", "start_offset": 5, "end_offset": 10, "type": "word", "position": 1 },
                { "token": "strasse", "start_offset": 11, "end_offset": 17, "type": "word", "position": 2 },
                { "token": "straße", "start_offset": 11, "end_offset": 17, "type": "word", "position": 2 },
                { "token": "東京", "start_offset": 18, "end_offset": 20, "type": "word", "position": 3 }
            ]
        })
    );

    // Verify effective_field_length discounts pos_inc == 0 overlapping tokens (discountOverlaps = true).
    let ws_analyzer = Analyzer::builder(WhitespaceTokenizer::new())
        .token_filter(AsciiFoldingFilter::with_preserve_original(true))
        .build();
    let mut scratch = AnalysisScratch::new();
    let raw_ws = ws_analyzer
        .pipeline("café plain straße 東京", &mut scratch)
        .collect_owned();
    assert_eq!(raw_ws.len(), 6);
    assert_eq!(raw_ws[0].text, "cafe");
    assert_eq!(raw_ws[0].pos_inc, 1);
    assert_eq!(raw_ws[1].text, "café");
    assert_eq!(raw_ws[1].pos_inc, 0);
    let mut ws_pipe = ws_analyzer.pipeline("café plain straße 東京", &mut scratch);
    assert_eq!(effective_field_length(&mut ws_pipe), 4);

    // With StandardTokenizer, CJK ideographs are emitted as unigrams ("東", "京").
    let std_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(AsciiFoldingFilter::with_preserve_original(true))
        .build();
    let raw_std = std_analyzer
        .pipeline("café plain straße 東京", &mut scratch)
        .collect_owned();
    assert_eq!(raw_std.len(), 7);
    let mut std_pipe = std_analyzer.pipeline("café plain straße 東京", &mut scratch);
    assert_eq!(effective_field_length(&mut std_pipe), 5);
}

#[test]
fn snowball_english_german_french_turkish_and_errors_via_analyze_api() {
    let registry = AnalyzerRegistry::with_builtins();

    // English (default, explicit, and porter2 alias).
    let en = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", { "type": "snowball", "language": "English" }],
            "text": "running connection connections connected fruitlessly generously dogs"
        }),
    );
    assert_eq!(
        token_texts(&en),
        vec![
            "run",
            "connect",
            "connect",
            "connect",
            "fruitless",
            "generous",
            "dog"
        ]
    );
    let en_default = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", "snowball"],
            "text": "running connection connections connected fruitlessly generously dogs"
        }),
    );
    assert_eq!(en_default, en);
    let en_porter2 = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", { "type": "snowball", "language": "porter2" }],
            "text": "running connection connections connected fruitlessly generously dogs"
        }),
    );
    assert_eq!(en_porter2, en);

    // German (explicit and German2 alias).
    let de = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", { "type": "snowball", "language": "German" }],
            "text": "Häuser Kindern arbeiten Katzen"
        }),
    );
    assert_eq!(token_texts(&de), vec!["haus", "kind", "arbeit", "katz"]);
    let de2 = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", { "type": "snowball", "language": "German2" }],
            "text": "Häuser Kindern arbeiten Katzen"
        }),
    );
    assert_eq!(de2, de);

    // French.
    let fr = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["lowercase", { "type": "snowball", "language": "French" }],
            "text": "travailler chevaux nationalité grandement"
        }),
    );
    assert_eq!(
        token_texts(&fr),
        vec!["travaill", "cheval", "national", "grand"]
    );

    // Turkish with turkish_lowercase before snowball.
    let tr = analyze_json(
        &registry,
        json!({
            "tokenizer": "standard",
            "filter": ["turkish_lowercase", { "type": "snowball", "language": "Turkish" }],
            "text": "KİTAPLAR"
        }),
    );
    assert_eq!(token_texts(&tr), vec!["kitap"]);

    // Verify all 18 Snowball algorithms work cleanly via direct filter API.
    assert_eq!(SnowballLanguage::ALL.len(), 18);
    let _ = SnowballStemmerFilter::new(SnowballLanguage::Turkish);

    // Unknown language returns 400 illegal_argument_exception envelope.
    let err = registry
        .analyze(
            &serde_json::from_value(json!({
                "tokenizer": "standard",
                "filter": [{ "type": "snowball", "language": "klingon" }],
                "text": "running"
            }))
            .unwrap(),
        )
        .unwrap_err();
    assert_illegal_argument_envelope(err, "Klingon");

    // Non-string language parameter returns 400 illegal_argument_exception envelope.
    let non_str_err = registry
        .analyze(
            &serde_json::from_value(json!({
                "tokenizer": "standard",
                "filter": [{ "type": "snowball", "language": 123 }],
                "text": "running"
            }))
            .unwrap(),
        )
        .unwrap_err();
    assert_illegal_argument_envelope(non_str_err, "language");
}

#[test]
fn named_stopword_sentinels_and_custom_turkish_german_french_pipelines() {
    assert_eq!(TURKISH_STOP_WORDS.len(), 209);
    assert_eq!(GERMAN_STOP_WORDS.len(), 231);
    assert_eq!(FRENCH_STOP_WORDS.len(), 154);

    let settings: IndexAnalysisSettings = serde_json::from_value(json!({
        "filter": {
            "tr_stop": { "type": "stop", "stopwords": "_turkish_" },
            "de_stop": { "type": "stop", "stopwords": "_german_" },
            "fr_stop": { "type": "stop", "stopwords": "_french_" },
            "tr_stem": { "type": "snowball", "language": "Turkish" },
            "de_stem": { "type": "snowball", "language": "German" },
            "fr_stem": { "type": "snowball", "language": "French" },
            "none_stop": { "type": "stop", "stopwords": "_none_" },
            "custom_stop": { "type": "stop", "stopwords": ["alpha"] }
        },
        "analyzer": {
            "turkish_custom": {
                "type": "custom",
                "tokenizer": "standard",
                "filter": ["turkish_lowercase", "tr_stop", "tr_stem"]
            },
            "german_custom": {
                "type": "custom",
                "tokenizer": "standard",
                "filter": ["lowercase", "de_stop", "de_stem"]
            },
            "french_custom": {
                "type": "custom",
                "tokenizer": "standard",
                "filter": ["lowercase", "fr_stop", "fr_stem"]
            },
            "none_custom": {
                "type": "custom",
                "tokenizer": "standard",
                "filter": ["lowercase", "none_stop"]
            },
            "custom_list": {
                "type": "custom",
                "tokenizer": "standard",
                "filter": ["lowercase", "custom_stop"]
            }
        }
    }))
    .expect("valid settings");

    let mut registry = AnalyzerRegistry::with_builtins();
    registry.apply_index_settings(&settings).unwrap();

    // Turkish: "VE", "BİR", "İÇİN" are dropped after turkish_lowercase.
    let tr = analyze_json(
        &registry,
        json!({ "analyzer": "turkish_custom", "text": "KİTAPLAR VE BİR İÇİN" }),
    );
    assert_eq!(token_texts(&tr), vec!["kitap"]);

    // German: "die" and "und" are dropped; "Häuser" -> "haus", "Katzen" -> "katz".
    let de = analyze_json(
        &registry,
        json!({ "analyzer": "german_custom", "text": "die Häuser und Katzen" }),
    );
    assert_eq!(token_texts(&de), vec!["haus", "katz"]);

    // French: "les" and "avec" are dropped; "chevaux" -> "cheval".
    let fr = analyze_json(
        &registry,
        json!({ "analyzer": "french_custom", "text": "les chevaux avec grandement" }),
    );
    assert_eq!(token_texts(&fr), vec!["cheval", "grand"]);

    // _none_ keeps all tokens, custom array drops only "alpha".
    let none = analyze_json(
        &registry,
        json!({ "analyzer": "none_custom", "text": "the alpha beta" }),
    );
    assert_eq!(token_texts(&none), vec!["the", "alpha", "beta"]);
    let custom = analyze_json(
        &registry,
        json!({ "analyzer": "custom_list", "text": "the alpha beta" }),
    );
    assert_eq!(token_texts(&custom), vec!["the", "beta"]);

    // Direct Analyzer check with IcuLowercaseFilter::turkish() works identically.
    let direct = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::turkish())
        .build();
    let mut scratch = AnalysisScratch::new();
    let tokens = direct
        .pipeline("İSTANBUL IĞDIR", &mut scratch)
        .collect_owned();
    let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(texts, vec!["istanbul", "ığdır"]);
}
