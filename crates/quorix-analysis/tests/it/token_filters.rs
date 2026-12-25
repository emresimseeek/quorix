//! Comprehensive integration tests for all 38+ OpenSearch 3.10.1 token filters.

use quorix_analysis::{
    AnalyzeRequest, AnalyzeText, AnalyzerRegistry, ComponentSpec, PhoneticEncoder, PhoneticFilter,
};
use serde_json::json;

fn analyze_with_filter(text: &str, tokenizer: &str, filter_spec: serde_json::Value) -> Vec<String> {
    let reg = AnalyzerRegistry::with_builtins();
    let params = filter_spec.as_object().unwrap().clone();
    let req = AnalyzeRequest {
        analyzer: None,
        field: None,
        normalizer: None,
        text: Some(AnalyzeText::Single(text.to_owned())),
        char_filter: None,
        tokenizer: Some(ComponentSpec::Name(tokenizer.to_owned())),
        filter: Some(vec![ComponentSpec::Inline(params)]),
        explain: None,
        attributes: None,
    };
    reg.analyze(&req)
        .expect("analyze succeeds")
        .tokens
        .expect("tokens present")
        .into_iter()
        .map(|t| t.token)
        .collect()
}

fn analyze_with_filters(
    text: &str,
    tokenizer: &str,
    filters: Vec<serde_json::Value>,
) -> quorix_analysis::AnalyzeResponse {
    let reg = AnalyzerRegistry::with_builtins();
    let specs = filters
        .into_iter()
        .map(|v| ComponentSpec::Inline(v.as_object().unwrap().clone()))
        .collect();
    let req = AnalyzeRequest {
        analyzer: None,
        field: None,
        normalizer: None,
        text: Some(AnalyzeText::Single(text.to_owned())),
        char_filter: None,
        tokenizer: Some(ComponentSpec::Name(tokenizer.to_owned())),
        filter: Some(specs),
        explain: None,
        attributes: None,
    };
    reg.analyze(&req).expect("analyze succeeds")
}

#[test]
fn synonym_and_synonym_graph_with_flatten_graph_round_trip() {
    let resp = analyze_with_filters(
        "ny city",
        "whitespace",
        vec![json!({
            "type": "synonym_graph",
            "synonyms": ["ny, new york"],
            "expand": true,
            "updateable": true
        })],
    );
    let toks = resp.tokens.unwrap();
    // The order and types are those of OpenSearch: the synonym parts come first and the
    // original keeps its type and spans both positions.
    assert_eq!(toks[0].token, "new");
    assert_eq!(toks[0].position, 0);
    assert_eq!(toks[0].position_length, None);
    assert_eq!(toks[0].token_type, "SYNONYM");
    assert_eq!(toks[1].token, "ny");
    assert_eq!(toks[1].position, 0);
    assert_eq!(toks[1].position_length, Some(2));
    assert_eq!(toks[1].token_type, "word");
    assert_eq!(toks[2].token, "york");
    assert_eq!(toks[2].position, 1);
    assert_eq!(toks[2].position_length, None);
    assert_eq!(toks[3].token, "city");
    assert_eq!(toks[3].position, 2);

    // Flat synonym filter
    let flat_syn = analyze_with_filter(
        "fast car",
        "whitespace",
        json!({
            "type": "synonym",
            "synonyms": ["fast => quick, speedy"]
        }),
    );
    assert_eq!(flat_syn, vec!["quick", "speedy", "car"]);

    // WordNet format + lenient
    let wn = analyze_with_filter(
        "quick fox",
        "whitespace",
        json!({
            "type": "synonym",
            "format": "wordnet",
            "lenient": true,
            "synonyms": [
                "s(100000001,1,'quick',a,1,0).",
                "s(100000001,2,'rapid',a,1,0).",
                "malformed line ignored"
            ]
        }),
    );
    assert!(wn.contains(&"quick".to_owned()));
    assert!(wn.contains(&"rapid".to_owned()));

    // flatten_graph keeps a span that really covers two positions (as OpenSearch does)
    let flattened = analyze_with_filters(
        "ny city",
        "whitespace",
        vec![
            json!({ "type": "synonym_graph", "synonyms": ["ny, new york"] }),
            json!({ "type": "flatten_graph" }),
        ],
    )
    .tokens
    .unwrap();
    let shape: Vec<_> = flattened
        .iter()
        .map(|t| (t.token.as_str(), t.position, t.position_length))
        .collect();
    assert_eq!(
        shape,
        [
            ("new", 0, None),
            ("ny", 0, Some(2)),
            ("york", 1, None),
            ("city", 2, None)
        ]
    );
}

#[test]
fn word_delimiter_and_word_delimiter_graph() {
    let flat = analyze_with_filter(
        "PowerShot's j2se wi-fi-4000",
        "whitespace",
        json!({
            "type": "word_delimiter",
            "catenate_words": true,
            "stem_english_possessive": true,
            "preserve_original": false
        }),
    );
    assert!(flat.contains(&"Power".to_owned()));
    assert!(flat.contains(&"Shot".to_owned()));
    assert!(flat.contains(&"j".to_owned()));
    assert!(flat.contains(&"2".to_owned()));
    assert!(flat.contains(&"se".to_owned()));
    assert!(flat.contains(&"wifi".to_owned()));

    let graph = analyze_with_filters(
        "PowerShot",
        "whitespace",
        vec![json!({
            "type": "word_delimiter_graph",
            "preserve_original": true
        })],
    )
    .tokens
    .unwrap();
    assert_eq!(graph[0].token, "PowerShot");
    assert_eq!(graph[0].position_length, Some(2));
    assert_eq!(graph[1].token, "Power");
    assert_eq!(graph[1].position, 0);
    assert_eq!(graph[2].token, "Shot");
    assert_eq!(graph[2].position, 1);

    // protected_words exempts matching terms
    let protected = analyze_with_filter(
        "Wi-Fi PowerShot",
        "whitespace",
        json!({
            "type": "word_delimiter",
            "protected_words": ["Wi-Fi"]
        }),
    );
    assert_eq!(protected, vec!["Wi-Fi", "Power", "Shot"]);
}

#[test]
fn stemmers_and_keyword_repeat_remove_duplicates_pipeline() {
    let porter = analyze_with_filter(
        "running connected caresses",
        "whitespace",
        json!({ "type": "porter_stem" }),
    );
    assert_eq!(porter, vec!["run", "connect", "caress"]);

    let kstem = analyze_with_filter(
        "jumping news children",
        "whitespace",
        json!({ "type": "kstem" }),
    );
    assert_eq!(kstem, vec!["jump", "news", "children"]);

    for lang in [
        "english",
        "light_english",
        "minimal_english",
        "possessive_english",
        "porter2",
        "turkish",
        "german",
        "german2",
        "light_german",
        "minimal_german",
        "french",
        "light_french",
        "minimal_french",
        "spanish",
        "light_spanish",
        "italian",
        "light_italian",
        "portuguese",
        "light_portuguese",
        "minimal_portuguese",
        "dutch",
        "russian",
        "light_russian",
        "arabic",
        "swedish",
        "light_swedish",
        "norwegian",
        "light_norwegian",
        "danish",
        "finnish",
        "light_finnish",
        "hungarian",
        "light_hungarian",
        "romanian",
        "greek",
        "indonesian",
    ] {
        let out = analyze_with_filter(
            "testing",
            "whitespace",
            json!({ "type": "stemmer", "language": lang }),
        );
        assert_eq!(out.len(), 1, "stemmer language {lang} failed");
    }

    // stemmer_override marks keyword so downstream stemmer leaves it intact
    let overridden = analyze_with_filters(
        "running jumping",
        "whitespace",
        vec![
            json!({ "type": "stemmer_override", "rules": ["running => run_special"] }),
            json!({ "type": "stemmer", "language": "english" }),
        ],
    )
    .tokens
    .unwrap();
    assert_eq!(overridden[0].token, "run_special");
    assert_eq!(overridden[1].token, "jump");

    // keyword_repeat + porter_stem + remove_duplicates
    let kr = analyze_with_filters(
        "running dog",
        "whitespace",
        vec![
            json!({ "type": "keyword_repeat" }),
            json!({ "type": "porter_stem" }),
            json!({ "type": "remove_duplicates" }),
        ],
    )
    .tokens
    .unwrap();
    assert_eq!(kr[0].token, "running");
    assert_eq!(kr[0].position, 0);
    assert_eq!(kr[1].token, "run");
    assert_eq!(kr[1].position, 0);
    assert_eq!(kr[2].token, "dog");
    assert_eq!(kr[2].position, 1);
}

#[test]
fn structural_and_utility_filters_all_work() {
    assert_eq!(
        analyze_with_filter(
            "abc",
            "whitespace",
            json!({ "type": "ngram", "min_gram": 2, "max_gram": 2 })
        ),
        vec!["ab", "bc"]
    );
    assert_eq!(
        analyze_with_filter(
            "hello",
            "whitespace",
            json!({ "type": "edge_ngram", "min_gram": 2, "max_gram": 3, "side": "back" })
        ),
        vec!["lo", "llo"]
    );
    assert_eq!(
        analyze_with_filter(
            "quick brown fox",
            "whitespace",
            json!({ "type": "shingle", "output_unigrams": false })
        ),
        vec!["quick brown", "brown fox"]
    );
    assert_eq!(
        analyze_with_filter(
            "abcdefghijklmnop",
            "whitespace",
            json!({ "type": "truncate", "length": 10 })
        ),
        vec!["abcdefghij"]
    );
    assert_eq!(
        analyze_with_filter(
            "a bb ccc dddd",
            "whitespace",
            json!({ "type": "length", "min": 2, "max": 3 })
        ),
        vec!["bb", "ccc"]
    );
    assert_eq!(
        analyze_with_filter(
            "one two three four",
            "whitespace",
            json!({ "type": "limit", "max_token_count": 2 })
        ),
        vec!["one", "two"]
    );
    assert_eq!(
        analyze_with_filter(
            "the quick the fox",
            "whitespace",
            json!({ "type": "unique" })
        ),
        vec!["the", "quick", "fox"]
    );
    assert_eq!(
        analyze_with_filter("hello", "whitespace", json!({ "type": "reverse" })),
        vec!["olleh"]
    );
    assert_eq!(
        analyze_with_filter("  hi  ", "keyword", json!({ "type": "trim" })),
        vec!["hi"]
    );
    assert_eq!(
        analyze_with_filter(
            "l'avion d'or",
            "whitespace",
            json!({ "type": "elision", "articles": ["l", "d"] })
        ),
        vec!["avion", "or"]
    );
    assert_eq!(
        analyze_with_filter("İstanbul'a", "whitespace", json!({ "type": "apostrophe" })),
        vec!["İstanbul"]
    );
    assert_eq!(
        analyze_with_filter("ＡＢＣ１２３", "whitespace", json!({ "type": "cjk_width" })),
        vec!["ABC123"]
    );
    assert_eq!(
        analyze_with_filter("東京都", "standard", json!({ "type": "cjk_bigram" })),
        vec!["東京", "京都"]
    );
    assert_eq!(
        analyze_with_filter("٠١٢٣", "whitespace", json!({ "type": "decimal_digit" })),
        vec!["0123"]
    );
    assert_eq!(
        analyze_with_filter(
            "the quick dog",
            "whitespace",
            json!({ "type": "keep", "keep_words": ["quick", "fox"] })
        ),
        vec!["quick"]
    );
    assert_eq!(
        analyze_with_filter(
            "abc 123 def",
            "standard",
            json!({ "type": "keep_types", "types": ["<NUM>"], "mode": "exclude" })
        ),
        vec!["abc", "def"]
    );
    let km = analyze_with_filters(
        "running jumping",
        "whitespace",
        vec![
            json!({ "type": "keyword_marker", "keywords": ["running"] }),
            json!({ "type": "porter_stem" }),
        ],
    )
    .tokens
    .unwrap();
    assert_eq!(km[0].token, "running");
    assert_eq!(km[1].token, "jump");

    let pc = analyze_with_filter(
        "foo-bar@baz",
        "whitespace",
        json!({
            "type": "pattern_capture",
            "patterns": ["(\\w+)-(\\w+)@(\\w+)"],
            "preserve_original": false
        }),
    );
    assert_eq!(pc, vec!["foo", "bar", "baz"]);

    let pr = analyze_with_filter(
        "foo123bar456",
        "whitespace",
        json!({
            "type": "pattern_replace",
            "pattern": "\\d+",
            "replacement": "-"
        }),
    );
    assert_eq!(pr, vec!["foo-bar-"]);
}

#[test]
fn phonetic_all_12_encoders_and_predicate_token_filter() {
    for encoder in [
        "metaphone",
        "double_metaphone",
        "soundex",
        "refined_soundex",
        "caverphone1",
        "caverphone2",
        "cologne",
        "nysiis",
        "koelnerphonetik",
        "haasephonetik",
        "beider_morse",
        "daitch_mokotoff",
    ] {
        let out = analyze_with_filter(
            "Smith",
            "whitespace",
            json!({ "type": "phonetic", "encoder": encoder, "replace": true }),
        );
        assert_eq!(out.len(), 1, "encoder {encoder} failed");
        assert!(!out[0].is_empty(), "encoder {encoder} produced empty code");
    }

    let pf = PhoneticFilter::new(PhoneticEncoder::Soundex, true, 4);
    assert_eq!(pf.encode("Robert"), pf.encode("Rupert"));

    let pred = analyze_with_filter(
        "a bb ccc dddd",
        "whitespace",
        json!({
            "type": "predicate_token_filter",
            "script": "term.length >= 2 && !term.starts_with(\"d\")"
        }),
    );
    assert_eq!(pred, vec!["bb", "ccc"]);
}

#[test]
fn icu_normalizer_folding_and_transform() {
    assert_eq!(
        analyze_with_filter(
            "e\u{0301}",
            "keyword",
            json!({ "type": "icu_normalizer", "name": "nfc" })
        ),
        vec!["é"]
    );
    assert_eq!(
        analyze_with_filter(
            "ﬁ",
            "keyword",
            json!({ "type": "icu_normalizer", "name": "nfkc_cf" })
        ),
        vec!["fi"]
    );
    assert_eq!(
        analyze_with_filter("CAFÉ naïve", "whitespace", json!({ "type": "icu_folding" })),
        vec!["cafe", "naive"]
    );
    assert_eq!(
        analyze_with_filter(
            "カタカナ",
            "keyword",
            json!({ "type": "icu_transform", "id": "Katakana-Hiragana" })
        ),
        vec!["かたかな"]
    );
    assert_eq!(
        analyze_with_filter(
            "かたかな",
            "keyword",
            json!({ "type": "icu_transform", "id": "Katakana-Hiragana", "dir": "reverse" })
        ),
        vec!["カタカナ"]
    );
    assert_eq!(
        analyze_with_filter(
            "éàü",
            "keyword",
            json!({ "type": "icu_transform", "id": "NFD; [:Nonspacing Mark:] Remove; NFC" })
        ),
        vec!["eau"]
    );
}
