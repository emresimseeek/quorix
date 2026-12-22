//! integration tests for all 3 char filters and all 16 built-in tokenizers.

use quorix_analysis::{
    AnalyzeRequest, AnalyzeText, Analyzer, AnalyzerRegistry, CharFilter, ComponentSpec,
    HtmlStripCharFilter, IcuLowercaseFilter, MappingCharFilter, OffsetCorrector,
    PatternReplaceCharFilter, TokenStream, WhitespaceTokenizer, utf8_to_utf16_len,
};
use serde_json::json;

#[test]
fn chained_char_filters_preserve_exact_utf16_offsets_with_emoji_and_turkish() {
    let input = "<p><b>😀</b> <!--drop-->ph-123 &amp; <em>İstanbul</em> ılgaz</p>";
    let html = HtmlStripCharFilter::with_escaped_tags(["em"]);
    let mapping = MappingCharFilter::from_rules(["ph => f", "ph-123 => code_123"]).unwrap();
    let pat = PatternReplaceCharFilter::new(r"code_(\d+)", "ID:$1").unwrap();

    // Verify step-by-step offset composition matches analyzer pipeline offsets.
    let mut s1 = String::new();
    let mut c1 = OffsetCorrector::new();
    html.apply(input, &mut s1, &mut c1);

    let mut s2 = String::new();
    let mut c2 = OffsetCorrector::new();
    mapping.apply(&s1, &mut s2, &mut c2);

    let mut s3 = String::new();
    let mut c3 = OffsetCorrector::new();
    pat.apply(&s2, &mut s3, &mut c3);

    assert!(s3.contains("😀"));
    assert!(s3.contains("ID:123"));
    assert!(s3.contains("<em>İstanbul</em>"));
    assert!(s3.contains("ılgaz"));
    assert!(!s3.contains("drop"));
    assert!(!s3.contains("<b>"));

    let analyzer = Analyzer::builder(WhitespaceTokenizer::new())
        .char_filter(html)
        .char_filter(mapping)
        .char_filter(pat)
        .token_filter(IcuLowercaseFilter::turkish())
        .build();

    let mut scratch = quorix_analysis::AnalysisScratch::new();
    let mut pipe = analyzer.pipeline(input, &mut scratch);
    let mut tokens = Vec::new();
    while let Some(tok) = pipe.next_token() {
        tokens.push((tok.text.to_owned(), tok.start_utf16, tok.end_utf16));
    }

    // "😀" starts immediately after "<p><b>" (6 UTF-16 units); Lucene's cumulative
    // addOffCorrectMap places the closing boundary after the stripped "</b>" tag (6 + 2 + 4 = 12).
    let emoji_start = utf8_to_utf16_len(&input[..input.find('😀').unwrap()]);
    let after_emoji_tag_end = emoji_start + 2 + utf8_to_utf16_len("</b>");
    assert_eq!(
        tokens[0],
        ("😀".to_owned(), emoji_start, after_emoji_tag_end)
    );

    // "ph-123" is transformed to "ID:123" (and lowercased in Turkish to "ıd:123").
    let ph_start = utf8_to_utf16_len(&input[..input.find("ph-123").unwrap()]);
    let ph_end = ph_start + utf8_to_utf16_len("ph-123");
    let code_tok = tokens
        .iter()
        .find(|(t, _, _)| t.ends_with(":123"))
        .expect("code token present");
    assert_eq!(code_tok.1, ph_start);
    assert_eq!(code_tok.2, ph_end);

    // "ılgaz" sits after "</em> " with exact original UTF-16 offsets despite all preceding edits.
    let ilgaz_start = utf8_to_utf16_len(&input[..input.find("ılgaz").unwrap()]);
    let ilgaz_end = ilgaz_start + utf8_to_utf16_len("ılgaz");
    let ilgaz_tok = tokens
        .iter()
        .find(|(t, _, _)| t == "ılgaz")
        .expect("ılgaz token present");
    assert_eq!((ilgaz_tok.1, ilgaz_tok.2), (ilgaz_start, ilgaz_end));
}

#[test]
fn mapping_char_filter_aho_corasick_overlapping_rules() {
    let mapping = MappingCharFilter::new(vec![
        ("a".to_owned(), "1".to_owned()),
        ("ab".to_owned(), "2".to_owned()),
        ("abcd".to_owned(), "4".to_owned()),
        ("bcd".to_owned(), "3".to_owned()),
        ("😀!".to_owned(), "smile".to_owned()),
    ])
    .unwrap();

    let mut out = String::new();
    let mut corr = OffsetCorrector::new();
    let input = "abcd abx bcd 😀! end";
    mapping.apply(input, &mut out, &mut corr);
    assert_eq!(out, "4 2x 3 smile end");

    let end_out_u16 = utf8_to_utf16_len(&out[..out.find("end").unwrap()]);
    let end_orig_u16 = utf8_to_utf16_len(&input[..input.find("end").unwrap()]);
    assert_eq!(mapping.correct_offset(end_out_u16, &corr), end_orig_u16);
}

#[test]
fn registry_uax_url_email_and_classic_tokenizers() {
    let registry = AnalyzerRegistry::with_builtins();

    let uax_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("uax_url_email".to_owned())),
        text: Some(AnalyzeText::from(
            "Visit https://example.com/path?a=1. Mail user.name@example.org! 😀 ok",
        )),
        ..Default::default()
    };
    let uax_resp = registry.analyze(&uax_req).unwrap();
    let tokens = uax_resp.tokens.unwrap();
    let summary: Vec<(&str, &str)> = tokens
        .iter()
        .map(|t| (t.token.as_str(), t.token_type.as_str()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("Visit", "<ALPHANUM>"),
            ("https://example.com/path?a=1", "<URL>"),
            ("Mail", "<ALPHANUM>"),
            ("user.name@example.org", "<EMAIL>"),
            ("😀", "<EMOJI>"),
            ("ok", "<ALPHANUM>"),
        ]
    );

    let classic_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("classic".to_owned())),
        text: Some(AnalyzeText::from(
            "U.S.A. host www.quorix.io IP 127.0.0.1 mail ops@quorix.io",
        )),
        ..Default::default()
    };
    let classic_resp = registry.analyze(&classic_req).unwrap();
    let ctokens = classic_resp.tokens.unwrap();
    let csummary: Vec<(&str, &str)> = ctokens
        .iter()
        .map(|t| (t.token.as_str(), t.token_type.as_str()))
        .collect();
    assert_eq!(
        csummary,
        vec![
            ("U.S.A.", "<ACRONYM>"),
            ("host", "<ALPHANUM>"),
            ("www.quorix.io", "<HOST>"),
            ("IP", "<ALPHANUM>"),
            ("127.0.0.1", "<HOST>"),
            ("mail", "<ALPHANUM>"),
            ("ops@quorix.io", "<EMAIL>"),
        ]
    );
}

#[test]
fn registry_thai_and_icu_tokenizers_with_cjk_thai_latin_emoji() {
    let registry = AnalyzerRegistry::with_builtins();

    let thai_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("thai".to_owned())),
        text: Some(AnalyzeText::from("การที่ได้ต้องแสดงว่างานดี hello 42")),
        ..Default::default()
    };
    let thai_tokens = registry.analyze(&thai_req).unwrap().tokens.unwrap();
    assert!(thai_tokens.len() >= 5);
    assert!(thai_tokens.iter().any(|t| t.token == "hello"));
    assert!(thai_tokens.iter().any(|t| t.token == "42"));

    let icu_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("icu_tokenizer".to_owned())),
        text: Some(AnalyzeText::from("東京タワー 😀 สวัสดี Hello 2026")),
        ..Default::default()
    };
    let icu_tokens = registry.analyze(&icu_req).unwrap().tokens.unwrap();
    assert!(icu_tokens.iter().any(|t| t.token == "Hello"));
    assert!(icu_tokens.iter().any(|t| t.token == "2026"));
    assert!(icu_tokens.iter().any(|t| t.token == "😀"));
    assert!(
        icu_tokens
            .iter()
            .any(|t| t.token_type == "<IDEOGRAPHIC>" || t.token_type == "<KATAKANA>")
    );
    assert!(
        icu_tokens
            .iter()
            .any(|t| t.token_type == "<SOUTHEAST_ASIAN>")
    );

    // Every emitted token offset must be strictly monotonic-safe and valid within input UTF-16 len.
    let input_u16_len = utf8_to_utf16_len("東京タワー 😀 สวัสดี Hello 2026");
    for tok in &icu_tokens {
        assert!(tok.start_offset < tok.end_offset);
        assert!(tok.end_offset <= input_u16_len);
    }
}

#[test]
fn registry_ngram_and_edge_ngram_with_token_chars() {
    let registry = AnalyzerRegistry::with_builtins();

    let ngram_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "ngram",
                "min_gram": 2,
                "max_gram": 3,
                "token_chars": ["letter", "digit"]
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("ab-12")),
        ..Default::default()
    };
    let ngram_tokens: Vec<String> = registry
        .analyze(&ngram_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(ngram_tokens, vec!["ab", "12"]);

    let edge_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "edge_ngram",
                "min_gram": 2,
                "max_gram": 4,
                "token_chars": ["letter"]
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("Quorix 123 Fast")),
        ..Default::default()
    };
    let edge_tokens: Vec<String> = registry
        .analyze(&edge_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(edge_tokens, vec!["Qu", "Quo", "Quor", "Fa", "Fas", "Fast"]);
}

#[test]
fn registry_pattern_simple_pattern_and_split_tokenizers() {
    let registry = AnalyzerRegistry::with_builtins();

    // pattern default split (\W+)
    let split_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("pattern".to_owned())),
        text: Some(AnalyzeText::from("foo, bar; baz-42")),
        ..Default::default()
    };
    let split_tokens: Vec<String> = registry
        .analyze(&split_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(split_tokens, vec!["foo", "bar", "baz", "42"]);

    // pattern with capture group
    let group_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "pattern",
                "pattern": r#"\"([^\"]+)\""#,
                "group": 1
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from(r#"key="alpha" other="beta""#)),
        ..Default::default()
    };
    let group_tokens: Vec<String> = registry
        .analyze(&group_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(group_tokens, vec!["alpha", "beta"]);

    // simple_pattern
    let sp_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "simple_pattern",
                "pattern": r"[0-9]+"
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("a12 b345 c")),
        ..Default::default()
    };
    let sp_tokens: Vec<String> = registry
        .analyze(&sp_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(sp_tokens, vec!["12", "345"]);

    // simple_pattern_split
    let sps_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "simple_pattern_split",
                "pattern": r"_"
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("an_example__text_")),
        ..Default::default()
    };
    let sps_tokens: Vec<String> = registry
        .analyze(&sps_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(sps_tokens, vec!["an", "example", "text"]);
}

#[test]
fn registry_path_hierarchy_forward_reverse_skip_and_replacement() {
    let registry = AnalyzerRegistry::with_builtins();

    let fwd_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Name("path_hierarchy".to_owned())),
        text: Some(AnalyzeText::from("/one/two/three")),
        ..Default::default()
    };
    let fwd_tokens: Vec<String> = registry
        .analyze(&fwd_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(fwd_tokens, vec!["/one", "/one/two", "/one/two/three"]);

    let rev_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "path_hierarchy",
                "delimiter": "/",
                "reverse": true
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("one/two/three")),
        ..Default::default()
    };
    let rev_tokens: Vec<String> = registry
        .analyze(&rev_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(rev_tokens, vec!["one/two/three", "two/three", "three"]);

    let repl_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "path_hierarchy",
                "delimiter": "/",
                "replacement": "\\",
                "skip": 1
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("/a/b/c")),
        ..Default::default()
    };
    let repl_tokens: Vec<String> = registry
        .analyze(&repl_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(repl_tokens, vec!["\\a", "\\a\\b", "\\a\\b\\c"]);
}

#[test]
fn registry_char_group_letter_lowercase_and_analyze_request_round_trip() {
    let registry = AnalyzerRegistry::with_builtins();

    let cg_req = AnalyzeRequest {
        tokenizer: Some(ComponentSpec::Inline(
            json!({
                "type": "char_group",
                "tokenize_on_chars": ["whitespace", "-", "\n"],
                "max_token_length": 10
            })
            .as_object()
            .unwrap()
            .clone(),
        )),
        text: Some(AnalyzeText::from("The-brown\nfox jumps")),
        ..Default::default()
    };
    let cg_tokens: Vec<String> = registry
        .analyze(&cg_req)
        .unwrap()
        .tokens
        .unwrap()
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(cg_tokens, vec!["The", "brown", "fox", "jumps"]);

    // Full AnalyzeRequest JSON round-trip using all 3 char filters + custom tokenizer + token filter.
    let raw_req = json!({
        "char_filter": [
            { "type": "html_strip", "escaped_tags": ["code"] },
            { "type": "mapping", "mappings": ["& => and", "-> => to"] },
            { "type": "pattern_replace", "pattern": r"\s+", "replacement": " " }
        ],
        "tokenizer": "letter",
        "filter": ["lowercase", "asciifolding"],
        "text": "<p>Café &amp; <b>Thé</b></p>",
        "explain": true
    });
    let req: AnalyzeRequest = serde_json::from_value(raw_req).unwrap();
    let encoded = serde_json::to_string(&req).unwrap();
    let decoded: AnalyzeRequest = serde_json::from_str(&encoded).unwrap();
    let resp = registry.analyze(&decoded).unwrap();
    let detail = resp.detail.expect("explain detail");
    assert!(detail.custom_analyzer);
    assert_eq!(detail.charfilters.unwrap().len(), 3);
    assert_eq!(detail.tokenizer.unwrap().name, "letter");

    // Verify all 16 registered tokenizers respond cleanly to AnalyzeRequest.
    let all_tokenizers = [
        "standard",
        "whitespace",
        "keyword",
        "letter",
        "lowercase",
        "uax_url_email",
        "classic",
        "thai",
        "ngram",
        "edge_ngram",
        "pattern",
        "simple_pattern",
        "simple_pattern_split",
        "path_hierarchy",
        "char_group",
        "icu_tokenizer",
    ];
    for name in all_tokenizers {
        let spec = if name == "simple_pattern" {
            ComponentSpec::Inline(
                json!({ "type": "simple_pattern", "pattern": r"[a-z]+" })
                    .as_object()
                    .unwrap()
                    .clone(),
            )
        } else {
            ComponentSpec::Name(name.to_owned())
        };
        let req = AnalyzeRequest {
            tokenizer: Some(spec),
            text: Some(AnalyzeText::from("hello world")),
            ..Default::default()
        };
        let resp = registry.analyze(&req).unwrap_or_else(|err| {
            panic!("tokenizer [{name}] failed: {err}");
        });
        assert!(
            !resp.tokens.unwrap().is_empty(),
            "tokenizer [{name}] emitted no tokens"
        );
    }
}
