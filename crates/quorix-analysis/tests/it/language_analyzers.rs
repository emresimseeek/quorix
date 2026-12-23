//! Integration tests language analyzers:
//! - All 8 OpenSearch 3.10.1 built-in analyzers (`standard`, `simple`, `whitespace`, `stop`,
//!   `keyword`, `pattern`, `fingerprint`, and language analyzers)
//! - All 35 built-in language analyzers on native-language sentences
//! - All 35 `_<lang>_` stopword presets + `_none_` + `_cjk_` + safe `stopwords_path` errors
//! - Configurable JSON overrides (`stopwords`, `stem_exclusion`, `pattern`, `fingerprint`).

use quorix_analysis::{
    AnalyzeRequest, AnalyzerRegistry, BUILTIN_LANGUAGE_ANALYZERS, StopWordsConfig,
    resolve_stop_words,
};
use serde_json::{Value, json};

fn tokens(registry: &AnalyzerRegistry, req_json: Value) -> Vec<String> {
    let req: AnalyzeRequest = serde_json::from_value(req_json).expect("valid AnalyzeRequest");
    let resp = registry.analyze(&req).expect("analyze succeeds");
    resp.tokens
        .unwrap_or_default()
        .into_iter()
        .map(|t| t.token)
        .collect()
}

#[test]
fn all_8_builtin_analyzers_including_pattern_and_fingerprint() {
    let registry = AnalyzerRegistry::with_builtins();

    // standard, simple, whitespace, stop, keyword
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "standard", "text": "The Quick Fox" })
        ),
        vec!["the", "quick", "fox"]
    );
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "simple", "text": "The 2 Quick!" })
        ),
        vec!["the", "quick"]
    );
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "whitespace", "text": "The 2 Quick!" })
        ),
        vec!["The", "2", "Quick!"]
    );
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "stop", "text": "The Quick and Fox" })
        ),
        vec!["quick", "fox"]
    );
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "keyword", "text": "The Quick Fox" })
        ),
        vec!["The Quick Fox"]
    );

    // pattern (default \W+ and lowercase: true)
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "pattern", "text": "The 2 QUICK Brown-Foxes!" })
        ),
        vec!["the", "2", "quick", "brown", "foxes"]
    );

    // fingerprint (standard -> lowercase -> asciifolding -> deduplicate & sort -> join with " ")
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "fingerprint", "text": "Yes yes, Café à la café!" })
        ),
        vec!["a cafe la yes"]
    );
    assert_eq!(
        tokens(&registry, json!({ "analyzer": "fingerprint", "text": "" })),
        Vec::<String>::new()
    );
}

#[test]
fn all_35_language_analyzers_are_registered_and_handle_native_text() {
    let registry = AnalyzerRegistry::with_builtins();
    assert_eq!(BUILTIN_LANGUAGE_ANALYZERS.len(), 35);

    for &lang in BUILTIN_LANGUAGE_ANALYZERS {
        assert!(
            registry.contains_analyzer(lang),
            "missing built-in language analyzer [{lang}]"
        );
    }

    // Core high-signal language chains
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "turkish", "text": "İstanbul'da kitaplar ve defterler" })
        ),
        vec!["istanbul", "kitap", "defter"]
    );

    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "english", "text": "The cats' running quickly" })
        ),
        vec!["cat", "run", "quickli"]
    );

    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "french", "text": "l'avion vole dans les nuages" })
        ),
        vec!["avion", "vole", "nuag"]
    );

    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "german", "text": "Die großen Häuser und Katzen" })
        ),
        vec!["gross", "haus", "katz"]
    );

    // Arabic: alef/teh marbuta/diacritics/digits normalized + stopword removed + stemmer
    let ar = tokens(
        &registry,
        json!({ "analyzer": "arabic", "text": "في المدرسةُ العربية ١٢٣" }),
    );
    assert!(ar.contains(&"123".to_owned()), "arabic digits: {ar:?}");
    assert!(!ar.contains(&"في".to_owned()), "arabic stopword: {ar:?}");
    assert!(!ar.is_empty());

    // Persian: ZWNJ (\u200C) split + Persian char normalization + stopword removal
    let fa = tokens(
        &registry,
        json!({ "analyzer": "persian", "text": "کتاب‌های و می‌روم ۱۲۳" }),
    );
    assert!(fa.contains(&"123".to_owned()), "persian digits: {fa:?}");
    assert!(!fa.contains(&"و".to_owned()), "persian stopword: {fa:?}");
    assert!(
        fa.iter().all(|t| !t.contains('\u{200C}')),
        "persian ZWNJ must be split: {fa:?}"
    );

    // CJK: fullwidth normalization + overlapping bigrams
    let cjk = tokens(&registry, json!({ "analyzer": "cjk", "text": "東京都" }));
    assert_eq!(cjk, vec!["東京", "京都"]);

    // Thai: dictionary segmentation + digit folding + stopword removal
    let th = tokens(
        &registry,
        json!({ "analyzer": "thai", "text": "ภาษาไทยและ ๑๒๓" }),
    );
    assert!(th.contains(&"123".to_owned()), "thai digits: {th:?}");
    assert!(!th.contains(&"และ".to_owned()), "thai stopword: {th:?}");

    // Greek: final sigma ς -> σ + diacritic stripping + stopword removal + stemmer
    let el = tokens(
        &registry,
        json!({ "analyzer": "greek", "text": "Ο Μάϊος και η Αθήνα" }),
    );
    assert!(!el.contains(&"ο".to_owned()), "greek stopword: {el:?}");
    assert!(!el.contains(&"και".to_owned()), "greek stopword: {el:?}");
    assert!(!el.is_empty());

    // Irish: the prefix `n` is lowered away with its hyphen-less form (as OpenSearch does)
    let ga = tokens(
        &registry,
        json!({ "analyzer": "irish", "text": "nAthair agus d'éire" }),
    );
    assert_eq!(ga, vec!["athair", "éire"], "irish eclipsis: {ga:?}");
    assert!(!ga.contains(&"agus".to_owned()), "irish stopword: {ga:?}");

    // Catalan & Italian elision
    let ca = tokens(
        &registry,
        json!({ "analyzer": "catalan", "text": "l'home i les cases" }),
    );
    assert!(!ca.contains(&"i".to_owned()), "catalan stopword: {ca:?}");
    assert!(ca.iter().any(|t| t.starts_with("hom")), "catalan: {ca:?}");

    let it = tokens(
        &registry,
        json!({ "analyzer": "italian", "text": "l'amico e della casa" }),
    );
    assert!(it.iter().any(|t| t.starts_with("amic")), "italian: {it:?}");
    assert!(
        !it.contains(&"della".to_owned()),
        "italian stopword: {it:?}"
    );

    // Dutch default stemmer_override (`fiets` stays `fiets`)
    let nl = tokens(
        &registry,
        json!({ "analyzer": "dutch", "text": "de fiets en de huizen" }),
    );
    assert!(nl.contains(&"fiets".to_owned()), "dutch override: {nl:?}");
    assert!(!nl.contains(&"de".to_owned()), "dutch stopword: {nl:?}");

    // Hindi: Devanagari digits + indic/hindi normalization + stopword removal
    let hi = tokens(
        &registry,
        json!({ "analyzer": "hindi", "text": "हिंदी भाषा और १२३" }),
    );
    assert!(hi.contains(&"123".to_owned()), "hindi digits: {hi:?}");
    assert!(!hi.contains(&"और".to_owned()), "hindi stopword: {hi:?}");

    // Smoke-test all remaining language analyzers on native-language samples
    let samples: &[(&str, &str)] = &[
        ("armenian", "Սա հայերեն տեքստ է և գրքեր"),
        ("basque", "Hau euskara testua da eta liburuak"),
        ("bengali", "এটি বাংলা ভাষা এবং ১২৩"),
        ("brazilian", "O gato corre para a casa"),
        ("bulgarian", "Това е български текст и книги"),
        ("czech", "Toto je český text a knihy"),
        ("danish", "Det er en dansk tekst og bøger"),
        ("estonian", "See on eesti keel ja raamatud"),
        ("finnish", "Tämä on suomen kieli ja kirjat"),
        ("galician", "Este é un texto en galego"),
        ("hungarian", "Ez egy magyar szöveg és könyvek"),
        ("indonesian", "Ini adalah bahasa Indonesia dan buku"),
        ("latvian", "Šis ir latviešu teksts un grāmatas"),
        ("lithuanian", "Tai yra lietuvių tekstas ir knygos"),
        ("norwegian", "Dette er en norsk tekst og bøker"),
        ("portuguese", "Os gatos correm para as casas"),
        ("romanian", "Acesta este un text în română"),
        ("russian", "Это русский текст и большие дома"),
        ("sorani", "ئەمە دەقی کوردیە و کتێبەکان"),
        ("spanish", "Los gatos corren por las casas"),
        ("swedish", "Detta är en svensk text och böcker"),
    ];
    for &(lang, sample) in samples {
        let out = tokens(&registry, json!({ "analyzer": lang, "text": sample }));
        assert!(
            !out.is_empty(),
            "language analyzer [{lang}] produced no tokens for {sample:?}"
        );
    }
}

#[test]
fn all_35_stopword_presets_and_safe_stopwords_path() {
    for &lang in BUILTIN_LANGUAGE_ANALYZERS {
        let preset = format!("_{lang}_");
        let words = resolve_stop_words(&StopWordsConfig::Named(preset.clone()))
            .unwrap_or_else(|e| panic!("preset {preset} failed: {e}"));
        assert!(
            !words.is_empty(),
            "stopword preset {preset} must not be empty"
        );
    }
    assert!(
        resolve_stop_words(&StopWordsConfig::Named("_none_".to_owned()))
            .unwrap()
            .is_empty()
    );

    let mut registry = AnalyzerRegistry::with_builtins();
    // Stop filter accepts any _<lang>_ preset
    assert_eq!(
        tokens(
            &registry,
            json!({
                "tokenizer": "standard",
                "filter": [{ "type": "stop", "stopwords": "_spanish_" }],
                "text": "la casa y el perro"
            })
        ),
        vec!["casa", "perro"]
    );

    // Safe stopwords_path error handling
    let err_missing = registry
        .apply_index_settings_json(&json!({
            "analyzer": {
                "bad_path": { "type": "english", "stopwords_path": "does_not_exist.txt" }
            }
        }))
        .unwrap_err();
    assert_eq!(err_missing.status_code(), 400);

    let err_traversal = registry
        .apply_index_settings_json(&json!({
            "analyzer": {
                "bad_trav": { "type": "english", "stopwords_path": "../secret.txt" }
            }
        }))
        .unwrap_err();
    assert_eq!(err_traversal.status_code(), 400);

    let err_abs = registry
        .apply_index_settings_json(&json!({
            "analyzer": {
                "bad_abs": { "type": "english", "stopwords_path": "/etc/passwd" }
            }
        }))
        .unwrap_err();
    assert_eq!(err_abs.status_code(), 400);
}

#[test]
fn configurable_builtin_analyzer_overrides_in_json() {
    let mut registry = AnalyzerRegistry::with_builtins();
    registry
        .apply_index_settings_json(&json!({
            "analysis": {
                "analyzer": {
                    "tr_override": {
                        "type": "turkish",
                        "stopwords": "_none_",
                        "stem_exclusion": ["kitaplar"]
                    },
                    "en_custom_stop": {
                        "type": "english",
                        "stopwords": ["quick"]
                    },
                    "pat_custom": {
                        "type": "pattern",
                        "pattern": ",",
                        "lowercase": false,
                        "stopwords": ["STOP"]
                    },
                    "fp_custom": {
                        "type": "fingerprint",
                        "separator": "|",
                        "max_output_size": 10,
                        "stopwords": ["the"]
                    }
                }
            }
        }))
        .expect("apply overrides");

    // Turkish override keeps "ve" (stopwords: _none_) and protects "kitaplar" from stemming
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "tr_override", "text": "kitaplar ve defterler" })
        ),
        vec!["kitaplar", "ve", "defter"]
    );

    // English override removes custom stopword "quick" but keeps "the"
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "en_custom_stop", "text": "the quick cats" })
        ),
        vec!["the", "cat"]
    );

    // Pattern override preserves case and splits on comma
    assert_eq!(
        tokens(
            &registry,
            json!({ "analyzer": "pat_custom", "text": "Alpha,STOP,Beta" })
        ),
        vec!["Alpha", "Beta"]
    );

    // Fingerprint override uses "|" separator, removes "the", and caps output at 10 chars
    let fp = tokens(
        &registry,
        json!({ "analyzer": "fp_custom", "text": "the zeta alpha beta" }),
    );
    // `zeta|alpha|beta` is longer than 10, and OpenSearch then emits no token at all
    assert!(fp.is_empty(), "fingerprint over the size limit: {fp:?}");
}
