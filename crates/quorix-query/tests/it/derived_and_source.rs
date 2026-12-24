//! Unit & integration tests for lazy read-only `params._source` hydration (fail-closed FLS +
//! masking), mutable `ctx._source` + `ctx.op`, and `DerivedFieldEvaluator`.

use quorix_common::{FieldMaskingRule, FlsPolicy, MaskingAlgorithm, SecurityContext};
use quorix_index::{DerivedFieldSpec, DerivedFieldType, parse_derived_mappings_from_body};
use quorix_painless::{ScriptArena, ScriptContext};
use quorix_query::{
    CompiledSearchScript, CompiledSourceMutator, CtxOp, DerivedFieldEvaluator, ExistsQuery,
    MASKED_FALLBACK_VALUE, MatchQuery, PrefixQuery, Query, REDACTED_VALUE, RangeBound, RangeQuery,
    RangeValue, ScriptParam, ScriptSpec, ScriptValue, SourceMutationInput, TermQuery, TermValue,
    TermsQuery, emitted_values_match_query, hydrate_json_bytes_to_arena, script_references_source,
};

#[test]
fn script_references_source_ignores_comments_and_plain_strings() {
    assert!(!script_references_source("doc['price'].value * 2"));
    assert!(!script_references_source(
        "params.factor + 1 // _source ignored"
    ));
    assert!(!script_references_source(
        "/* params._source */ doc['a'].value"
    ));
    assert!(!script_references_source("'not a _source lookup'"));

    assert!(script_references_source("params._source.title"));
    assert!(script_references_source("params['_source'].price"));
    assert!(script_references_source("params[\"_source\"].tag"));
    assert!(script_references_source("ctx._source.count += 1"));
}

#[test]
fn lazy_source_hydration_skips_decoding_when_script_omits_source() {
    let spec = ScriptSpec::painless("params.inc * 2").with_param("inc", ScriptParam::Int(21));
    let mut script = CompiledSearchScript::compile(&spec, ScriptContext::Field).unwrap();
    assert!(!script.references_source());

    // Passing deliberately invalid JSON proves _source is never decoded lazily.
    let val = script
        .eval_on_provider_with_source(
            None,
            Some(&SecurityContext::unrestricted()),
            0.0,
            &[],
            None,
            Some(b"{not valid json!!!"),
            None,
        )
        .unwrap();
    assert_eq!(val, ScriptValue::Int(42));
}

#[test]
fn lazy_source_hydration_enforces_fls_and_masking_fail_closed() {
    let raw = br#"{
        "public": "hello",
        "secret": "top-secret-ssn",
        "email": "alice@example.com",
        "nested": {
            "allowed": "ok",
            "hidden": "nope"
        },
        "phone": "555-1234"
    }"#;

    let sec = SecurityContext::unrestricted()
        .with_fls(FlsPolicy::Include(vec![
            "public".to_owned(),
            "email".to_owned(),
            "phone".to_owned(),
            "nested.allowed".to_owned(),
        ]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
        .with_masking_rule(FieldMaskingRule::new("phone", MaskingAlgorithm::Sha256Hash));

    let mut arena = ScriptArena::new(4).unwrap();
    let dv = hydrate_json_bytes_to_arena(raw, &mut arena, Some(&sec), None).unwrap();
    let sv = ScriptValue::from_def_value(dv, &arena);

    let ScriptValue::Object(map) = sv else {
        panic!("expected object");
    };
    assert_eq!(
        map.get("public"),
        Some(&ScriptValue::String("hello".to_owned()))
    );
    assert!(!map.contains_key("secret"));
    assert_eq!(
        map.get("email"),
        Some(&ScriptValue::String(REDACTED_VALUE.to_owned()))
    );
    assert_eq!(
        map.get("phone"),
        Some(&ScriptValue::String(MASKED_FALLBACK_VALUE.to_owned()))
    );
    let Some(ScriptValue::Object(nested)) = map.get("nested") else {
        panic!("expected nested object");
    };
    assert_eq!(
        nested.get("allowed"),
        Some(&ScriptValue::String("ok".to_owned()))
    );
    assert!(!nested.contains_key("hidden"));
}

#[test]
fn script_reads_fls_scoped_params_source() {
    let raw = br#"{"title":"rust","secret":"classified"}"#;
    let sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));

    let spec = ScriptSpec::painless(
        "params._source.containsKey('secret') ? 'LEAK' : params._source.title",
    );
    let mut script = CompiledSearchScript::compile(&spec, ScriptContext::Field).unwrap();
    assert!(script.references_source());

    let val = script
        .eval_on_provider_with_source(None, Some(&sec), 0.0, &[], None, Some(raw), None)
        .unwrap();
    assert_eq!(val, ScriptValue::String("rust".to_owned()));
}

#[test]
fn mutable_ctx_source_supports_index_noop_delete_and_detects_no_change() {
    let raw = br#"{"count":10,"title":"widget"}"#;

    // 1. Mutating count.
    let inc_spec = ScriptSpec::painless("ctx._source.count += params.inc")
        .with_param("inc", ScriptParam::Int(5));
    let mut inc = CompiledSourceMutator::compile_update(&inc_spec).unwrap();
    let out = inc
        .apply(&SourceMutationInput {
            source_json: raw,
            id: "1",
            index: "items",
            now_millis: 1_700_000_000_000,
        })
        .unwrap();
    assert_eq!(out.op, CtxOp::Index);
    assert!(out.mutated);
    let updated = std::str::from_utf8(out.updated_source.as_deref().unwrap()).unwrap();
    assert!(updated.contains("\"count\":15"));

    // 2. Unchanged ctx._source -> mutated == false, updated_source == None.
    let untouched_spec = ScriptSpec::painless("def x = ctx._source.count + 1;");
    let mut untouched = CompiledSourceMutator::compile_update(&untouched_spec).unwrap();
    let out = untouched
        .apply(&SourceMutationInput {
            source_json: raw,
            id: "1",
            index: "items",
            now_millis: 0,
        })
        .unwrap();
    assert_eq!(out.op, CtxOp::Index);
    assert!(!out.mutated);
    assert!(out.updated_source.is_none());

    // 3. Explicit ctx.op = 'noop'.
    let noop_spec = ScriptSpec::painless("ctx.op = 'noop'");
    let mut noop = CompiledSourceMutator::compile_update(&noop_spec).unwrap();
    let out = noop
        .apply(&SourceMutationInput {
            source_json: raw,
            id: "1",
            index: "items",
            now_millis: 0,
        })
        .unwrap();
    assert_eq!(out.op, CtxOp::Noop);
    assert!(!out.mutated);
    assert!(out.updated_source.is_none());

    // 4. Explicit ctx.op = 'delete'.
    let del_spec = ScriptSpec::painless("ctx.op = 'delete'");
    let mut del = CompiledSourceMutator::compile_update(&del_spec).unwrap();
    let out = del
        .apply(&SourceMutationInput {
            source_json: raw,
            id: "1",
            index: "items",
            now_millis: 0,
        })
        .unwrap();
    assert_eq!(out.op, CtxOp::Delete);
    assert!(!out.mutated);
    assert!(out.updated_source.is_none());
}

#[test]
fn derived_mapping_parser_and_evaluator_emit_and_match_queries() {
    let body = br#"{
        "mappings": {
            "derived": {
                "price_tier": {
                    "type": "keyword",
                    "prefilter_field": "category",
                    "script": {
                        "source": "emit(params._source.price >= 100 ? 'premium' : 'budget')"
                    }
                },
                "doubled": {
                    "type": "long",
                    "ignore_malformed": true,
                    "script": {
                        "source": "emit(params._source.price * 2)"
                    }
                }
            }
        }
    }"#;

    let defs = parse_derived_mappings_from_body(body).unwrap();
    assert_eq!(defs.len(), 2);
    let tier_spec = defs["price_tier"].clone();
    assert_eq!(tier_spec.field_type, DerivedFieldType::Keyword);
    assert_eq!(tier_spec.prefilter_field.as_deref(), Some("category"));

    let mut eval = DerivedFieldEvaluator::compile("price_tier", tier_spec).unwrap();
    let emitted = eval
        .emit_values(
            None,
            &SecurityContext::unrestricted(),
            Some(br#"{"price":150}"#),
            None,
        )
        .unwrap();
    assert_eq!(emitted, vec![ScriptValue::String("premium".to_owned())]);

    assert!(emitted_values_match_query(
        &emitted,
        &Query::Term(TermQuery {
            doc_freq: None,
            field: "price_tier".to_owned(),
            value: TermValue::String("premium".to_owned()),
            boost: 1.0,
        })
    ));
    assert!(emitted_values_match_query(
        &emitted,
        &Query::Terms(TermsQuery {
            field: "price_tier".to_owned(),
            values: vec![
                TermValue::String("vip".to_owned()),
                TermValue::String("premium".to_owned()),
            ],
            boost: 1.0,
        })
    ));
    assert!(emitted_values_match_query(
        &emitted,
        &Query::Prefix(PrefixQuery {
            rewrite: quorix_query::RewriteMode::ConstantScore,
            field: "price_tier".to_owned(),
            value: "prem".to_owned(),
            boost: 1.0,
        })
    ));
    assert!(emitted_values_match_query(
        &emitted,
        &Query::Exists(ExistsQuery {
            field: "price_tier".to_owned(),
            boost: 1.0,
            is_leaf: false,
        })
    ));
    assert!(emitted_values_match_query(
        &emitted,
        &Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: "price_tier".to_owned(),
            query: "PREMIUM".to_owned(),
            operator: quorix_query::MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: quorix_query::ZeroTermsQuery::None,
            boost: 1.0,
            auto_generate_synonyms_phrase_query: true,
        })
    ));

    // Range matching on numeric derived field.
    let num_spec = DerivedFieldSpec::new(DerivedFieldType::Long, "emit(params._source.price * 2)");
    let mut num_eval = DerivedFieldEvaluator::compile("doubled", num_spec).unwrap();
    let num_emitted = num_eval
        .emit_values(
            None,
            &SecurityContext::unrestricted(),
            Some(br#"{"price":25}"#),
            None,
        )
        .unwrap();
    assert_eq!(num_emitted, vec![ScriptValue::Int(50)]);
    assert!(emitted_values_match_query(
        &num_emitted,
        &Query::Range(RangeQuery {
            relation: quorix_query::RangeRelation::Intersects,
            field: "doubled".to_owned(),
            lower: RangeBound::Included(RangeValue::Int(40)),
            upper: RangeBound::Included(RangeValue::Int(60)),
            boost: 1.0,
        })
    ));
    assert!(!emitted_values_match_query(
        &num_emitted,
        &Query::Range(RangeQuery {
            relation: quorix_query::RangeRelation::Intersects,
            field: "doubled".to_owned(),
            lower: RangeBound::Excluded(RangeValue::Int(50)),
            upper: RangeBound::Unbounded,
            boost: 1.0,
        })
    ));
}

#[test]
fn values_that_contain_themselves_are_an_error_and_no_endless_walk() {
    let raw = br#"{"n":1}"#;
    for source in [
        "ctx._source.ctx = ctx",
        "def l = []; l.add(l); ctx._source.l = l",
        "def l = []; for (int i = 0; i < 5000; i++) { def o = []; o.add(l); l = o } ctx._source.l = l",
        "def l = []; for (int i = 0; i < 60; i++) { def o = []; o.add(l); o.add(l); l = o } ctx._source.l = l",
        "def l = []; l.add(l); ctx._source.s = l.toString()",
        "def l = []; l.add(l); l.add(l); def m = []; m.add(m); m.add(m); ctx._source.s = '' + l + (l == m)",
    ] {
        let mut mutator =
            CompiledSourceMutator::compile_update(&ScriptSpec::painless(source)).expect(source);
        let result = mutator.apply(&SourceMutationInput {
            source_json: raw,
            id: "1",
            index: "items",
            now_millis: 0,
        });
        assert!(result.is_err(), "{source}");
    }

    let mut value = CompiledSearchScript::compile(
        &ScriptSpec::painless("def x = [:]; def y = [:]; x.a = y; y.a = x; return x"),
        ScriptContext::Field,
    )
    .expect("compile");
    let err = value
        .eval_on_provider(None, None, 0.0, &[], None)
        .expect_err("contains itself");
    assert!(
        err.to_string()
            .contains("Iterable object is self-referencing itself"),
        "{err}"
    );
}
