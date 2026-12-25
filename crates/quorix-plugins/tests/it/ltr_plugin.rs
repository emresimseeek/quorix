//! Integration tests for the pure-Rust Learning to Rank (LTR) plugin:
//! all 47 REST routes, numerical parity (`< 1e-6`) for Linear / XGBoost JSON / LightGBM /
//! RankLib XML models, two-phase `sltr` rescore + `ltr_log`, compiled feature-set caching,
//! official LTR lifecycle scenarios, and RBAC enforcement.

#![deny(unsafe_code)]
#![cfg(feature = "plugin-ltr")]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::SecurityContext;
use quorix_plugins::ltr::parse_json;
use quorix_plugins::{
    FeatureDef, FeatureSetDef, LTR_API_OPERATIONS, LtrEngine, LtrHit, LtrJson, LtrLogSpec,
    LtrModel, LtrPluginRouter, ModelType, OFFICIAL_PLUGIN_COUNT, PluginRegistry, PluginRequest,
    PluginResponse, RescoreRequest, RescoreScoreMode, SltrQuery, TemplateLanguage,
    execute_sltr_rescore,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn dispatch(
    registry: &PluginRegistry,
    sec: &SecurityContext,
    method: &str,
    path: &str,
    body: &str,
) -> PluginResponse {
    block_on(registry.dispatch(
        PluginRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            body: body.as_bytes().to_vec(),
            ..PluginRequest::default()
        },
        sec,
    ))
    .unwrap_or_else(|| panic!("no route matched {method} {path}"))
    .unwrap_or_else(|e| panic!("dispatch error on {method} {path}: {e}"))
}

fn materialize_path(template: &str) -> String {
    template
        .replace("{store}", "demo_store")
        .replace("{id}", "item1")
        .replace("{name}", "set1")
        .replace("{query}", "title")
        .replace("{node_id}", "node-1")
        .replace("{stat}", "caches")
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff < 1e-6,
        "{label}: expected {expected:.12}, got {actual:.12} (diff={diff:.3e})"
    );
}

#[test]
fn all_47_ltr_routes_registered_and_dispatch_without_501() {
    assert_eq!(LTR_API_OPERATIONS.len(), 47);

    // Ensure every (method, path) entry is unique.
    let unique: BTreeSet<(&str, &str)> = LTR_API_OPERATIONS.iter().copied().collect();
    assert_eq!(unique.len(), 47, "duplicate routes in LTR_API_OPERATIONS");

    let registry = PluginRegistry::with_compiled_plugins();
    if cfg!(feature = "all-plugins") {
        assert_eq!(registry.plugin_count(), OFFICIAL_PLUGIN_COUNT);
    }
    let sec = SecurityContext::unrestricted();

    // Every single one of the 47 routes must match LtrPluginRouter and never return 501.
    for &(method, path_template) in LTR_API_OPERATIONS {
        let path = materialize_path(path_template);
        let resp = dispatch(&registry, &sec, method, &path, "{}");
        assert_ne!(
            resp.status, 501,
            "route {method} {path_template} ({path}) returned 501 scaffold"
        );
    }
}

#[test]
fn model_parity_linear_exact() {
    let def =
        r#"{"bias": 0.25, "weights": {"bm25_title": 1.5, "bm25_body": 0.4, "freshness": -0.2}}"#;
    let model = LtrModel::parse(ModelType::Linear, def, &[]).expect("parse linear");

    let mut f = BTreeMap::new();
    f.insert("bm25_title".to_owned(), 2.0);
    f.insert("bm25_body".to_owned(), 5.0);
    // freshness intentionally missing -> defaults to 0.0
    assert_close(
        model.evaluate(&f),
        0.25 + 1.5 * 2.0 + 0.4 * 5.0,
        "linear missing",
    );

    f.insert("freshness".to_owned(), 3.5);
    assert_close(
        model.evaluate(&f),
        0.25 + 1.5 * 2.0 + 0.4 * 5.0 - 0.2 * 3.5,
        "linear full",
    );
}

#[test]
fn model_parity_xgboost_json_missing_and_logistic() {
    let def = r#"{
        "base_score": 0.5,
        "objective": "binary:logistic",
        "trees": [
            {
                "nodeid": 0,
                "split": "f_bm25",
                "split_condition": 2.5,
                "yes": 1,
                "no": 2,
                "missing": 2,
                "children": [
                    { "nodeid": 1, "leaf": -0.8 },
                    { "nodeid": 2, "leaf": 0.9 }
                ]
            },
            {
                "nodeid": 0,
                "split": "f_ctr",
                "split_condition": 0.1,
                "yes": 1,
                "no": 2,
                "missing": 1,
                "children": [
                    { "nodeid": 1, "leaf": 0.25 },
                    {
                        "nodeid": 2,
                        "split": "f_bm25",
                        "split_condition": 4.0,
                        "yes": 3,
                        "no": 4,
                        "missing": 3,
                        "children": [
                            { "nodeid": 3, "leaf": 0.3 },
                            { "nodeid": 4, "leaf": 1.1 }
                        ]
                    }
                ]
            }
        ]
    }"#;
    let model = LtrModel::parse(ModelType::XgboostJson, def, &[]).expect("parse xgboost");

    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());

    // Case 1: f_bm25=1.2 (<2.5 -> -0.8), f_ctr=0.25 (>=0.1, f_bm25<4.0 -> 0.3)
    let mut f1 = BTreeMap::new();
    f1.insert("f_bm25".to_owned(), 1.2);
    f1.insert("f_ctr".to_owned(), 0.25);
    assert_close(model.evaluate(&f1), sigmoid(0.5 - 0.8 + 0.3), "xgb case1");

    // Case 2: both missing -> tree1 missing=2 (0.9), tree2 missing=1 (0.25)
    let f2 = BTreeMap::new();
    assert_close(
        model.evaluate(&f2),
        sigmoid(0.5 + 0.9 + 0.25),
        "xgb missing branches",
    );

    // Case 3: f_bm25=5.0 (>=2.5 -> 0.9), f_ctr=0.5 (>=0.1, f_bm25>=4.0 -> 1.1)
    let mut f3 = BTreeMap::new();
    f3.insert("f_bm25".to_owned(), 5.0);
    f3.insert("f_ctr".to_owned(), 0.5);
    assert_close(
        model.evaluate(&f3),
        sigmoid(0.5 + 0.9 + 1.1),
        "xgb deep branch",
    );
}

#[test]
fn model_parity_lightgbm_json_and_text() {
    let fnames = vec!["bm25".to_owned(), "ctr".to_owned()];

    // JSON format with shrinkage and default_left
    let json_def = r#"{
        "feature_names": ["bm25", "ctr"],
        "base_score": 0.1,
        "tree_info": [
            {
                "shrinkage": 0.5,
                "tree_structure": {
                    "split_feature": 0,
                    "threshold": 2.0,
                    "decision_type": "<=",
                    "default_left": true,
                    "left_child": { "leaf_value": -1.0 },
                    "right_child": { "leaf_value": 3.0 }
                }
            },
            {
                "shrinkage": 1.0,
                "tree_structure": {
                    "split_feature": "ctr",
                    "threshold": 0.2,
                    "decision_type": "<",
                    "default_left": false,
                    "left_child": { "leaf_value": 0.4 },
                    "right_child": { "leaf_value": 1.2 }
                }
            }
        ]
    }"#;
    let json_model =
        LtrModel::parse(ModelType::LightGbm, json_def, &fnames).expect("parse lgbm json");

    let mut f = BTreeMap::new();
    f.insert("bm25".to_owned(), 2.0); // <= 2.0 -> left (-1.0 * 0.5 = -0.5)
    f.insert("ctr".to_owned(), 0.2); // not < 0.2 -> right (1.2)
    assert_close(
        json_model.evaluate(&f),
        0.1 - 0.5 + 1.2,
        "lgbm json boundary",
    );

    // Missing: bm25 default_left=true (-0.5), ctr default_left=false (1.2)
    assert_close(
        json_model.evaluate(&BTreeMap::new()),
        0.1 - 0.5 + 1.2,
        "lgbm json missing",
    );

    // LightGBM text dump format
    let text_def = r#"
feature_names=bm25 ctr
Tree=0
num_leaves=2
split_feature=0
threshold=3.5
decision_type=2
left_child=-1
right_child=-2
leaf_value=-0.25 1.75
shrinkage=0.8
end of trees
"#;
    let text_model = LtrModel::parse(ModelType::LightGbm, text_def, &[]).expect("parse lgbm text");
    let mut ft = BTreeMap::new();
    ft.insert("bm25".to_owned(), 4.0);
    assert_close(text_model.evaluate(&ft), 0.8 * 1.75, "lgbm text right");
    ft.insert("bm25".to_owned(), 3.5);
    assert_close(text_model.evaluate(&ft), 0.8 * -0.25, "lgbm text left");
}

#[test]
fn model_parity_ranklib_xml_and_linear() {
    let fnames = vec!["title_score".to_owned(), "body_score".to_owned()];
    let xml = r#"
<ensemble>
  <tree id="1" weight="0.6">
    <split>
      <feature>1</feature>
      <threshold>2.5</threshold>
      <split pos="left">
        <output>-1.0</output>
      </split>
      <split pos="right">
        <feature>2</feature>
        <threshold>1.0</threshold>
        <split pos="left">
          <output>0.5</output>
        </split>
        <split pos="right">
          <output>2.0</output>
        </split>
      </split>
    </split>
  </tree>
  <tree id="2" weight="0.4">
    <split>
      <feature>2</feature>
      <threshold>0.5</threshold>
      <split pos="left">
        <output>0.2</output>
      </split>
      <split pos="right">
        <output>1.5</output>
      </split>
    </split>
  </tree>
</ensemble>
"#;
    let model = LtrModel::parse(ModelType::RankLib, xml, &fnames).expect("parse ranklib xml");

    let mut f = BTreeMap::new();
    f.insert("title_score".to_owned(), 3.0);
    f.insert("body_score".to_owned(), 1.5);
    // tree1: 0.6 * 2.0 = 1.2, tree2: 0.4 * 1.5 = 0.6
    assert_close(model.evaluate(&f), 1.8, "ranklib xml high");

    f.insert("title_score".to_owned(), 2.5); // <= 2.5 -> -1.0
    f.insert("body_score".to_owned(), 0.2); // <= 0.5 -> 0.2
    assert_close(model.evaluate(&f), -0.6 + 0.4 * 0.2, "ranklib xml low");

    let lin_text = "## LinearRegression\n0:0.5 1:1.25 2:-0.5\n";
    let lin = LtrModel::parse(ModelType::RankLib, lin_text, &fnames).expect("parse ranklib linear");
    assert_close(
        lin.evaluate(&f),
        0.5 + 1.25 * 2.5 - 0.5 * 0.2,
        "ranklib linear text",
    );
}

#[test]
fn end_to_end_sltr_rescore_ltr_log_and_cache_stats() {
    let engine = Arc::new(LtrEngine::with_cache_capacity(2));
    let registry = PluginRegistry::new();
    registry.register(Arc::new(LtrPluginRouter::new(Arc::clone(&engine))));
    let sec = SecurityContext::unrestricted();

    // 1. Create named store
    let resp = dispatch(&registry, &sec, "PUT", "/_ltr/movies", "");
    assert_eq!(resp.status, 200);

    // 2. Add features via REST
    let feat_body = r#"{
        "name": "title_match",
        "params": ["keywords"],
        "template_language": "mustache",
        "template": { "match": { "title": "{{keywords}}" } }
    }"#;
    assert_eq!(
        dispatch(
            &registry,
            &sec,
            "PUT",
            "/_ltr/movies/_feature/title_match",
            feat_body
        )
        .status,
        201
    );

    // 3. Create featureset and append features
    let fs_body = r#"{
        "featureset": {
            "name": "movie_features",
            "features": [
                {
                    "name": "title_match",
                    "params": ["keywords"],
                    "template": { "match": { "title": "{{keywords}}" } }
                },
                {
                    "name": "popularity",
                    "params": [],
                    "template": { "field_value_factor": { "field": "pop" } }
                }
            ]
        }
    }"#;
    assert_eq!(
        dispatch(
            &registry,
            &sec,
            "PUT",
            "/_ltr/movies/_featureset/movie_features",
            fs_body
        )
        .status,
        201
    );

    // 4. Create XGBoost model from featureset via _createmodel
    let xgb_body = r#"{
        "name": "xgb_movies",
        "model": {
            "type": "model/xgboost+json",
            "definition": "[{\"nodeid\":0,\"split\":\"popularity\",\"split_condition\":5.0,\"yes\":1,\"no\":2,\"missing\":1,\"children\":[{\"nodeid\":1,\"leaf\":0.5},{\"nodeid\":2,\"leaf\":10.0}]}]"
        }
    }"#;
    assert_eq!(
        dispatch(
            &registry,
            &sec,
            "POST",
            "/_ltr/movies/_featureset/movie_features/_createmodel",
            xgb_body,
        )
        .status,
        201
    );

    // 5. Execute two-phase sltr rescore with ltr_log
    let hits = vec![
        LtrHit::new(
            "doc_high_bm25_low_pop",
            5.0,
            BTreeMap::from([
                ("title_match".to_owned(), 4.2),
                ("popularity".to_owned(), 1.0),
            ]),
        ),
        LtrHit::new(
            "doc_low_bm25_high_pop",
            1.0,
            BTreeMap::from([
                ("title_match".to_owned(), 1.1),
                ("popularity".to_owned(), 9.0),
            ]),
        ),
        LtrHit::new(
            "doc_outside_window",
            0.2,
            BTreeMap::from([
                ("title_match".to_owned(), 0.2),
                ("popularity".to_owned(), 99.0),
            ]),
        ),
    ];

    let req = RescoreRequest {
        window_size: 2,
        query_weight: 0.1,
        rescore_query_weight: 1.0,
        score_mode: RescoreScoreMode::Total,
        sltr: SltrQuery {
            params: BTreeMap::from([("keywords".to_owned(), LtrJson::string("matrix"))]),
            model: Some("xgb_movies".to_owned()),
            featureset: None,
            store: Some("movies".to_owned()),
            active_features: Vec::new(),
            query_name: Some("q_matrix".to_owned()),
        },
    };
    let log_specs = vec![LtrLogSpec {
        name: "logged_features".to_owned(),
        named_query: None,
        missing_as_zero: true,
    }];

    let rescored = execute_sltr_rescore(&engine, hits, &req, &log_specs).expect("rescore");
    // Top-2 window reordered by XGBoost score!
    assert_eq!(rescored[0].doc_id, "doc_low_bm25_high_pop");
    assert_close(rescored[0].score, 0.1 * 1.0 + 10.0, "rescored doc 0");
    assert_eq!(rescored[1].doc_id, "doc_high_bm25_low_pop");
    assert_close(rescored[1].score, 0.1 * 5.0 + 0.5, "rescored doc 1");
    // Third doc stayed outside window untouched
    assert_eq!(rescored[2].doc_id, "doc_outside_window");
    assert_close(rescored[2].score, 0.2, "outside window untouched");

    // Verify fields._ltrlog recorded exact feature values
    let ltrlog = rescored[0]
        .fields
        .get("_ltrlog")
        .and_then(LtrJson::as_array)
        .expect("_ltrlog array");
    let entries = ltrlog[0]
        .get("logged_features")
        .and_then(LtrJson::as_array)
        .expect("logged_features array");
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].get_str("name"), Some("title_match"));
    assert_close(
        entries[0].get("value").and_then(LtrJson::as_f64).unwrap(),
        1.1,
        "log title_match",
    );
    assert_eq!(entries[1].get_str("name"), Some("popularity"));
    assert_close(
        entries[1].get("value").and_then(LtrJson::as_f64).unwrap(),
        9.0,
        "log popularity",
    );

    // Second rescore should hit the compiled feature-set cache
    let _ = execute_sltr_rescore(&engine, rescored, &req, &[]).expect("rescore cached");
    let stats_before = engine.cache_stats();
    assert_eq!(stats_before.misses, 1);
    assert_eq!(stats_before.hits, 1);
    assert_eq!(stats_before.entries, 1);

    // _clearcache clears the cache entry
    let clear_resp = dispatch(&registry, &sec, "POST", "/_ltr/movies/_clearcache", "");
    assert_eq!(clear_resp.status, 200);
    assert_eq!(engine.cache_stats().entries, 0);

    // _stats returns expected JSON fields
    let stats_resp = dispatch(&registry, &sec, "GET", "/_plugins/_ltr/stats", "");
    assert_eq!(stats_resp.status, 200);
    let parsed = parse_json(std::str::from_utf8(&stats_resp.body).unwrap()).unwrap();
    assert_eq!(parsed.get("models").and_then(LtrJson::as_u64), Some(1));
    assert_eq!(parsed.get("featuresets").and_then(LtrJson::as_u64), Some(1));
}

#[test]
fn official_ltr_lifecycle_and_security_stories() {
    let registry = PluginRegistry::with_compiled_plugins();
    let admin = SecurityContext::unrestricted();

    // Story 1: Default store PUT / GET / DELETE
    assert_eq!(dispatch(&registry, &admin, "PUT", "/_ltr", "").status, 200);
    let list = dispatch(&registry, &admin, "GET", "/_ltr", "");
    assert_eq!(list.status, 200);
    assert!(
        std::str::from_utf8(&list.body)
            .unwrap()
            .contains("_default")
    );

    // Story 2: Feature mustache substitution + derived_expression
    let feat = FeatureDef {
        name: "q_title".to_owned(),
        params: vec!["keywords".to_owned()],
        template_language: TemplateLanguage::Mustache,
        template: parse_json(r#"{"match":{"title":"{{keywords}}"}}"#).unwrap(),
    };
    let rendered = feat.substitute_params(&BTreeMap::from([(
        "keywords".to_owned(),
        LtrJson::string("opensearch rust"),
    )]));
    assert_eq!(
        rendered.get("match").and_then(|m| m.get_str("title")),
        Some("opensearch rust")
    );

    // Story 3: _addfeatures & _addfeatures/{query}
    assert_eq!(
        dispatch(
            &registry,
            &admin,
            "PUT",
            "/_ltr/_feature/title_bm25",
            r#"{"name":"title_bm25","params":["q"],"template":{"match":{"title":"{{q}}"}}}"#,
        )
        .status,
        201
    );
    assert_eq!(
        dispatch(
            &registry,
            &admin,
            "POST",
            "/_ltr/_featureset/my_set/_addfeatures/title",
            "",
        )
        .status,
        200
    );
    let fs_resp = dispatch(&registry, &admin, "GET", "/_ltr/_featureset/my_set", "");
    assert_eq!(fs_resp.status, 200);
    assert!(
        std::str::from_utf8(&fs_resp.body)
            .unwrap()
            .contains("title_bm25")
    );

    // Story 4: RBAC enforcement (read-only allowed on GET, denied on PUT; unauth denied on both)
    let mut reader = SecurityContext::unrestricted();
    reader.principal.username = "alice".to_owned();
    reader.principal.roles = vec!["ltr_read_access".to_owned()];
    assert_eq!(dispatch(&registry, &reader, "GET", "/_ltr", "").status, 200);
    assert_eq!(
        dispatch(&registry, &reader, "PUT", "/_ltr/blocked", "").status,
        403
    );

    let mut unauth = SecurityContext::unrestricted();
    unauth.principal.username = "eve".to_owned();
    unauth.principal.roles = vec!["unrelated_role".to_owned()];
    assert_eq!(dispatch(&registry, &unauth, "GET", "/_ltr", "").status, 403);
    assert_eq!(
        dispatch(&registry, &unauth, "DELETE", "/_ltr", "").status,
        403
    );

    // Story 5: Node-scoped stats
    let node_stats = dispatch(
        &registry,
        &admin,
        "GET",
        "/_plugins/_ltr/n1/stats/models",
        "",
    );
    assert_eq!(node_stats.status, 200);
    assert!(
        std::str::from_utf8(&node_stats.body)
            .unwrap()
            .contains("\"n1\"")
    );

    // Story 6: Delete default store cleanly
    assert_eq!(
        dispatch(&registry, &admin, "DELETE", "/_ltr", "").status,
        200
    );
    assert_eq!(
        dispatch(&registry, &admin, "GET", "/_ltr/_feature/title_bm25", "").status,
        404
    );

    // Verify FeatureSetDef helper compiles cleanly
    let _fs = FeatureSetDef {
        name: "s".to_owned(),
        features: vec![feat],
        validation: None,
        version: 1,
    };
}

#[test]
fn xgboost_splits_missing_as_zero_and_strict_objectives() {
    let def = r#"{
        "objective": "rank:pairwise",
        "missing_as_zero": false,
        "splits": [{
            "nodeid": 0,
            "depth": 0,
            "split": "f1",
            "split_condition": 1.0,
            "yes": 1,
            "no": 2,
            "missing": 2,
            "children": [
                {"nodeid": 1, "leaf": 10.0},
                {"nodeid": 2, "leaf": -5.0}
            ]
        }]
    }"#;
    let fnames = vec!["f1".to_owned()];
    let model = LtrModel::parse(ModelType::XgboostJson, def, &fnames).expect("parse splits");
    assert!(!model.missing_as_zero());
    let eval = model
        .compile_evaluator(&fnames, &BTreeMap::new())
        .expect("compile evaluator");
    assert_close(
        f64::from(eval.score(&[f32::NAN])),
        -5.0,
        "missing goes to no",
    );
    assert_close(
        f64::from(eval.score(&[0.0])),
        10.0,
        "present 0.0 goes to yes",
    );

    let zero_def = def.replace(r#""missing_as_zero": false"#, r#""missing_as_zero": true"#);
    let zero_model =
        LtrModel::parse(ModelType::XgboostJson, &zero_def, &fnames).expect("parse missing_as_zero");
    assert!(zero_model.missing_as_zero());
    let zero_eval = zero_model
        .compile_evaluator(&fnames, &BTreeMap::new())
        .expect("compile");
    assert_close(
        f64::from(zero_eval.score(&[f32::NAN])),
        10.0,
        "nan treated as 0.0",
    );

    let bad_obj = def.replace("rank:pairwise", "reg:gamma");
    assert!(LtrModel::parse(ModelType::XgboostJson, &bad_obj, &fnames).is_err());

    let bad_child = def.replace(r#""missing": 2"#, r#""missing": 99"#);
    assert!(LtrModel::parse(ModelType::XgboostJson, &bad_child, &fnames).is_err());
}

#[test]
fn feature_normalizers_and_bounds() {
    let fnames = vec!["a".to_owned(), "b".to_owned()];
    let norms_json = parse_json(
        r#"{
            "a": {"standard": {"mean": 2.0, "standard_deviation": 4.0}},
            "b": {"min_max": {"minimum": 10.0, "maximum": 30.0}}
        }"#,
    )
    .expect("parse norms");
    let norms = quorix_plugins::parse_feature_normalizers(&norms_json).expect("valid norms");
    let model =
        LtrModel::parse(ModelType::Linear, r#"{"a": 1.0, "b": 1.0}"#, &fnames).expect("linear");
    let eval = model.compile_evaluator(&fnames, &norms).expect("compile");
    // a: (6 - 2) / 4 = 1.0, b: (20 - 10) / (30 - 10) = 0.5 -> 1.5
    assert_close(
        f64::from(eval.score(&[6.0, 20.0])),
        1.5,
        "normalized linear",
    );

    let bad_std = parse_json(r#"{"a": {"standard": {"mean": 0.0, "standard_deviation": 0.0}}}"#)
        .expect("json");
    assert!(quorix_plugins::parse_feature_normalizers(&bad_std).is_err());

    let bad_mm =
        parse_json(r#"{"a": {"min_max": {"minimum": 5.0, "maximum": 5.0}}}"#).expect("json");
    assert!(quorix_plugins::parse_feature_normalizers(&bad_mm).is_err());

    let unknown =
        parse_json(r#"{"zzz": {"min_max": {"minimum": 0.0, "maximum": 1.0}}}"#).expect("json");
    let unknown_map = quorix_plugins::parse_feature_normalizers(&unknown).expect("valid shape");
    assert!(model.compile_evaluator(&fnames, &unknown_map).is_err());

    // Build an overly deep XGBoost tree (> MAX_TREE_DEPTH = 128) and ensure clean rejection.
    let mut node = r#"{"nodeid": 999, "leaf": 1.0}"#.to_owned();
    for depth in (0..132).rev() {
        node = format!(
            r#"{{"nodeid":{depth},"split":"a","split_condition":1.0,"yes":{y},"no":{n},"missing":{n},"children":[{node},{{"nodeid":{n},"leaf":0.0}}]}}"#,
            y = depth + 1,
            n = depth + 1000
        );
    }
    let deep = format!("[{node}]");
    assert!(LtrModel::parse(ModelType::XgboostJson, &deep, &fnames).is_err());
}

#[test]
fn derived_expression_and_mustache_checked() {
    let mut ords = BTreeMap::new();
    ords.insert("f0".to_owned(), 0);
    ords.insert("f1".to_owned(), 1);
    ords.insert("f2".to_owned(), 2);

    let expr = quorix_plugins::CompiledDerivedExpr::compile(
        "f0 > 0 ? (f0 + max(f1, 1.0)) * 2.0 : -1.0",
        &ords,
        2,
        true,
    )
    .expect("compile expr");
    assert_close(
        f64::from(expr.eval(&[3.0, f32::NAN])),
        8.0,
        "ternary + nan as 0",
    );
    assert_close(f64::from(expr.eval(&[0.0, 5.0])), -1.0, "else branch");
    // Forward reference and unknown feature must fail.
    assert!(quorix_plugins::CompiledDerivedExpr::compile("f2 + 1", &ords, 2, true).is_err());
    assert!(quorix_plugins::CompiledDerivedExpr::compile("nope + 1", &ords, 2, true).is_err());

    let tpl = parse_json(r#"{"match":{"title":"{{kw}}"},"boost":"{{b}}"}"#).expect("tpl");
    let mut params = BTreeMap::new();
    assert!(quorix_plugins::render_mustache_checked(&tpl, &["kw".to_owned()], &params).is_err());
    params.insert("kw".to_owned(), LtrJson::string("a \"quoted\" word"));
    params.insert("b".to_owned(), LtrJson::f64(2.5));
    let rendered =
        quorix_plugins::render_mustache_checked(&tpl, &["kw".to_owned()], &params).expect("render");
    assert_eq!(
        rendered.get("match").and_then(|m| m.get_str("title")),
        Some("a \"quoted\" word")
    );
    assert_eq!(rendered.get("boost").and_then(LtrJson::as_f64), Some(2.5));
}
