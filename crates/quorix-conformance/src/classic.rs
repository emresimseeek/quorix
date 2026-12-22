//! Classic `OpenSearch/rest-api-spec/test/*.yml` parser and executor.
//!
//! Supports multi-document suites (`setup`, `teardown`, named test sections), `skip`,
//! `do` operation dispatch covering all 36 groups, `catch`, `headers`, `body`
//! (JSON or NDJSON for `bulk`/`msearch`), and assertions (`match`, `is_true`, `is_false`,
//! `gt`, `gte`, `lt`, `lte`, `length`, `set`/`stash`).

use std::collections::BTreeMap;

use serde_json::Value;

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};
use crate::matcher::{
    assert_cmp, assert_is_false, assert_is_true, assert_length, assert_match, json_get_path,
    parse_regex_literal, substitute_json, substitute_vars,
};
use crate::yaml::{YamlError, YamlValue, parse_yaml_documents};

/// Parsed classic REST YAML test suite (one `.yml` file).
#[derive(Debug, Clone)]
pub struct ClassicSuite {
    pub setup: Vec<ClassicAction>,
    pub teardown: Vec<ClassicAction>,
    pub tests: Vec<ClassicTest>,
}

/// Named test section within a classic REST YAML file.
#[derive(Debug, Clone)]
pub struct ClassicTest {
    pub name: String,
    pub actions: Vec<ClassicAction>,
}

/// Single step inside `setup`, `teardown`, or a named test.
#[derive(Debug, Clone)]
pub enum ClassicAction {
    Skip {
        version: Option<String>,
        features: Vec<String>,
        reason: Option<String>,
    },
    Do {
        operation: String,
        params: BTreeMap<String, Value>,
        headers: Vec<(String, String)>,
        body: Option<Value>,
        catch: Option<String>,
    },
    Match {
        path: String,
        expected: Value,
    },
    IsTrue(String),
    IsFalse(String),
    Cmp {
        op: String,
        path: String,
        expected: Value,
    },
    Length {
        path: String,
        expected: usize,
    },
    Set {
        var: String,
        path: String,
    },
}

/// Execution outcome for a single classic test case.
#[derive(Debug, Clone)]
pub struct ClassicTestOutcome {
    pub name: String,
    pub skipped: bool,
    pub skip_reason: Option<String>,
    pub error: Option<String>,
}

/// Parses a classic multi-document YAML string into a [`ClassicSuite`].
pub fn parse_classic_suite(input: &str) -> Result<ClassicSuite, YamlError> {
    let docs = parse_yaml_documents(input)?;
    let mut setup = Vec::new();
    let mut teardown = Vec::new();
    let mut tests = Vec::new();

    for doc in docs {
        let Some(entries) = doc.as_map() else {
            continue;
        };
        for (section_name, section_val) in entries {
            let actions = parse_actions(section_val);
            match section_name.as_str() {
                "setup" => setup.extend(actions),
                "teardown" => teardown.extend(actions),
                other => tests.push(ClassicTest {
                    name: other.to_owned(),
                    actions,
                }),
            }
        }
    }

    Ok(ClassicSuite {
        setup,
        teardown,
        tests,
    })
}

fn parse_actions(val: &YamlValue) -> Vec<ClassicAction> {
    let Some(items) = val.as_seq() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(map) = item.as_map() else {
            continue;
        };
        // Collect `do` modifier fields (`catch`, `headers`) alongside the operation entry.
        let mut catch: Option<String> = None;
        let mut headers: Vec<(String, String)> = Vec::new();
        for (k, v) in map {
            match k.as_str() {
                "catch" => catch = Some(v.to_param_string()),
                "headers" => {
                    if let Some(hmap) = v.as_map() {
                        for (hk, hv) in hmap {
                            headers.push((hk.clone(), hv.to_param_string()));
                        }
                    }
                }
                _ => {}
            }
        }

        for (k, v) in map {
            match k.as_str() {
                "skip" => {
                    let version = v.get("version").map(YamlValue::to_param_string);
                    let reason = v.get("reason").map(YamlValue::to_param_string);
                    let features = match v.get("features") {
                        Some(YamlValue::Seq(seq)) => {
                            seq.iter().map(YamlValue::to_param_string).collect()
                        }
                        Some(other) => vec![other.to_param_string()],
                        None => Vec::new(),
                    };
                    out.push(ClassicAction::Skip {
                        version,
                        features,
                        reason,
                    });
                }
                "do" => {
                    if let Some(do_map) = v.as_map() {
                        let mut op_catch = catch.clone();
                        let mut op_headers = headers.clone();
                        let mut op_entry: Option<(&str, &YamlValue)> = None;
                        for (dk, dv) in do_map {
                            match dk.as_str() {
                                "catch" => op_catch = Some(dv.to_param_string()),
                                "headers" => {
                                    if let Some(hmap) = dv.as_map() {
                                        for (hk, hv) in hmap {
                                            op_headers.push((hk.clone(), hv.to_param_string()));
                                        }
                                    }
                                }
                                _ => {
                                    op_entry = Some((dk.as_str(), dv));
                                }
                            }
                        }
                        if let Some((op_name, op_val)) = op_entry {
                            let mut params = BTreeMap::new();
                            let mut body = None;
                            if let Some(pmap) = op_val.as_map() {
                                for (pk, pv) in pmap {
                                    if pk == "body" {
                                        body = Some(pv.to_json_value());
                                    } else {
                                        params.insert(pk.clone(), pv.to_json_value());
                                    }
                                }
                            }
                            out.push(ClassicAction::Do {
                                operation: op_name.to_owned(),
                                params,
                                headers: op_headers,
                                body,
                                catch: op_catch,
                            });
                        }
                    }
                }
                "match" => {
                    if let Some(mmap) = v.as_map() {
                        for (path, expected) in mmap {
                            out.push(ClassicAction::Match {
                                path: path.clone(),
                                expected: expected.to_json_value(),
                            });
                        }
                    }
                }
                "is_true" => out.push(ClassicAction::IsTrue(v.to_param_string())),
                "is_false" => out.push(ClassicAction::IsFalse(v.to_param_string())),
                "gt" | "gte" | "lt" | "lte" => {
                    if let Some(cmap) = v.as_map() {
                        for (path, expected) in cmap {
                            out.push(ClassicAction::Cmp {
                                op: k.clone(),
                                path: path.clone(),
                                expected: expected.to_json_value(),
                            });
                        }
                    }
                }
                "length" => {
                    if let Some(lmap) = v.as_map() {
                        for (path, expected) in lmap {
                            if let Some(n) = expected.as_i64()
                                && n >= 0
                            {
                                out.push(ClassicAction::Length {
                                    path: path.clone(),
                                    expected: n as usize,
                                });
                            }
                        }
                    }
                }
                "set" | "stash" => {
                    if let Some(smap) = v.as_map() {
                        for (path, var_val) in smap {
                            out.push(ClassicAction::Set {
                                var: var_val.to_param_string(),
                                path: path.clone(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Executes all tests in a [`ClassicSuite`], running `setup` before and `teardown` after each test.
pub async fn run_classic_suite(
    client: &ConformanceHttpClient,
    suite: &ClassicSuite,
) -> Vec<ClassicTestOutcome> {
    let mut outcomes = Vec::with_capacity(suite.tests.len());

    for test in &suite.tests {
        let mut stash: BTreeMap<String, Value> = BTreeMap::new();
        let mut last_resp: Option<HttpResponse> = None;
        let mut skipped = false;
        let mut skip_reason = None;
        let mut err: Option<String> = None;

        // Setup
        if let Err(setup_err) = execute_actions(
            client,
            &suite.setup,
            &mut stash,
            &mut last_resp,
            &mut skipped,
            &mut skip_reason,
        )
        .await
        {
            err = Some(format!("setup failed: {setup_err}"));
        }

        // Test body
        if err.is_none()
            && !skipped
            && let Err(test_err) = execute_actions(
                client,
                &test.actions,
                &mut stash,
                &mut last_resp,
                &mut skipped,
                &mut skip_reason,
            )
            .await
        {
            err = Some(test_err);
        }

        // Always run teardown best-effort.
        let mut td_skipped = false;
        let mut td_reason = None;
        let _ = execute_actions(
            client,
            &suite.teardown,
            &mut stash,
            &mut last_resp,
            &mut td_skipped,
            &mut td_reason,
        )
        .await;

        outcomes.push(ClassicTestOutcome {
            name: test.name.clone(),
            skipped,
            skip_reason,
            error: err,
        });
    }

    outcomes
}

async fn execute_actions(
    client: &ConformanceHttpClient,
    actions: &[ClassicAction],
    stash: &mut BTreeMap<String, Value>,
    last_resp: &mut Option<HttpResponse>,
    skipped: &mut bool,
    skip_reason: &mut Option<String>,
) -> Result<(), String> {
    for action in actions {
        match action {
            ClassicAction::Skip {
                version,
                features,
                reason,
            } => {
                if !features.is_empty() || version.is_some() {
                    *skipped = true;
                    *skip_reason = reason.clone().or_else(|| {
                        if !features.is_empty() {
                            Some(format!("requires features: {}", features.join(", ")))
                        } else {
                            version.as_ref().map(|v| format!("version filter: {v}"))
                        }
                    });
                    return Ok(());
                }
            }
            ClassicAction::Do {
                operation,
                params,
                headers,
                body,
                catch,
            } => {
                let req = build_classic_request(operation, params, headers, body.as_ref(), stash)?;
                let resp = client
                    .send(&req)
                    .await
                    .map_err(|e| format!("do `{operation}` request error: {e}"))?;

                if let Some(catch_spec) = catch {
                    if !matches_catch(catch_spec, &resp) {
                        return Err(format!(
                            "do `{operation}` expected catch `{catch_spec}`, got HTTP {} body: {}",
                            resp.status,
                            resp.body_text()
                        ));
                    }
                } else if resp.status >= 400 {
                    return Err(format!(
                        "do `{operation}` unexpected HTTP {} body: {}",
                        resp.status,
                        resp.body_text()
                    ));
                }

                *last_resp = Some(resp);
            }
            ClassicAction::Match { path, expected } => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| "match assertion called before any `do` request".to_owned())?;
                let json = resp.body_json().ok_or_else(|| {
                    format!(
                        "match failed at `{path}`: response is not JSON (HTTP {}): {}",
                        resp.status,
                        resp.body_text()
                    )
                })?;
                let sub_expected = substitute_json(expected, stash);
                let actual = json_get_path(&json, path)
                    .ok_or_else(|| format!("match failed: path `{path}` not found in response"))?;
                assert_match(actual, &sub_expected, path)?;
            }
            ClassicAction::IsTrue(path) => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| "is_true called before any `do` request".to_owned())?;
                if path.trim().is_empty() {
                    if resp.status >= 400 {
                        return Err(format!("is_true on root failed: HTTP {}", resp.status));
                    }
                    continue;
                }
                let json = resp
                    .body_json()
                    .ok_or_else(|| format!("is_true failed at `{path}`: response is not JSON"))?;
                assert_is_true(&json, path)?;
            }
            ClassicAction::IsFalse(path) => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| "is_false called before any `do` request".to_owned())?;
                if path.trim().is_empty() {
                    if resp.status == 404 {
                        continue;
                    }
                    return Err(format!(
                        "is_false on root failed: expected 404, got HTTP {}",
                        resp.status
                    ));
                }
                let json = resp
                    .body_json()
                    .ok_or_else(|| format!("is_false failed at `{path}`: response is not JSON"))?;
                assert_is_false(&json, path)?;
            }
            ClassicAction::Cmp { op, path, expected } => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| format!("{op} called before any `do` request"))?;
                let json = resp
                    .body_json()
                    .ok_or_else(|| format!("{op} failed at `{path}`: response is not JSON"))?;
                let sub_expected = substitute_json(expected, stash);
                assert_cmp(&json, path, &sub_expected, op)?;
            }
            ClassicAction::Length { path, expected } => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| "length called before any `do` request".to_owned())?;
                let json = resp
                    .body_json()
                    .ok_or_else(|| format!("length failed at `{path}`: response is not JSON"))?;
                assert_length(&json, path, *expected)?;
            }
            ClassicAction::Set { var, path } => {
                let resp = last_resp
                    .as_ref()
                    .ok_or_else(|| "set/stash called before any `do` request".to_owned())?;
                let json = resp.body_json().ok_or_else(|| {
                    format!("set `{var}` failed at `{path}`: response is not JSON")
                })?;
                let val = json_get_path(&json, path).ok_or_else(|| {
                    format!("set `{var}` failed: path `{path}` not found in response")
                })?;
                stash.insert(var.clone(), val.clone());
            }
        }
    }
    Ok(())
}

/// Checks if an HTTP response matches a classic YAML `catch` specification.
#[must_use]
pub fn matches_catch(catch_spec: &str, resp: &HttpResponse) -> bool {
    let spec = catch_spec.trim();
    if let Some(re_res) = parse_regex_literal(spec)
        && let Ok(re) = re_res
    {
        return resp.status >= 400 && re.is_match(&resp.body_text());
    }
    if let Ok(code) = spec.parse::<u16>() {
        return resp.status == code;
    }
    match spec {
        "missing" => resp.status == 404,
        "conflict" => resp.status == 409,
        "bad_request" | "param" | "request" => resp.status == 400,
        "unauthorized" => resp.status == 401,
        "forbidden" => resp.status == 403,
        "not_implemented" => resp.status == 501,
        _ => false,
    }
}

/// Maps any of the 36 classic REST operations to an [`HttpRequest`].
pub fn build_classic_request(
    operation: &str,
    raw_params: &BTreeMap<String, Value>,
    raw_headers: &[(String, String)],
    raw_body: Option<&Value>,
    stash: &BTreeMap<String, Value>,
) -> Result<HttpRequest, String> {
    let mut params: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in raw_params {
        let sub = substitute_json(v, stash);
        let s = match sub {
            Value::String(s) => s,
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            Value::Array(items) => items
                .iter()
                .map(|i| match i {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect::<Vec<_>>()
                .join(","),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        params.insert(k.clone(), s);
    }

    let take = |params: &mut BTreeMap<String, String>, key: &str| params.remove(key);
    let req_idx = |params: &mut BTreeMap<String, String>| {
        params
            .remove("index")
            .ok_or_else(|| format!("operation `{operation}` requires `index` parameter"))
    };
    let req_id = |params: &mut BTreeMap<String, String>| {
        params
            .remove("id")
            .ok_or_else(|| format!("operation `{operation}` requires `id` parameter"))
    };

    let (method, path) = match operation {
        "info" => ("GET", "/".to_owned()),
        "indices.create" => ("PUT", format!("/{}", req_idx(&mut params)?)),
        "indices.delete" => ("DELETE", format!("/{}", req_idx(&mut params)?)),
        "indices.exists" => ("HEAD", format!("/{}", req_idx(&mut params)?)),
        "indices.get" => ("GET", format!("/{}", req_idx(&mut params)?)),
        "indices.get_mapping" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_mapping")),
            None => ("GET", "/_mapping".to_owned()),
        },
        "indices.put_mapping" => ("PUT", format!("/{}/_mapping", req_idx(&mut params)?)),
        "indices.get_settings" => match (take(&mut params, "index"), take(&mut params, "name")) {
            (Some(idx), Some(name)) => ("GET", format!("/{idx}/_settings/{name}")),
            (Some(idx), None) => ("GET", format!("/{idx}/_settings")),
            (None, Some(name)) => ("GET", format!("/_settings/{name}")),
            (None, None) => ("GET", "/_settings".to_owned()),
        },
        "indices.put_settings" => match take(&mut params, "index") {
            Some(idx) => ("PUT", format!("/{idx}/_settings")),
            None => ("PUT", "/_settings".to_owned()),
        },
        "indices.refresh" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_refresh")),
            None => ("POST", "/_refresh".to_owned()),
        },
        "indices.flush" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_flush")),
            None => ("POST", "/_flush".to_owned()),
        },
        "indices.stats" => match (take(&mut params, "index"), take(&mut params, "metric")) {
            (Some(idx), Some(metric)) => ("GET", format!("/{idx}/_stats/{metric}")),
            (Some(idx), None) => ("GET", format!("/{idx}/_stats")),
            (None, Some(metric)) => ("GET", format!("/_stats/{metric}")),
            (None, None) => ("GET", "/_stats".to_owned()),
        },
        "indices.analyze" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_analyze")),
            None => ("POST", "/_analyze".to_owned()),
        },
        "index" => {
            let idx = req_idx(&mut params)?;
            match take(&mut params, "id") {
                Some(id) => ("PUT", format!("/{idx}/_doc/{id}")),
                None => ("POST", format!("/{idx}/_doc")),
            }
        }
        "create" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("PUT", format!("/{idx}/_create/{id}"))
        }
        "get" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("GET", format!("/{idx}/_doc/{id}"))
        }
        "get_source" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("GET", format!("/{idx}/_source/{id}"))
        }
        "exists" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("HEAD", format!("/{idx}/_doc/{id}"))
        }
        "exists_source" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("HEAD", format!("/{idx}/_source/{id}"))
        }
        "update" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("POST", format!("/{idx}/_update/{id}"))
        }
        "delete" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            ("DELETE", format!("/{idx}/_doc/{id}"))
        }
        "bulk" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_bulk")),
            None => ("POST", "/_bulk".to_owned()),
        },
        "mget" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_mget")),
            None => ("POST", "/_mget".to_owned()),
        },
        "msearch" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_msearch")),
            None => ("POST", "/_msearch".to_owned()),
        },
        "search" => {
            let path = match take(&mut params, "index") {
                Some(idx) => format!("/{idx}/_search"),
                None => "/_search".to_owned(),
            };
            let method = if raw_body.is_some() { "POST" } else { "GET" };
            (method, path)
        }
        "count" => {
            let path = match take(&mut params, "index") {
                Some(idx) => format!("/{idx}/_count"),
                None => "/_count".to_owned(),
            };
            let method = if raw_body.is_some() { "POST" } else { "GET" };
            (method, path)
        }
        "cat.health" => ("GET", "/_cat/health".to_owned()),
        "cat.help" => ("GET", "/_cat".to_owned()),
        "cat.aliases" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_cat/aliases/{name}")),
            None => ("GET", "/_cat/aliases".to_owned()),
        },
        "cat.allocation" => match take(&mut params, "node_id") {
            Some(nid) => ("GET", format!("/_cat/allocation/{nid}")),
            None => ("GET", "/_cat/allocation".to_owned()),
        },
        "cat.cluster_manager" => ("GET", "/_cat/cluster_manager".to_owned()),
        "cat.master" => ("GET", "/_cat/master".to_owned()),
        "cat.count" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/count/{idx}")),
            None => ("GET", "/_cat/count".to_owned()),
        },
        "cat.fielddata" => match take(&mut params, "fields") {
            Some(f) => ("GET", format!("/_cat/fielddata/{f}")),
            None => ("GET", "/_cat/fielddata".to_owned()),
        },
        "cat.indices" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/indices/{idx}")),
            None => ("GET", "/_cat/indices".to_owned()),
        },
        "cat.nodeattrs" => ("GET", "/_cat/nodeattrs".to_owned()),
        "cat.nodes" => ("GET", "/_cat/nodes".to_owned()),
        "cat.pending_tasks" => ("GET", "/_cat/pending_tasks".to_owned()),
        "cat.plugins" => ("GET", "/_cat/plugins".to_owned()),
        "cat.recovery" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/recovery/{idx}")),
            None => ("GET", "/_cat/recovery".to_owned()),
        },
        "cat.repositories" => ("GET", "/_cat/repositories".to_owned()),
        "cat.segment_replication" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/segment_replication/{idx}")),
            None => ("GET", "/_cat/segment_replication".to_owned()),
        },
        "cat.segments" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/segments/{idx}")),
            None => ("GET", "/_cat/segments".to_owned()),
        },
        "cat.shards" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cat/shards/{idx}")),
            None => ("GET", "/_cat/shards".to_owned()),
        },
        "cat.snapshots" => match take(&mut params, "repository") {
            Some(repo) => ("GET", format!("/_cat/snapshots/{repo}")),
            None => ("GET", "/_cat/snapshots".to_owned()),
        },
        "cat.tasks" => ("GET", "/_cat/tasks".to_owned()),
        "cat.templates" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_cat/templates/{name}")),
            None => ("GET", "/_cat/templates".to_owned()),
        },
        "cat.thread_pool" => match take(&mut params, "thread_pool_patterns") {
            Some(p) => ("GET", format!("/_cat/thread_pool/{p}")),
            None => ("GET", "/_cat/thread_pool".to_owned()),
        },
        "list.help" => ("GET", "/_list".to_owned()),
        "list.indices" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_list/indices/{idx}")),
            None => ("GET", "/_list/indices".to_owned()),
        },
        "list.shards" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_list/shards/{idx}")),
            None => ("GET", "/_list/shards".to_owned()),
        },
        // root search/index utilities
        "ping" => ("HEAD", "/".to_owned()),
        "field_caps" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_field_caps")),
            None => ("GET", "/_field_caps".to_owned()),
        },
        "explain" => {
            let idx = req_idx(&mut params)?;
            let id = req_id(&mut params)?;
            let method = if raw_body.is_some() { "POST" } else { "GET" };
            (method, format!("/{idx}/_explain/{id}"))
        }
        "termvectors" => {
            let idx = req_idx(&mut params)?;
            let method = if raw_body.is_some() { "POST" } else { "GET" };
            match take(&mut params, "id") {
                Some(id) => (method, format!("/{idx}/_termvectors/{id}")),
                None => (method, format!("/{idx}/_termvectors")),
            }
        }
        "mtermvectors" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_mtermvectors")),
            None => ("POST", "/_mtermvectors".to_owned()),
        },
        // indices lifecycle & inspection
        "indices.close" => {
            let idx = req_idx(&mut params)?;
            ("POST", format!("/{idx}/_close"))
        }
        "indices.open" => {
            let idx = req_idx(&mut params)?;
            ("POST", format!("/{idx}/_open"))
        }
        "indices.add_block" => {
            let idx = req_idx(&mut params)?;
            let block = take(&mut params, "block")
                .ok_or_else(|| "missing required parameter `block`".to_owned())?;
            ("PUT", format!("/{idx}/_block/{block}"))
        }
        "indices.shrink" => {
            let idx = req_idx(&mut params)?;
            let target = take(&mut params, "target")
                .ok_or_else(|| "missing required parameter `target`".to_owned())?;
            ("POST", format!("/{idx}/_shrink/{target}"))
        }
        "indices.split" => {
            let idx = req_idx(&mut params)?;
            let target = take(&mut params, "target")
                .ok_or_else(|| "missing required parameter `target`".to_owned())?;
            ("POST", format!("/{idx}/_split/{target}"))
        }
        "indices.clone" => {
            let idx = req_idx(&mut params)?;
            let target = take(&mut params, "target")
                .ok_or_else(|| "missing required parameter `target`".to_owned())?;
            ("POST", format!("/{idx}/_clone/{target}"))
        }
        "indices.forcemerge" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_forcemerge")),
            None => ("POST", "/_forcemerge".to_owned()),
        },
        "indices.clear_cache" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_cache/clear")),
            None => ("POST", "/_cache/clear".to_owned()),
        },
        "indices.recovery" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_recovery")),
            None => ("GET", "/_recovery".to_owned()),
        },
        "indices.segments" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_segments")),
            None => ("GET", "/_segments".to_owned()),
        },
        "indices.shard_stores" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_shard_stores")),
            None => ("GET", "/_shard_stores".to_owned()),
        },
        "indices.resolve_index" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("GET", format!("/_resolve/index/{name}"))
        }
        "indices.get_field_mapping" => {
            let fields = take(&mut params, "fields")
                .ok_or_else(|| "missing required parameter `fields`".to_owned())?;
            match take(&mut params, "index") {
                Some(idx) => ("GET", format!("/{idx}/_mapping/field/{fields}")),
                None => ("GET", format!("/_mapping/field/{fields}")),
            }
        }
        "indices.validate_query" => {
            let method = if raw_body.is_some() { "POST" } else { "GET" };
            match take(&mut params, "index") {
                Some(idx) => (method, format!("/{idx}/_validate/query")),
                None => (method, "/_validate/query".to_owned()),
            }
        }
        "indices.upgrade" => match take(&mut params, "index") {
            Some(idx) => ("POST", format!("/{idx}/_upgrade")),
            None => ("POST", "/_upgrade".to_owned()),
        },
        "indices.get_upgrade" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/{idx}/_upgrade")),
            None => ("GET", "/_upgrade".to_owned()),
        },
        // templates, aliases & data streams
        "cluster.put_component_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("PUT", format!("/_component_template/{name}"))
        }
        "cluster.get_component_template" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_component_template/{name}")),
            None => ("GET", "/_component_template".to_owned()),
        },
        "cluster.delete_component_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("DELETE", format!("/_component_template/{name}"))
        }
        "cluster.exists_component_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("HEAD", format!("/_component_template/{name}"))
        }
        "indices.put_index_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("PUT", format!("/_index_template/{name}"))
        }
        "indices.get_index_template" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_index_template/{name}")),
            None => ("GET", "/_index_template".to_owned()),
        },
        "indices.delete_index_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("DELETE", format!("/_index_template/{name}"))
        }
        "indices.exists_index_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("HEAD", format!("/_index_template/{name}"))
        }
        "indices.simulate_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("POST", format!("/_index_template/_simulate/{name}"))
        }
        "indices.simulate_index_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("POST", format!("/_index_template/_simulate_index/{name}"))
        }
        "indices.put_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("PUT", format!("/_template/{name}"))
        }
        "indices.get_template" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_template/{name}")),
            None => ("GET", "/_template".to_owned()),
        },
        "indices.delete_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("DELETE", format!("/_template/{name}"))
        }
        "indices.exists_template" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("HEAD", format!("/_template/{name}"))
        }
        "indices.update_aliases" => ("POST", "/_aliases".to_owned()),
        "indices.put_alias" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            match take(&mut params, "index") {
                Some(idx) => ("PUT", format!("/{idx}/_alias/{name}")),
                None => ("PUT", format!("/_alias/{name}")),
            }
        }
        "indices.get_alias" => match (take(&mut params, "index"), take(&mut params, "name")) {
            (Some(idx), Some(name)) => ("GET", format!("/{idx}/_alias/{name}")),
            (Some(idx), None) => ("GET", format!("/{idx}/_alias")),
            (None, Some(name)) => ("GET", format!("/_alias/{name}")),
            (None, None) => ("GET", "/_alias".to_owned()),
        },
        "indices.delete_alias" => {
            let idx = req_idx(&mut params)?;
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("DELETE", format!("/{idx}/_alias/{name}"))
        }
        "indices.exists_alias" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            match take(&mut params, "index") {
                Some(idx) => ("HEAD", format!("/{idx}/_alias/{name}")),
                None => ("HEAD", format!("/_alias/{name}")),
            }
        }
        "indices.create_data_stream" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("PUT", format!("/_data_stream/{name}"))
        }
        "indices.get_data_stream" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_data_stream/{name}")),
            None => ("GET", "/_data_stream".to_owned()),
        },
        "indices.delete_data_stream" => {
            let name = take(&mut params, "name")
                .ok_or_else(|| "missing required parameter `name`".to_owned())?;
            ("DELETE", format!("/_data_stream/{name}"))
        }
        "indices.data_streams_stats" => match take(&mut params, "name") {
            Some(name) => ("GET", format!("/_data_stream/{name}/_stats")),
            None => ("GET", "/_data_stream/_stats".to_owned()),
        },
        "indices.rollover" => {
            let alias = take(&mut params, "alias")
                .ok_or_else(|| "missing required parameter `alias`".to_owned())?;
            match take(&mut params, "new_index") {
                Some(new_idx) => ("POST", format!("/{alias}/_rollover/{new_idx}")),
                None => ("POST", format!("/{alias}/_rollover")),
            }
        }
        // ingest pipelines
        "ingest.put_pipeline" => {
            let id = req_id(&mut params)?;
            ("PUT", format!("/_ingest/pipeline/{id}"))
        }
        "ingest.get_pipeline" => match take(&mut params, "id") {
            Some(id) => ("GET", format!("/_ingest/pipeline/{id}")),
            None => ("GET", "/_ingest/pipeline".to_owned()),
        },
        "ingest.delete_pipeline" => {
            let id = req_id(&mut params)?;
            ("DELETE", format!("/_ingest/pipeline/{id}"))
        }
        "ingest.simulate" => match take(&mut params, "id") {
            Some(id) => ("POST", format!("/_ingest/pipeline/{id}/_simulate")),
            None => ("POST", "/_ingest/pipeline/_simulate".to_owned()),
        },
        "ingest.processor_grok" => ("GET", "/_ingest/processor/grok".to_owned()),
        "cluster.health" => match take(&mut params, "index") {
            Some(idx) => ("GET", format!("/_cluster/health/{idx}")),
            None => ("GET", "/_cluster/health".to_owned()),
        },
        "cluster.get_settings" => ("GET", "/_cluster/settings".to_owned()),
        "cluster.put_settings" => ("PUT", "/_cluster/settings".to_owned()),
        "cluster.stats" => match take(&mut params, "node_id") {
            Some(node_id) => ("GET", format!("/_cluster/stats/nodes/{node_id}")),
            None => ("GET", "/_cluster/stats".to_owned()),
        },
        "nodes.info" => match (take(&mut params, "node_id"), take(&mut params, "metric")) {
            (Some(nid), Some(metric)) => ("GET", format!("/_nodes/{nid}/{metric}")),
            (Some(nid), None) => ("GET", format!("/_nodes/{nid}")),
            (None, Some(metric)) => ("GET", format!("/_nodes/{metric}")),
            (None, None) => ("GET", "/_nodes".to_owned()),
        },
        "nodes.stats" => match (take(&mut params, "node_id"), take(&mut params, "metric")) {
            (Some(nid), Some(metric)) => ("GET", format!("/_nodes/{nid}/stats/{metric}")),
            (Some(nid), None) => ("GET", format!("/_nodes/{nid}/stats")),
            (None, Some(metric)) => ("GET", format!("/_nodes/stats/{metric}")),
            (None, None) => ("GET", "/_nodes/stats".to_owned()),
        },
        other => {
            return Err(format!("unsupported classic operation `{other}`"));
        }
    };

    let mut headers: Vec<(String, String)> = raw_headers
        .iter()
        .map(|(k, v)| (k.clone(), substitute_vars(v, stash)))
        .collect();

    let is_ndjson_op = matches!(operation, "bulk" | "msearch");
    let body = if let Some(b) = raw_body {
        let sub = substitute_json(b, stash);
        if is_ndjson_op {
            let text = match sub {
                Value::Array(lines) => {
                    let mut out = String::new();
                    for item in lines {
                        match item {
                            Value::String(s) => out.push_str(&s),
                            other => {
                                out.push_str(&serde_json::to_string(&other).unwrap_or_default());
                            }
                        }
                        out.push('\n');
                    }
                    out
                }
                Value::String(s) => {
                    if s.ends_with('\n') {
                        s
                    } else {
                        format!("{s}\n")
                    }
                }
                other => format!("{}\n", serde_json::to_string(&other).unwrap_or_default()),
            };
            if !headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            {
                headers.push(("Content-Type".to_owned(), "application/x-ndjson".to_owned()));
            }
            Some(text.into_bytes())
        } else {
            let text = match sub {
                Value::String(s) => s,
                other => serde_json::to_string(&other).unwrap_or_default(),
            };
            Some(text.into_bytes())
        }
    } else {
        None
    };

    let query: Vec<(String, String)> = params.into_iter().collect();

    Ok(HttpRequest {
        method: method.to_owned(),
        path,
        query,
        headers,
        body,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_classic_suite_with_setup_teardown_and_assertions() {
        let yaml = r#"
---
setup:
  - do:
      indices.create:
        index: books
---
"index and match":
  - do:
      index:
        index: books
        id: "1"
        body:
          title: "Rust"
  - match: { _id: "1", result: created }
  - set: { _id: saved_id }
  - do:
      get:
        index: books
        id: $saved_id
  - is_true: found
---
teardown:
  - do:
      indices.delete:
        index: books
"#;
        let suite = parse_classic_suite(yaml).expect("parse classic suite");
        assert_eq!(suite.setup.len(), 1);
        assert_eq!(suite.teardown.len(), 1);
        assert_eq!(suite.tests.len(), 1);
        assert_eq!(suite.tests[0].name, "index and match");
    }

    #[test]
    fn maps_bulk_array_body_to_ndjson() {
        let body = json!([
            { "index": { "_index": "books", "_id": "1" } },
            { "title": "one" }
        ]);
        let req =
            build_classic_request("bulk", &BTreeMap::new(), &[], Some(&body), &BTreeMap::new())
                .expect("build bulk");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/_bulk");
        let ct = req
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str());
        assert_eq!(ct, Some("application/x-ndjson"));
        let text = String::from_utf8(req.body.unwrap()).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn matches_catch_keywords_codes_and_regex() {
        let resp = HttpResponse {
            status: 404,
            headers: Vec::new(),
            body: br#"{"error":{"type":"index_not_found_exception","reason":"no such index"}}"#
                .to_vec(),
        };
        assert!(matches_catch("missing", &resp));
        assert!(matches_catch("404", &resp));
        assert!(matches_catch("/index_not_found/", &resp));
        assert!(!matches_catch("conflict", &resp));
    }
}
