//! `opensearch-api-specification/tests/default/*.yml` story parser and executor.
//!
//! Supports `description`, `prologues`, `epilogues`, `chapters` (with `synopsis`, `path`,
//! `method`, `parameters`, `headers`, `payload`, `status`, `response`, `stash`, `warnings`),
//! and `${var}` / `$var` variable substitution.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::client::{ConformanceHttpClient, HttpRequest};
use crate::matcher::{assert_match, json_get_path, substitute_json, substitute_vars};
use crate::yaml::{YamlError, YamlValue, parse_yaml};

/// Parsed OpenAPI specification story suite (one `.yml` file).
#[derive(Debug, Clone)]
pub struct StorySuite {
    pub description: Option<String>,
    pub distributions: Option<String>,
    pub version: Option<String>,
    pub prologues: Vec<StoryChapter>,
    pub chapters: Vec<StoryChapter>,
    pub epilogues: Vec<StoryChapter>,
}

/// Single HTTP interaction within `prologues`, `chapters`, or `epilogues`.
#[derive(Debug, Clone)]
pub struct StoryChapter {
    pub synopsis: String,
    pub path: String,
    pub method: String,
    pub parameters: BTreeMap<String, Value>,
    pub headers: Vec<(String, String)>,
    pub payload: Option<Value>,
    pub expected_statuses: Vec<u16>,
    pub response_content_type: Option<String>,
    pub response_payload: Option<Value>,
    pub stash: BTreeMap<String, String>,
    pub warnings: Option<Value>,
}

/// Execution outcome for a single story chapter.
#[derive(Debug, Clone)]
pub struct StoryChapterOutcome {
    pub synopsis: String,
    pub skipped: bool,
    pub skip_reason: Option<String>,
    pub error: Option<String>,
}

/// Parses an `opensearch-api-specification` story YAML string into a [`StorySuite`].
pub fn parse_story_suite(input: &str) -> Result<StorySuite, YamlError> {
    let doc = parse_yaml(input)?;
    let description = doc.get("description").map(YamlValue::to_param_string);
    let distributions = doc.get("distributions").map(YamlValue::to_param_string);
    let version = doc.get("version").map(YamlValue::to_param_string);

    let prologues = parse_chapters(doc.get("prologues"));
    let chapters = parse_chapters(doc.get("chapters"));
    let epilogues = parse_chapters(doc.get("epilogues"));

    Ok(StorySuite {
        description,
        distributions,
        version,
        prologues,
        chapters,
        epilogues,
    })
}

fn parse_chapters(node: Option<&YamlValue>) -> Vec<StoryChapter> {
    let Some(items) = node.and_then(YamlValue::as_seq) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let synopsis = item
            .get("synopsis")
            .map(YamlValue::to_param_string)
            .unwrap_or_else(|| format!("chapter_{idx}"));
        let path = item
            .get("path")
            .map(YamlValue::to_param_string)
            .unwrap_or_else(|| "/".to_owned());
        let method = item
            .get("method")
            .map(YamlValue::to_param_string)
            .unwrap_or_else(|| "GET".to_owned())
            .to_ascii_uppercase();

        let mut parameters = BTreeMap::new();
        if let Some(pmap) = item.get("parameters").and_then(YamlValue::as_map) {
            for (k, v) in pmap {
                parameters.insert(k.clone(), v.to_json_value());
            }
        }

        let mut headers = Vec::new();
        if let Some(hmap) = item.get("headers").and_then(YamlValue::as_map) {
            for (k, v) in hmap {
                headers.push((k.clone(), v.to_param_string()));
            }
        }

        let payload = item.get("payload").map(YamlValue::to_json_value);

        let mut expected_statuses = parse_status_list(item.get("status"));
        let mut response_content_type = None;
        let mut response_payload = None;

        if let Some(resp) = item.get("response") {
            if expected_statuses.is_empty() {
                expected_statuses = parse_status_list(resp.get("status"));
            }
            response_content_type = resp.get("content_type").map(YamlValue::to_param_string);
            response_payload = resp.get("payload").map(YamlValue::to_json_value);
        }

        let mut stash = BTreeMap::new();
        if let Some(smap) = item.get("stash").and_then(YamlValue::as_map) {
            for (var_name, json_path) in smap {
                stash.insert(var_name.clone(), json_path.to_param_string());
            }
        }

        let warnings = item.get("warnings").map(YamlValue::to_json_value);

        out.push(StoryChapter {
            synopsis,
            path,
            method,
            parameters,
            headers,
            payload,
            expected_statuses,
            response_content_type,
            response_payload,
            stash,
            warnings,
        });
    }
    out
}

fn parse_status_list(node: Option<&YamlValue>) -> Vec<u16> {
    match node {
        Some(YamlValue::Int(i)) if *i >= 0 && *i <= u16::MAX as i64 => vec![*i as u16],
        Some(YamlValue::Seq(seq)) => seq
            .iter()
            .filter_map(|v| v.as_i64())
            .filter(|i| *i >= 0 && *i <= u16::MAX as i64)
            .map(|i| i as u16)
            .collect(),
        Some(YamlValue::String(s)) => s.parse::<u16>().into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Executes a [`StorySuite`] (`prologues` -> `chapters` -> `epilogues` always).
pub async fn run_story_suite(
    client: &ConformanceHttpClient,
    suite: &StorySuite,
) -> Vec<StoryChapterOutcome> {
    let mut stash: BTreeMap<String, Value> = BTreeMap::new();
    let mut outcomes = Vec::with_capacity(suite.chapters.len());

    // Run prologues first.
    let mut prologue_err: Option<String> = None;
    for chapter in &suite.prologues {
        if let Err(err) = execute_chapter(client, chapter, &mut stash).await {
            prologue_err = Some(format!("prologue `{}` failed: {err}", chapter.synopsis));
            break;
        }
    }

    if let Some(err) = prologue_err {
        for chapter in &suite.chapters {
            outcomes.push(StoryChapterOutcome {
                synopsis: chapter.synopsis.clone(),
                skipped: false,
                skip_reason: None,
                error: Some(err.clone()),
            });
        }
    } else {
        for chapter in &suite.chapters {
            let error = execute_chapter(client, chapter, &mut stash).await.err();
            outcomes.push(StoryChapterOutcome {
                synopsis: chapter.synopsis.clone(),
                skipped: false,
                skip_reason: None,
                error,
            });
        }
    }

    // Always run epilogues best-effort for deterministic cleanup.
    for chapter in &suite.epilogues {
        let _ = execute_chapter(client, chapter, &mut stash).await;
    }

    outcomes
}

async fn execute_chapter(
    client: &ConformanceHttpClient,
    chapter: &StoryChapter,
    stash: &mut BTreeMap<String, Value>,
) -> Result<(), String> {
    let mut path = substitute_vars(&chapter.path, stash);
    let mut query: Vec<(String, String)> = Vec::new();

    for (k, v) in &chapter.parameters {
        let sub = substitute_json(v, stash);
        let val_str = match sub {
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
        let placeholder = format!("{{{k}}}");
        if path.contains(&placeholder) {
            path = path.replace(&placeholder, &val_str);
        } else {
            query.push((k.clone(), val_str));
        }
    }

    let mut headers: Vec<(String, String)> = chapter
        .headers
        .iter()
        .map(|(k, v)| (k.clone(), substitute_vars(v, stash)))
        .collect();

    let path_only = path.split('?').next().unwrap_or(&path);
    let is_ndjson = path_only.ends_with("/_bulk") || path_only.ends_with("/_msearch");
    let body = if let Some(payload) = &chapter.payload {
        let sub = substitute_json(payload, stash);
        if is_ndjson {
            let text = match sub {
                Value::Array(items) => {
                    let mut out = String::new();
                    for item in items {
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

    let req = HttpRequest {
        method: chapter.method.clone(),
        path,
        query,
        headers,
        body,
    };

    let resp = client
        .send(&req)
        .await
        .map_err(|e| format!("chapter `{}` HTTP error: {e}", chapter.synopsis))?;

    if !chapter.expected_statuses.is_empty() {
        if !chapter.expected_statuses.contains(&resp.status) {
            return Err(format!(
                "expected status {:?}, got HTTP {} body: {}",
                chapter.expected_statuses,
                resp.status,
                resp.body_text()
            ));
        }
    } else if resp.status >= 400 {
        return Err(format!(
            "unexpected HTTP {} body: {}",
            resp.status,
            resp.body_text()
        ));
    }

    if let Some(expected_ct) = &chapter.response_content_type {
        let actual_ct = resp.header("content-type").unwrap_or("");
        if !actual_ct
            .to_ascii_lowercase()
            .contains(&expected_ct.to_ascii_lowercase())
        {
            return Err(format!(
                "content-type mismatch: expected `{expected_ct}`, got `{actual_ct}`"
            ));
        }
    }

    if let Some(expected_payload) = &chapter.response_payload {
        let json = resp
            .body_json()
            .ok_or_else(|| format!("expected JSON response payload, got: {}", resp.body_text()))?;
        let sub_expected = substitute_json(expected_payload, stash);
        assert_match(&json, &sub_expected, "")?;
    }

    if !chapter.stash.is_empty() {
        let json = resp
            .body_json()
            .ok_or_else(|| "cannot stash from non-JSON response".to_owned())?;
        for (var_name, path) in &chapter.stash {
            let val = json_get_path(&json, path)
                .ok_or_else(|| format!("stash `{var_name}` path `{path}` not found"))?;
            stash.insert(var_name.clone(), val.clone());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_story_suite_with_prologues_chapters_epilogues() {
        let yaml = r#"
description: Verify document lifecycle story
prologues:
  - path: /{index}
    method: PUT
    parameters:
      index: story_idx
    status: 200
chapters:
  - synopsis: Index a document
    path: /{index}/_doc/1
    method: PUT
    parameters:
      index: story_idx
    payload:
      title: Hello
    response:
      status: 201
      content_type: application/json
      payload:
        result: created
    stash:
      doc_id: _id
  - synopsis: Retrieve stashed document
    path: /story_idx/_doc/${doc_id}
    method: GET
    response:
      status: [200]
      payload:
        found: true
epilogues:
  - path: /story_idx
    method: DELETE
"#;
        let suite = parse_story_suite(yaml).expect("parse story suite");
        assert_eq!(
            suite.description.as_deref(),
            Some("Verify document lifecycle story")
        );
        assert_eq!(suite.prologues.len(), 1);
        assert_eq!(suite.chapters.len(), 2);
        assert_eq!(suite.epilogues.len(), 1);
        assert_eq!(suite.chapters[0].expected_statuses, vec![201]);
        assert_eq!(
            suite.chapters[0].stash.get("doc_id").map(String::as_str),
            Some("_id")
        );
    }
}
