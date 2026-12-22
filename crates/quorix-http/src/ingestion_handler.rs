//! HTTP handlers for all 3 OpenSearch 3.10.1 `ingestion.*` operation groups:
//! `POST /{index}/ingestion/_pause`, `POST /{index}/ingestion/_resume`, and
//! `GET /{index}/ingestion/_state`.
//!
//! Request bodies are parsed through the zero-DOM arena SAX parser (`parse_document_dedup`) and
//! responses are streamed via `json_out` writers.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_cluster::{PointerInitReset, PullIngestionSink, ShardIngestionState};
use quorix_common::{BoxFuture, QuorixError, QuorixResult};

use crate::engine::{SingleNodeEngine, WriteOptions};
use crate::json_out::write_dedup_object;
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};
use crate::sax::{ArenaValue, DocArenaPool, SourceCodecPath, parse_document_dedup};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

/// Dispatches the 3 `ingestion.*` operation groups.
pub(crate) async fn dispatch_ingestion(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "ingestion.pause" => Some(op_pause(engine, ctx).await),
        "ingestion.resume" => Some(op_resume(engine, ctx).await),
        "ingestion.get_state" => Some(op_state(engine, ctx)),
        _ => None,
    }
}

/// Engine-backed [`PullIngestionSink`] that canonicalizes NDJSON document payloads with the
/// zero-DOM arena parser and indexes them through [`SingleNodeEngine`].
#[derive(Debug)]
pub(crate) struct EngineIngestSink {
    engine: Weak<SingleNodeEngine>,
}

impl EngineIngestSink {
    fn new(engine: &Arc<SingleNodeEngine>) -> Self {
        Self {
            engine: Arc::downgrade(engine),
        }
    }
}

pub(crate) fn engine_ingest_sink(engine: &Arc<SingleNodeEngine>) -> Arc<dyn PullIngestionSink> {
    Arc::new(EngineIngestSink::new(engine))
}

impl PullIngestionSink for EngineIngestSink {
    fn ingest_document<'a>(
        &'a self,
        index_name: &'a str,
        _shard_id: u32,
        payload: &'a [u8],
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move {
            let engine = self.engine.upgrade().ok_or_else(|| QuorixError::Internal {
                reason: "pull ingestion engine has been dropped".to_owned(),
                caused_by: None,
            })?;
            let mut pool = DocArenaPool::new();
            let parsed = parse_document_dedup(payload, &mut pool)?;
            let id = extract_document_id(&parsed.root);
            let canonical = match parsed.codec_path {
                SourceCodecPath::RawUtf8ZeroReencode { bytes, .. } => bytes.to_vec(),
                SourceCodecPath::ReencodeRequired { .. } => {
                    let mut out = Vec::with_capacity(payload.len());
                    write_dedup_object(&mut out, &parsed.root);
                    out
                }
            };
            let opts = WriteOptions::default();
            engine.index_doc_canonical_by_name(index_name, id.as_deref(), &canonical, &opts)?;
            Ok(())
        })
    }
}

fn extract_document_id(root: &crate::sax::DedupObject<'_>) -> Option<String> {
    root.get("_id")
        .or_else(|| root.get("id"))
        .and_then(ArenaValue::as_str)
        .map(str::to_owned)
}

fn required_index(ctx: &HttpRequestContext) -> QuorixResult<String> {
    ctx.matched
        .param("index")
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing required path parameter [index]".to_owned(),
        })
}

fn ensure_index_exists(engine: &SingleNodeEngine, index: &str) -> QuorixResult<()> {
    if engine.exists_index(index) {
        Ok(())
    } else {
        Err(QuorixError::IndexNotFound {
            index: index.to_owned(),
            index_uuid: None,
        })
    }
}

fn write_shard_state(out: &mut Vec<u8>, state: &ShardIngestionState) {
    out.push(b'{');
    write_key(out, "shard");
    write_u64(out, u64::from(state.shard_id));
    out.push(b',');
    write_key(out, "poller_state");
    write_json_str(out, state.poller_state.as_str());
    out.push(b',');
    write_key(out, "error_policy");
    write_json_str(out, state.error_policy.as_str());
    out.push(b',');
    write_key(out, "poller_paused");
    write_bool(out, state.poller_paused);
    out.push(b',');
    write_key(out, "poller_message");
    write_json_str(out, &state.poller_message);
    out.push(b',');
    write_key(out, "write_block_enabled");
    write_bool(out, state.write_block_enabled);
    out.push(b'}');
}

fn write_ingestion_state_map(out: &mut Vec<u8>, index: &str, states: &[ShardIngestionState]) {
    out.push(b'{');
    write_key(out, index);
    out.push(b'[');
    for (i, state) in states.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_shard_state(out, state);
    }
    out.extend_from_slice(b"]}");
}

fn parse_u64_value(mode: &str, value: Option<&str>) -> QuorixResult<u64> {
    let raw = value.ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("reset mode [{mode}] requires a value"),
    })?;
    raw.trim()
        .parse::<u64>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("failed to parse reset value [{raw}] as unsigned integer"),
        })
}

fn parse_reset_settings(body: &[u8]) -> QuorixResult<BTreeMap<u32, PointerInitReset>> {
    let mut resets = BTreeMap::new();
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Ok(resets);
    }
    let mut pool = DocArenaPool::new();
    let parsed = parse_document_dedup(trimmed, &mut pool)?;
    let Some(value) = parsed.root.get("reset_settings") else {
        return Ok(resets);
    };
    let ArenaValue::Array(items) = value else {
        if value.is_null() {
            return Ok(resets);
        }
        return Err(QuorixError::IllegalArgument {
            reason: "reset_settings must be an array".to_owned(),
        });
    };
    for item in items.iter() {
        let ArenaValue::Object(obj) = item else {
            return Err(QuorixError::IllegalArgument {
                reason: "reset_settings entries must be objects".to_owned(),
            });
        };
        let shard = match obj.get("shard").or_else(|| obj.get("shard_id")) {
            None | Some(ArenaValue::Null) => 0u32,
            Some(ArenaValue::Number(number)) => {
                let value = number
                    .as_u64()
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "reset_settings shard must be a non-negative integer".to_owned(),
                    })?;
                u32::try_from(value).map_err(|_| QuorixError::IllegalArgument {
                    reason: "reset_settings shard exceeds u32 range".to_owned(),
                })?
            }
            Some(_) => {
                return Err(QuorixError::IllegalArgument {
                    reason: "reset_settings shard must be a non-negative integer".to_owned(),
                });
            }
        };
        let mode = match obj.get("mode") {
            Some(ArenaValue::Str(mode)) => *mode,
            _ => {
                return Err(QuorixError::IllegalArgument {
                    reason: "reset_settings mode must be a string".to_owned(),
                });
            }
        };
        let value = match obj.get("value") {
            None | Some(ArenaValue::Null) => None,
            Some(ArenaValue::Str(raw)) => Some(*raw),
            Some(ArenaValue::Number(number)) => Some(number.as_raw_str()),
            Some(_) => {
                return Err(QuorixError::IllegalArgument {
                    reason: "reset_settings value must be a string or number".to_owned(),
                });
            }
        };
        let reset = match mode {
            "earliest" | "reset_by_earliest" => PointerInitReset::Earliest,
            "latest" | "reset_by_latest" => PointerInitReset::Latest,
            "offset" | "reset_by_offset" | "rewind_by_offset" => {
                PointerInitReset::ResetByOffset(parse_u64_value(mode, value)?)
            }
            "timestamp" | "reset_by_timestamp" | "rewind_by_timestamp" => {
                PointerInitReset::ResetByTimestamp(parse_u64_value(mode, value)?)
            }
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unsupported reset mode [{other}]"),
                });
            }
        };
        resets.insert(shard, reset);
    }
    Ok(resets)
}

fn parse_non_negative_usize(
    extra: &BTreeMap<String, String>,
    name: &str,
) -> QuorixResult<Option<usize>> {
    match extra.get(name).map(String::as_str) {
        None | Some("") => Ok(None),
        Some(raw) => raw
            .parse::<usize>()
            .map(Some)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("failed to parse value [{raw}] for parameter [{name}]"),
            }),
    }
}

async fn op_pause(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_index(ctx)?;
    engine.fail_destructive(&index)?;
    ensure_index_exists(engine, &index)?;
    let states = engine.pause_pull_ingestion(&index).await?;
    let mut out = Vec::with_capacity(128 + states.len() * 160);
    out.extend_from_slice(
        b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"ingestion_state\":",
    );
    write_ingestion_state_map(&mut out, &index, &states);
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

async fn op_resume(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_index(ctx)?;
    engine.fail_destructive(&index)?;
    ensure_index_exists(engine, &index)?;
    let resets = parse_reset_settings(&ctx.effective_body)?;
    let states = engine.resume_pull_ingestion(&index, &resets).await?;
    let mut out = Vec::with_capacity(128 + states.len() * 160);
    out.extend_from_slice(
        b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"ingestion_state\":",
    );
    write_ingestion_state_map(&mut out, &index, &states);
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

fn op_state(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_index(ctx)?;
    ensure_index_exists(engine, &index)?;
    let all_states = engine.pull_ingestion_state(&index);
    let size = parse_non_negative_usize(&ctx.query.extra, "size")?;
    let token = match ctx.query.extra.get("next_page_token") {
        None => None,
        Some(raw) if raw.is_empty() => None,
        Some(raw) => Some(
            raw.parse::<usize>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("invalid next_page_token [{raw}]"),
                })?,
        ),
    };
    let total_shards = all_states.len();
    let (page, next_token) = if let Some(size) = size {
        let page_size = size.max(1);
        let start = token.unwrap_or(0).min(all_states.len());
        let end = start.saturating_add(page_size).min(all_states.len());
        let next = (end < all_states.len()).then(|| end.to_string());
        (all_states[start..end].to_vec(), next)
    } else {
        (all_states, None)
    };
    let mut out = Vec::with_capacity(192 + page.len() * 160);
    out.extend_from_slice(b"{\"_shards\":{\"total\":");
    write_u64(&mut out, total_shards as u64);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, total_shards as u64);
    out.extend_from_slice(b",\"failed\":0},\"ingestion_state\":");
    write_ingestion_state_map(&mut out, &index, &page);
    if let Some(token) = next_token {
        out.push(b',');
        write_key(&mut out, "next_page_token");
        write_json_str(&mut out, &token);
    }
    out.push(b'}');
    Ok(json_response(StatusCode::OK, Bytes::from(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reset_settings_modes() {
        let body = br#"{"reset_settings":[
            {"shard":0,"mode":"earliest"},
            {"shard":1,"mode":"latest"},
            {"shard":2,"mode":"offset","value":"42"},
            {"shard":3,"mode":"rewind_by_offset","value":7},
            {"shard":4,"mode":"timestamp","value":"1700000000000"}
        ]}"#;
        let resets = parse_reset_settings(body).expect("parse reset settings");
        assert_eq!(resets.get(&0), Some(&PointerInitReset::Earliest));
        assert_eq!(resets.get(&1), Some(&PointerInitReset::Latest));
        assert_eq!(resets.get(&2), Some(&PointerInitReset::ResetByOffset(42)));
        assert_eq!(resets.get(&3), Some(&PointerInitReset::ResetByOffset(7)));
        assert_eq!(
            resets.get(&4),
            Some(&PointerInitReset::ResetByTimestamp(1_700_000_000_000))
        );
    }

    #[test]
    fn empty_body_yields_no_resets() {
        assert!(parse_reset_settings(b"").expect("empty").is_empty());
        assert!(
            parse_reset_settings(b"{}")
                .expect("empty object")
                .is_empty()
        );
    }
}
