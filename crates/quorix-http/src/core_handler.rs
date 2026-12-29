//! Core HTTP handler: `info`, `index`, `create`, `get`, `exists`,
//! `get_source`, `exists_source`, `delete`, `update`, `bulk`, `bulk_stream`, `mget`, `search`,
//! `msearch`, and `count` over a real [`SingleNodeEngine`].
//!
//! Dispatch is keyed on the router's `operation_group`, so every Core route in the OpenAPI table
//! (including `/_bulk/stream`) lands here. Non-Core routes are delegated to a composable
//! fallback handler (the admin handler wraps this handler and supplies `indices` / `_cat` / `_cluster` /
//! `_nodes`); the default fallback answers `501 not_implemented_exception`.

pub(crate) mod steps;

pub(crate) use steps::HeldSearch;
pub use steps::{InnerSearch, Plan, Rendered, apply_response_pipeline, plan};

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use hyper::{Method, Response, StatusCode};
use quorix_common::FieldMapping;
use quorix_common::{
    BoxFuture, FieldType, OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, QuorixResult,
    RootCause, SecurityContext,
};
use quorix_index::{ConcurrencyCheck, VersionType};
use quorix_query::{Query, RangeBound, RangeValue, moment};
use quorix_search::{SearchRequest, SourceFilter, SourceProjector};

use crate::doc_reads::{
    ReadParams, hides_source, source_param_given, stored_field_names, stored_fields_json,
};
use crate::engine::{
    DocSnapshot, RefreshPolicy, SearchScope, SingleNodeEngine, UpdateRequest, WriteOptions,
    WriteOutcome, WriteResult,
};
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{
    write_arena_value, write_bool, write_json_str, write_key, write_quorix_error, write_u64,
};
use crate::sax::{
    ArenaValue, BulkOp, DocArenaPool, parse_bulk_ndjson_framed, parse_document_dedup,
};
use crate::search_dsl::{
    ParsedSearch, TopHitKey, TopHitsExtras, apply_typed_keys_to_aggregations,
    enrich_top_hits_in_aggregations, inject_top_hits_index_in_aggregations,
    parse_count_request_with_limit, parse_msearch_items, parse_search_request_with_limit,
    source_filter_from_params, write_count_response, write_hits, write_msearch_error,
    write_search_response,
};
use crate::server::{
    FullBytesBody, HttpHandler, HttpRequestContext, error_envelope_response, error_response,
    json_response,
};

/// Fallback handler answering `501 not_implemented_exception` for non-Core routes.
#[derive(Debug, Clone, Copy, Default)]
pub struct NotImplementedHandler;

impl HttpHandler for NotImplementedHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        Box::pin(async move {
            let reason = format!(
                "no implementation for [{}] {} (operation [{}])",
                ctx.method,
                ctx.uri.path(),
                ctx.matched.route.operation_id
            );
            let envelope = OpenSearchErrorEnvelope {
                error: OpenSearchErrorBody::from_root_cause(
                    RootCause::new("not_implemented_exception", reason),
                    None,
                ),
                status: StatusCode::NOT_IMPLEMENTED.as_u16(),
            };
            error_envelope_response(&envelope)
        })
    }
}

/// Core handler over a [`SingleNodeEngine`], composable with a `fallback` handler.
pub struct CoreHttpHandler<F = NotImplementedHandler> {
    engine: Arc<SingleNodeEngine>,
    info: NodeHandshakeInfo,
    fallback: F,
}

impl<F> std::fmt::Debug for CoreHttpHandler<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoreHttpHandler")
            .field("engine", &self.engine)
            .finish_non_exhaustive()
    }
}

impl CoreHttpHandler<NotImplementedHandler> {
    /// Creates a Core handler whose non-Core routes answer `501`.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, info: NodeHandshakeInfo) -> Self {
        Self {
            engine,
            info,
            fallback: NotImplementedHandler,
        }
    }
}

impl<F> CoreHttpHandler<F> {
    /// Creates a Core handler delegating every non-Core route to `fallback`.
    #[must_use]
    pub const fn with_fallback(
        engine: Arc<SingleNodeEngine>,
        info: NodeHandshakeInfo,
        fallback: F,
    ) -> Self {
        Self {
            engine,
            info,
            fallback,
        }
    }

    /// Returns the backing engine.
    #[must_use]
    pub const fn engine(&self) -> &Arc<SingleNodeEngine> {
        &self.engine
    }
}

type Resp = Response<FullBytesBody>;

async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
where
    T: Send + 'static,
    Fun: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(move || {
        let out = f();
        if quorix_common::memory_trim::pressure_active()
            && quorix_common::memory_trim::collect_requested()
        {
            quorix_common::memory_trim::run_requested_collect();
        }
        out
    })
    .await
    {
        Ok(res) => res,
        Err(err) => Err(QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        }),
    }
}

async fn await_bulk_memory_pressure(engine: &Arc<SingleNodeEngine>) -> QuorixResult<()> {
    use crate::engine::MemoryPressureAction;
    if engine.sample_bulk_memory_pressure(false).0 == quorix_common::MemoryPressureLevel::Normal
        || !engine.has_freeable_write_memory()
    {
        return Ok(());
    }
    let _waiter = engine.try_acquire_pressure_waiter()?;
    #[cfg(test)]
    if let Some(mut rx) = engine.test_pressure_gate() {
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
        return Ok(());
    }
    let deadline = Instant::now() + std::time::Duration::from_millis(2_000);
    let tokio_deadline = tokio::time::Instant::from_std(deadline);
    let mut flush_attempts = 0usize;
    loop {
        let max_flushes = if flush_attempts < 8 {
            flush_attempts += 1;
            2
        } else {
            0
        };
        let eng = Arc::clone(engine);
        let action = match tokio::time::timeout_at(
            tokio_deadline,
            blocking(move || Ok(eng.check_bulk_memory_pressure_once(max_flushes))),
        )
        .await
        {
            Ok(res) => res?,
            Err(_elapsed) => {
                let (_, used, limit) = engine.sample_bulk_memory_pressure(false);
                return Err(QuorixError::RejectedExecution {
                    reason: format!(
                        "real memory pressure exceeded hard limit ({used}/{limit} bytes); retry bulk request"
                    ),
                });
            }
        };
        match action {
            MemoryPressureAction::Proceed => return Ok(()),
            MemoryPressureAction::Pace(dur) => {
                if !dur.is_zero() {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    tokio::time::sleep(dur.min(remaining)).await;
                }
                return Ok(());
            }
            MemoryPressureAction::WaitHard { used, limit } => {
                if Instant::now() >= deadline {
                    return Err(QuorixError::RejectedExecution {
                        reason: format!(
                            "real memory pressure exceeded hard limit ({used}/{limit} bytes); retry bulk request"
                        ),
                    });
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                tokio::time::sleep(remaining.min(std::time::Duration::from_millis(25))).await;
            }
        }
    }
}

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
}

fn empty(status: StatusCode) -> Resp {
    json_response(status, Bytes::new())
}

pub(crate) fn param_bool(
    params: &BTreeMap<String, String>,
    name: &str,
    default: bool,
) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
            ),
        }),
    }
}

fn param_num<T: std::str::FromStr>(
    params: &BTreeMap<String, String>,
    name: &str,
) -> QuorixResult<Option<T>> {
    match params.get(name) {
        None => Ok(None),
        Some(raw) => raw
            .parse::<T>()
            .map(Some)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("Failed to parse parameter [{name}] with value [{raw}]"),
            }),
    }
}

fn write_options(
    params: &BTreeMap<String, String>,
    force_create: bool,
) -> QuorixResult<WriteOptions> {
    let create_only = match params.get("op_type").map(String::as_str) {
        None | Some("index") => force_create,
        Some("create") => true,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("opType must be 'create' or 'index', found: [{other}]"),
            });
        }
    };
    let version: Option<u64> = param_num(params, "version")?;
    let version_type = params.get("version_type").cloned();
    if create_only {
        let invalid = |msg: &str| QuorixError::ActionRequestValidation {
            reason: format!("Validation Failed: 1: {msg};"),
        };
        if !matches!(version_type.as_deref(), None | Some("internal")) {
            return Err(invalid(
                "create operations only support internal versioning. use index instead",
            ));
        }
        if version.is_some() {
            return Err(invalid(
                "create operations do not support explicit versions. use index instead",
            ));
        }
    }
    if version.is_some() && matches!(version_type.as_deref(), None | Some("internal")) {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: internal versioning can not be used for optimistic concurrency control. Please use `if_seq_no` and `if_primary_term` instead;".to_owned(),
        });
    }
    Ok(WriteOptions {
        create_only,
        if_seq_no: param_num(params, "if_seq_no")?,
        if_primary_term: param_num(params, "if_primary_term")?,
        version,
        version_type,
        refresh: RefreshPolicy::parse(params.get("refresh").map(String::as_str))?,
        routing: params.get("routing").cloned(),
        pipeline: params.get("pipeline").cloned(),
        user: None,
        wait_for_active_shards: params.get("wait_for_active_shards").cloned(),
        timeout: request_timeout(params)?,
        require_alias: false,
        generated_id: false,
        pipeline_done: false,
        resize_copy_target: None,
    })
}

/// The `timeout` of a write request: how long it waits for the primary and for the active copies.
fn request_timeout(
    params: &std::collections::BTreeMap<String, String>,
) -> QuorixResult<Option<std::time::Duration>> {
    match params.get("timeout") {
        Some(raw) if !raw.is_empty() => crate::search_dsl::parse_timeout(raw),
        _ => Ok(None),
    }
}

/// Applies the source filter of a request to a document of the engine, which holds only what the
/// user may see.
pub(crate) fn project(filter: &SourceFilter, source: &Bytes) -> QuorixResult<Option<Bytes>> {
    match filter {
        SourceFilter::All => Ok(Some(source.clone())),
        SourceFilter::None => Ok(None),
        SourceFilter::Filtered { .. } => {
            SourceProjector::compile(filter, &SecurityContext::unrestricted())?.project(source)
        }
    }
}

/// Copies a write of `index` goes to: the primary and one per replica. A copy that is not
/// assigned is not a failure; it only does not count as successful.
fn copies_of(state: &quorix_common::ClusterState, index: &str) -> u64 {
    state
        .index_by_name(index)
        .map_or(1, |meta| 1 + u64::from(meta.settings.number_of_replicas))
}

/// Writes the `_shards` object of a write answer from the copies that took part. `copies` is
/// the configured number: copies that are not assigned count in the total.
fn write_shards(
    out: &mut Vec<u8>,
    index: &str,
    shard: u32,
    ack: &crate::replication::ShardAck,
    copies: u64,
) {
    out.extend_from_slice(b"\"_shards\":{\"total\":");
    write_u64(out, u64::from(ack.total).max(copies));
    out.extend_from_slice(b",\"successful\":");
    write_u64(out, u64::from(ack.successful));
    out.extend_from_slice(b",\"failed\":");
    write_u64(out, ack.failed.len() as u64);
    if !ack.failed.is_empty() {
        out.extend_from_slice(b",\"failures\":[");
        for (i, failure) in ack.failed.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.push(b'{');
            write_key(out, "_index");
            write_json_str(out, index);
            out.extend_from_slice(b",\"_shard\":");
            write_u64(out, u64::from(shard));
            out.push(b',');
            write_key(out, "_node");
            write_json_str(out, &failure.node);
            out.extend_from_slice(b",\"reason\":");
            let mut reason = Vec::new();
            write_quorix_error(&mut reason, &failure.error);
            out.extend_from_slice(&reason);
            out.extend_from_slice(b",\"primary\":");
            write_bool(out, failure.primary);
            out.push(b'}');
        }
        out.push(b']');
    }
    out.push(b'}');
}

fn write_write_outcome(out: &mut Vec<u8>, outcome: &WriteOutcome, total_copies: u64) {
    out.push(b'{');
    write_key(out, "_index");
    write_json_str(out, &outcome.index);
    out.push(b',');
    write_key(out, "_id");
    write_json_str(out, &outcome.id);
    out.extend_from_slice(b",\"_version\":");
    write_u64(out, outcome.version);
    out.extend_from_slice(b",\"result\":\"");
    out.extend_from_slice(outcome.result.as_str().as_bytes());
    out.extend_from_slice(b"\",");
    if outcome.result == WriteResult::Noop {
        out.extend_from_slice(b"\"_shards\":{\"total\":0,\"successful\":0,\"failed\":0}");
    } else {
        write_shards(
            out,
            &outcome.index,
            outcome.shard,
            &outcome.shards,
            total_copies,
        );
    }
    if outcome.forced_refresh {
        out.extend_from_slice(b",\"forced_refresh\":true");
    }
    out.extend_from_slice(b",\"_seq_no\":");
    crate::json_out::write_i64(out, outcome.seq_no);
    out.extend_from_slice(b",\"_primary_term\":");
    write_u64(out, outcome.primary_term);
    out.push(b'}');
}

fn status_of(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

pub(crate) fn write_get_doc(
    out: &mut Vec<u8>,
    snap: &DocSnapshot,
    source: Option<&Bytes>,
    fields: Option<&[u8]>,
) {
    out.push(b'{');
    write_key(out, "_index");
    write_json_str(out, &snap.index);
    out.push(b',');
    write_key(out, "_id");
    write_json_str(out, &snap.id);
    out.extend_from_slice(b",\"_version\":");
    write_u64(out, snap.version);
    out.extend_from_slice(b",\"_seq_no\":");
    crate::json_out::write_i64(out, snap.seq_no);
    out.extend_from_slice(b",\"_primary_term\":");
    write_u64(out, snap.primary_term);
    if let Some(routing) = &snap.routing {
        out.extend_from_slice(b",\"_routing\":");
        write_json_str(out, routing);
    }
    out.extend_from_slice(b",\"found\":true");
    if let Some(source) = source {
        out.extend_from_slice(b",\"_source\":");
        out.extend_from_slice(source);
    }
    if let Some(fields) = fields {
        out.extend_from_slice(b",\"fields\":");
        out.extend_from_slice(fields);
    }
    out.push(b'}');
}

pub(crate) fn write_missing_doc(out: &mut Vec<u8>, index: &str, id: &str) {
    out.push(b'{');
    write_key(out, "_index");
    write_json_str(out, index);
    out.push(b',');
    write_key(out, "_id");
    write_json_str(out, id);
    out.extend_from_slice(b",\"found\":false}");
}

// ---------------------------------------------------------------------------------------------
// Individual operation groups
// ---------------------------------------------------------------------------------------------

/// End of the message for a value that a `flat_object` field cannot hold.
const FLAT_OBJECT_TOKEN_ERROR: &str = "in flat_object field value";

impl<F> CoreHttpHandler<F> {
    async fn op_index(&self, ctx: &HttpRequestContext, force_create: bool) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        crate::remote_clusters::refuse_remote_write(&index)?;
        let id = ctx.matched.param("id").map(str::to_owned);
        let pipeline_done = ctx
            .headers
            .contains_key(crate::cluster_service::PIPELINE_DONE_HEADER);
        let generated_id = ctx
            .headers
            .contains_key(crate::cluster_service::GENERATED_ID_HEADER);
        let mut opts = WriteOptions {
            user: Some(ctx.security_context.clone()),
            generated_id,
            pipeline_done,
            ..write_options(&ctx.query.extra, force_create)?
        };
        // A pipeline can change the index: the engine checks the alias for the final index.
        if !pipeline_done
            && ctx
                .query
                .extra
                .get("pipeline")
                .is_some_and(|name| name != "_none")
        {
            opts.require_alias = param_bool(&ctx.query.extra, "require_alias", false)?;
        } else {
            crate::doc_checks::require_alias(&self.engine, &ctx.query.extra, &index)?;
        }
        if ctx.effective_body.trim_ascii().is_empty() {
            return Err(QuorixError::Parsing {
                reason: "request body is required".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        if ctx.effective_body.trim_ascii().first() != Some(&b'{') {
            return Err(QuorixError::MapperParsing {
                reason: "failed to parse".to_owned(),
                index: Some(index.clone()),
                caused_by: None,
            });
        }
        let engine = Arc::clone(&self.engine);
        let body = ctx.effective_body.clone();
        let index_for_err = index.clone();
        let outcome = blocking(move || engine.index_doc(&index, id.as_deref(), &body, &opts))
            .await
            .map_err(|err| match err {
                // A wrong value of a `flat_object` is a parsing exception of its own.
                QuorixError::Parsing { reason, .. }
                    if !reason.ends_with(FLAT_OBJECT_TOKEN_ERROR) =>
                {
                    let stripped = reason
                        .strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                        .unwrap_or(&reason);
                    QuorixError::MapperParsing {
                        reason: format!("failed to parse: {stripped}"),
                        index: Some(index_for_err),
                        caused_by: None,
                    }
                }
                other => other,
            })?;
        let mut out = Vec::with_capacity(192);
        let copies = copies_of(
            &self.engine.metadata_store().current_state(),
            &outcome.index,
        );
        write_write_outcome(&mut out, &outcome, copies);
        Ok(ok_json(status_of(outcome.http_status()), out))
    }

    async fn op_get(&self, ctx: &HttpRequestContext, head_only: bool) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        let id = required_param(ctx, "id")?;
        let params = &ctx.query.extra;
        let realtime = param_bool(params, "realtime", true)?;
        let refresh = param_bool(params, "refresh", false)?;
        let reads = ReadParams::from_params(params)?;
        let engine = Arc::clone(&self.engine);
        let (i2, d2) = (index.clone(), id.clone());
        let sec = ctx.security_context.clone();
        let engine2 = Arc::clone(&engine);
        let snap = blocking(move || {
            let mut reads = reads;
            reads.prepare(&engine, &i2, &d2)?;
            match engine.get_doc_with_routing(
                &i2,
                &d2,
                reads.routing.as_deref(),
                realtime,
                refresh,
                &sec,
            )? {
                Some(snap) => reads.visible(&engine, snap),
                None => Ok(None),
            }
        })
        .await?;
        if head_only {
            return Ok(empty(if snap.is_some() {
                StatusCode::OK
            } else {
                StatusCode::NOT_FOUND
            }));
        }
        let mut out = Vec::with_capacity(256);
        match snap {
            None => {
                write_missing_doc(&mut out, &index, &id);
                Ok(ok_json(StatusCode::NOT_FOUND, out))
            }
            Some(snap) => {
                let filter = source_filter_from_params(params, SourceFilter::All);
                let stored = stored_field_names(params);
                let projected = if hides_source(&stored, source_param_given(params))
                    || crate::doc_reads::source_hidden(&engine2, &snap.index)
                {
                    None
                } else {
                    match &filter {
                        SourceFilter::None => None,
                        f => project(f, &snap.source)?,
                    }
                };
                let fields = stored.as_deref().and_then(|names| {
                    let meta = engine2.get_index_metadata(&snap.index).ok()?;
                    stored_fields_json(&meta, &snap.source, names)
                });
                write_get_doc(&mut out, &snap, projected.as_ref(), fields.as_deref());
                Ok(ok_json(StatusCode::OK, out))
            }
        }
    }

    async fn op_get_source(&self, ctx: &HttpRequestContext, head_only: bool) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        let id = required_param(ctx, "id")?;
        let params = &ctx.query.extra;
        let realtime = param_bool(params, "realtime", true)?;
        let refresh = param_bool(params, "refresh", false)?;
        let reads = ReadParams::from_params(params)?;
        let engine = Arc::clone(&self.engine);
        let (i2, d2) = (index.clone(), id.clone());
        let sec = ctx.security_context.clone();
        let engine2 = Arc::clone(&engine);
        let snap = blocking(move || {
            let mut reads = reads;
            reads.prepare(&engine, &i2, &d2)?;
            match engine.get_doc_with_routing(
                &i2,
                &d2,
                reads.routing.as_deref(),
                realtime,
                refresh,
                &sec,
            )? {
                Some(snap) => reads.visible(&engine, snap),
                None => Ok(None),
            }
        })
        .await?;
        if let Some(found) = &snap
            && crate::doc_reads::source_hidden(&engine2, &found.index)
        {
            if head_only {
                return Ok(empty(StatusCode::NOT_FOUND));
            }
            return Err(QuorixError::ResourceNotFound {
                resource_type: "document".to_owned(),
                resource_id: id.clone(),
                reason: format!("Source not found [{index}]/[{id}]"),
            });
        }
        let Some(snap) = snap else {
            if head_only {
                return Ok(empty(StatusCode::NOT_FOUND));
            }
            return Err(QuorixError::ResourceNotFound {
                resource_type: "document".to_owned(),
                resource_id: id.clone(),
                reason: format!("Document not found [{index}]/[{id}]"),
            });
        };
        if head_only {
            return Ok(empty(StatusCode::OK));
        }
        let filter = source_filter_from_params(params, SourceFilter::All);
        let projected = project(&filter, &snap.source)?;
        Ok(json_response(
            StatusCode::OK,
            projected.unwrap_or_else(|| Bytes::from_static(b"{}")),
        ))
    }

    async fn op_delete(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        crate::remote_clusters::refuse_remote_write(&index)?;
        let id = required_param(ctx, "id")?;
        let opts = write_options(&ctx.query.extra, false)?;
        let engine = Arc::clone(&self.engine);
        let outcome = blocking(move || engine.delete_doc(&index, &id, &opts))
            .await
            .map_err(crate::doc_checks::missing_index_expression)?;
        let mut out = Vec::with_capacity(192);
        let copies = copies_of(
            &self.engine.metadata_store().current_state(),
            &outcome.index,
        );
        write_write_outcome(&mut out, &outcome, copies);
        Ok(ok_json(status_of(outcome.http_status()), out))
    }

    async fn op_update(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        crate::remote_clusters::refuse_remote_write(&index)?;
        let id = required_param(ctx, "id")?;
        let mut opts = write_options(&ctx.query.extra, false)?;
        opts.user = Some(ctx.security_context.clone());
        crate::doc_checks::require_alias(&self.engine, &ctx.query.extra, &index)?;
        let rewritten =
            crate::search_dsl::rewrite_stored_scripts(&self.engine, &ctx.effective_body)?;
        let update_body = rewritten.as_deref().unwrap_or(&ctx.effective_body);
        let (request, body_filter) = parse_update_body(update_body)?;
        let mut request = request;
        let explicit_retry = param_num(&ctx.query.extra, "retry_on_conflict")?;
        request.retry_on_conflict = explicit_retry.unwrap_or(0);
        request.retry_on_conflict_given = explicit_retry.is_some();
        crate::doc_checks::validate_conditional_update(&request, &opts)?;
        let filter = match body_filter {
            Some(f) => f,
            None => source_filter_from_params(&ctx.query.extra, SourceFilter::None),
        };
        let engine = Arc::clone(&self.engine);
        let (outcome, snapshot) =
            blocking(move || engine.update_doc(&index, &id, &request, &opts)).await?;
        let mut out = Vec::with_capacity(256);
        let copies = copies_of(
            &self.engine.metadata_store().current_state(),
            &outcome.index,
        );
        write_write_outcome(&mut out, &outcome, copies);
        if !matches!(filter, SourceFilter::None)
            && let Some(snap) = snapshot
            && let Some(source) = project(&filter, &snap.source)?
        {
            out.pop();
            out.extend_from_slice(b",\"get\":{\"_seq_no\":");
            crate::json_out::write_i64(&mut out, snap.seq_no);
            out.extend_from_slice(b",\"_primary_term\":");
            write_u64(&mut out, snap.primary_term);
            out.extend_from_slice(b",\"found\":true,\"_source\":");
            out.extend_from_slice(&source);
            out.extend_from_slice(b"}}");
        }
        Ok(ok_json(status_of(outcome.http_status()), out))
    }

    async fn op_bulk(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let default_index = ctx.matched.param("index").map(str::to_owned);
        if let Some(ref idx) = default_index {
            crate::remote_clusters::refuse_remote_write(idx)?;
        }
        let default_pipeline = ctx.query.extra.get("pipeline").cloned();
        let default_routing = ctx.query.extra.get("routing").cloned();
        let refresh = RefreshPolicy::parse(ctx.query.extra.get("refresh").map(String::as_str))?;
        let require_alias = param_bool(&ctx.query.extra, "require_alias", false)?;
        let wait_for_active_shards = ctx.query.extra.get("wait_for_active_shards").cloned();
        let timeout = request_timeout(&ctx.query.extra)?;
        let payload = ctx.effective_body.clone();
        if payload.trim_ascii().is_empty() {
            return Err(QuorixError::Parsing {
                reason: "request body is required".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let default_source = source_filter_from_params(&ctx.query.extra, SourceFilter::None);
        let error_trace = ctx.query.error_trace;
        let pipeline_done = ctx
            .headers
            .contains_key(crate::cluster_service::PIPELINE_DONE_HEADER);
        let resize_copy_target = match ctx.headers.get(crate::cluster_service::RESIZE_COPY_HEADER) {
            Some(value) => {
                let raw = value.to_str().map_err(|_| QuorixError::IllegalArgument {
                    reason: format!(
                        "invalid {} header",
                        crate::cluster_service::RESIZE_COPY_HEADER
                    ),
                })?;
                Some(raw.parse::<quorix_common::IndexUuid>().map_err(|_| {
                    QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid {} header value [{raw}]",
                            crate::cluster_service::RESIZE_COPY_HEADER
                        ),
                    }
                })?)
            }
            None => None,
        };
        let generated_ids: BTreeSet<usize> = ctx
            .headers
            .get(crate::cluster_service::GENERATED_IDS_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(|raw| {
                raw.split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_default();
        await_bulk_memory_pressure(&engine).await?;
        let body = blocking(move || {
            execute_bulk(
                &engine,
                &payload,
                default_index.as_deref(),
                default_pipeline.as_deref(),
                default_routing.as_deref(),
                refresh,
                require_alias,
                wait_for_active_shards,
                timeout,
                &sec,
                &default_source,
                error_trace,
                pipeline_done,
                resize_copy_target,
                &generated_ids,
            )
        })
        .await?;
        Ok(ok_json(StatusCode::OK, body))
    }

    async fn op_mget(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let default_index = ctx.matched.param("index").map(str::to_owned);
        let params = ctx.query.extra.clone();
        let payload = ctx.effective_body.clone();
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let error_trace = ctx.query.error_trace;
        let body = blocking(move || {
            crate::doc_reads::execute_mget(
                &engine,
                &payload,
                default_index.as_deref(),
                &params,
                &sec,
                error_trace,
            )
        })
        .await?;
        Ok(ok_json(StatusCode::OK, body))
    }

    async fn op_search(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let params = ctx.query.extra.clone();
        let payload = ctx.effective_body.clone();
        let wlm_group = params
            .get("wlm_group")
            .or_else(|| params.get("query_group"))
            .cloned()
            .or_else(|| {
                ctx.headers
                    .get("x-quorix-wlm-group")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
            });
        let guard = if let Some(group) = wlm_group {
            let est_cpu = parse_optional_query_f64(&params, "wlm_cpu")?.unwrap_or(0.01);
            let est_memory = parse_optional_query_f64(&params, "wlm_memory")?.unwrap_or(0.01);
            Some(
                self.engine
                    .wlm()
                    .admit_query_detailed(&group, est_cpu, est_memory)
                    .map_err(|detail| detail.into_quorix_error())?,
            )
        } else {
            None
        };
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let step = steps::Step::of(&self.engine, &ctx.headers);
        let header_filters = if step.is_none() {
            decode_header_filters(&self.engine, &ctx.headers)?
        } else {
            None
        };
        let result = if step.is_none()
            && let Some(pit_id) = crate::remote_clusters::extract_cross_pit_id(&payload)
            && let Some(cursor) =
                crate::remote_clusters::decode_cross_pit_for_access(&engine, &pit_id)
        {
            let eng = Arc::clone(&engine);
            let sec_for_local = sec.clone();
            crate::remote_clusters::execute_pit_search_with_local(
                &engine,
                &pit_id,
                &cursor,
                expr.as_deref(),
                &payload,
                &params,
                &sec,
                None,
                move |fwd_body, fwd_params| {
                    let eng = Arc::clone(&eng);
                    let sec_for_local = sec_for_local.clone();
                    async move {
                        blocking(move || {
                            let mut out = Vec::with_capacity(1024);
                            run_search(
                                &eng,
                                None,
                                &fwd_body,
                                &fwd_params,
                                &sec_for_local,
                                &mut out,
                                None,
                            )?;
                            Ok(out)
                        })
                        .await
                    }
                },
            )
            .await
        } else if step.is_none() && crate::remote_clusters::has_remote_target(expr.as_deref()) {
            let ignore = param_bool(&params, "ignore_unavailable", false)?;
            let allow = param_bool(&params, "allow_no_indices", true)?;
            let split = crate::remote_clusters::split_targets(
                engine.remote_clusters(),
                expr.as_deref(),
                ignore,
                allow,
            )?;
            let eng = Arc::clone(&engine);
            let sec_for_local = sec.clone();
            crate::remote_clusters::execute_search_with_options(
                &engine,
                &split,
                expr.as_deref(),
                &payload,
                &params,
                &sec,
                None,
                None,
                move |local_expr, fwd_body, fwd_params| {
                    let eng = Arc::clone(&eng);
                    let sec_for_local = sec_for_local.clone();
                    async move {
                        blocking(move || {
                            let mut out = Vec::with_capacity(1024);
                            run_search(
                                &eng,
                                local_expr.as_deref(),
                                &fwd_body,
                                &fwd_params,
                                &sec_for_local,
                                &mut out,
                                None,
                            )?;
                            Ok(out)
                        })
                        .await
                    }
                },
                None,
            )
            .await
        } else {
            blocking(move || {
                let mut out = Vec::with_capacity(1024);
                if let Some(step) = step {
                    step.run(&engine, expr.as_deref(), &payload, &params, &sec, &mut out)?;
                    return Ok(out);
                }
                run_search_with_filters(
                    &engine,
                    expr.as_deref(),
                    &payload,
                    &params,
                    &sec,
                    header_filters.as_ref(),
                    &mut out,
                    None,
                )?;
                Ok(out)
            })
            .await
        };
        match result {
            Ok(body) => {
                drop(guard);
                Ok(ok_json(StatusCode::OK, body))
            }
            Err(err) => {
                if let Some(guard) = guard {
                    guard.cancel();
                }
                if let Some(envelope) = search_failure_envelope(&err) {
                    return Ok(error_envelope_response(&envelope));
                }
                Err(err)
            }
        }
    }

    async fn op_count(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let params = ctx.query.extra.clone();
        let payload = ctx.effective_body.clone();
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let header_filters = decode_header_filters(&self.engine, &ctx.headers)?;
        let body = if crate::remote_clusters::has_remote_target(expr.as_deref()) {
            let ignore = param_bool(&params, "ignore_unavailable", false)?;
            let allow = param_bool(&params, "allow_no_indices", true)?;
            let split = crate::remote_clusters::split_targets(
                engine.remote_clusters(),
                expr.as_deref(),
                ignore,
                allow,
            )?;
            let eng = Arc::clone(&engine);
            let sec_for_local = sec.clone();
            crate::remote_clusters::execute_count_with_local(
                &engine,
                &split,
                &payload,
                &params,
                &sec,
                move |local_expr, fwd_body, fwd_params| async move {
                    blocking(move || {
                        let ignore = param_bool(&fwd_params, "ignore_unavailable", false)?;
                        let allow = param_bool(&fwd_params, "allow_no_indices", true)?;
                        let mut resolved =
                            eng.resolve_search_targets(local_expr.as_deref(), ignore, allow)?;
                        eng.restrict_search_routing(
                            &mut resolved,
                            local_expr.as_deref(),
                            &fwd_params,
                        )?;
                        let mut parsed = quorix_query::sltr::scoped(
                            crate::ltr_sltr::resolver_for(&eng, &sec_for_local),
                            || {
                                parse_count_request_with_limit(
                                    &fwd_body,
                                    &fwd_params,
                                    eng.bool_max_clause_count(),
                                )
                            },
                        )?;
                        if parsed.request.timeout.is_none() && !fwd_params.contains_key("timeout") {
                            parsed.request.timeout = eng.default_search_timeout();
                        }
                        let unassigned = resolved.unassigned_shards;
                        let scope = Arc::new(eng.open_search_scope(resolved)?);
                        let (scope, sec_for_local) = eng.scope_for_user(scope, &sec_for_local)?;
                        if let Some(fields) = eng.index_default_fields(&scope.indices) {
                            crate::search_limits::fill_default_fields(
                                &mut parsed.request.query,
                                &fields,
                            );
                        }
                        let allow_partial = allow_partial_results(&eng, &fwd_params)?;
                        let mut result = eng.count_scope_partial(
                            &scope,
                            &parsed.request,
                            &sec_for_local,
                            allow_partial,
                        )?;
                        if let Some(limit) = parsed.terminate_after
                            && limit > 0
                            && result.response.count > limit
                        {
                            result.response.count = limit;
                            result.terminated_early = true;
                        }
                        let mut out = Vec::with_capacity(96);
                        write_count_response(&mut out, &result, unassigned);
                        Ok(out)
                    })
                    .await
                },
            )
            .await?
        } else {
            blocking(move || {
                let ignore = param_bool(&params, "ignore_unavailable", false)?;
                let allow = param_bool(&params, "allow_no_indices", true)?;
                let mut resolved = engine.resolve_search_targets(expr.as_deref(), ignore, allow)?;
                engine.restrict_search_routing(&mut resolved, expr.as_deref(), &params)?;
                if let Some(filters) = header_filters.as_ref() {
                    apply_explicit_filters(&mut resolved, filters);
                }
                let mut parsed = quorix_query::sltr::scoped(
                    crate::ltr_sltr::resolver_for(&engine, &sec),
                    || {
                        parse_count_request_with_limit(
                            &payload,
                            &params,
                            engine.bool_max_clause_count(),
                        )
                    },
                )?;
                if parsed.request.timeout.is_none() && !params.contains_key("timeout") {
                    parsed.request.timeout = engine.default_search_timeout();
                }
                let unassigned = resolved.unassigned_shards;
                let scope = Arc::new(engine.open_search_scope(resolved)?);
                let (scope, sec) = engine.scope_for_user(scope, &sec)?;
                if let Some(fields) = engine.index_default_fields(&scope.indices) {
                    crate::search_limits::fill_default_fields(&mut parsed.request.query, &fields);
                }
                let allow_partial = allow_partial_results(&engine, &params)?;
                let mut result =
                    engine.count_scope_partial(&scope, &parsed.request, &sec, allow_partial)?;
                if let Some(limit) = parsed.terminate_after
                    && limit > 0
                    && result.response.count > limit
                {
                    result.response.count = limit;
                    result.terminated_early = true;
                }
                let mut out = Vec::with_capacity(96);
                write_count_response(&mut out, &result, unassigned);
                Ok(out)
            })
            .await?
        };
        Ok(ok_json(StatusCode::OK, body))
    }

    async fn op_msearch(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let default_expr = ctx.matched.param("index").map(str::to_owned);
        let error_trace = ctx.query.error_trace;
        let params = ctx.query.extra.clone();
        let payload = ctx.effective_body.clone();
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let result: QuorixResult<Result<Vec<u8>, OpenSearchErrorEnvelope>> = async {
            let started = Instant::now();
            if payload.is_empty() {
                return Err(QuorixError::Parsing {
                    reason: "request body or source parameter is required".to_owned(),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
            let items = match parse_msearch_items(&payload) {
                Ok(items) => items,
                Err(err @ QuorixError::Parsing { .. }) => {
                    let mut envelope = crate::server::err_to_http_envelope(&err);
                    let stripped = envelope
                        .error
                        .reason
                        .strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                        .unwrap_or(&envelope.error.reason)
                        .to_owned();
                    envelope.error.error_type = "json_parse_exception".to_owned();
                    envelope.error.reason = stripped.clone();
                    for rc in &mut envelope.error.root_cause {
                        rc.error_type = "json_parse_exception".to_owned();
                        rc.reason = stripped.clone();
                    }
                    return Ok(Err(envelope));
                }
                Err(err) => return Err(err),
            };
            if items.is_empty() {
                return Err(QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: no requests added;".to_owned(),
                });
            }
            if param_num::<i32>(&params, "max_concurrent_searches")?.is_some_and(|n| n < 1) {
                return Err(QuorixError::IllegalArgument {
                    reason: "maxConcurrentSearchRequests must be positive".to_owned(),
                });
            }
            let mut out = Vec::with_capacity(2048);
            out.extend_from_slice(b"{\"took\":0,\"responses\":[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                let mut merged = params.clone();
                for (k, v) in &item.params {
                    merged.insert(k.clone(), v.clone());
                }
                let expr = item.index.clone().or_else(|| default_expr.clone());
                let item_res = if let Some(pit_id) =
                    crate::remote_clusters::extract_cross_pit_id(&item.body)
                    && let Some(cursor) =
                        crate::remote_clusters::decode_cross_pit_for_access(&engine, &pit_id)
                {
                    let eng = Arc::clone(&engine);
                    let sec_for_local = sec.clone();
                    crate::remote_clusters::execute_pit_search_with_local(
                        &engine,
                        &pit_id,
                        &cursor,
                        expr.as_deref(),
                        &item.body,
                        &merged,
                        &sec,
                        Some(200),
                        move |fwd_body, fwd_params| {
                            let eng = Arc::clone(&eng);
                            let sec_for_local = sec_for_local.clone();
                            async move {
                                blocking(move || {
                                    let mut item_out = Vec::with_capacity(512);
                                    run_search(
                                        &eng,
                                        None,
                                        &fwd_body,
                                        &fwd_params,
                                        &sec_for_local,
                                        &mut item_out,
                                        Some(200),
                                    )?;
                                    Ok(item_out)
                                })
                                .await
                            }
                        },
                    )
                    .await
                } else if crate::remote_clusters::has_remote_target(expr.as_deref()) {
                    let split_res = (|| {
                        let ignore = param_bool(&merged, "ignore_unavailable", false)?;
                        let allow = param_bool(&merged, "allow_no_indices", true)?;
                        crate::remote_clusters::split_targets(
                            engine.remote_clusters(),
                            expr.as_deref(),
                            ignore,
                            allow,
                        )
                    })();
                    match split_res {
                        Ok(split) => {
                            let eng = Arc::clone(&engine);
                            let sec_for_local = sec.clone();
                            crate::remote_clusters::execute_search_with_options(
                                &engine,
                                &split,
                                expr.as_deref(),
                                &item.body,
                                &merged,
                                &sec,
                                Some(200),
                                None,
                                move |local_expr, fwd_body, fwd_params| {
                                    let eng = Arc::clone(&eng);
                                    let sec_for_local = sec_for_local.clone();
                                    async move {
                                        blocking(move || {
                                            let mut item_out = Vec::with_capacity(512);
                                            run_search(
                                                &eng,
                                                local_expr.as_deref(),
                                                &fwd_body,
                                                &fwd_params,
                                                &sec_for_local,
                                                &mut item_out,
                                                Some(200),
                                            )?;
                                            Ok(item_out)
                                        })
                                        .await
                                    }
                                },
                                None,
                            )
                            .await
                        }
                        Err(err) => Err(err),
                    }
                } else {
                    let eng = Arc::clone(&engine);
                    let sec_local = sec.clone();
                    let body_local = item.body.clone();
                    blocking(move || {
                        let mut item_out = Vec::with_capacity(512);
                        run_search(
                            &eng,
                            expr.as_deref(),
                            &body_local,
                            &merged,
                            &sec_local,
                            &mut item_out,
                            Some(200),
                        )?;
                        Ok(item_out)
                    })
                    .await
                };
                match item_res {
                    Ok(item_out) => out.extend_from_slice(&item_out),
                    Err(err) if matches!(err, QuorixError::Parsing { .. }) => return Err(err),
                    Err(QuorixError::IllegalArgument { reason })
                        if reason.starts_with("[rest_total_hits_as_int] cannot be used") =>
                    {
                        return Err(QuorixError::IllegalArgument { reason });
                    }
                    Err(err) => {
                        write_msearch_error(&mut out, &err, error_trace);
                    }
                }
            }
            out.extend_from_slice(b"]}");
            // Patch the real elapsed time into the reserved `"took":0` slot.
            let took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let patched = format!("{{\"took\":{took},\"responses\":[");
            let tail = out.split_off(b"{\"took\":0,\"responses\":[".len());
            let mut final_out = Vec::with_capacity(patched.len() + tail.len());
            final_out.extend_from_slice(patched.as_bytes());
            final_out.extend_from_slice(&tail);
            Ok(Ok(final_out))
        }
        .await;
        match result {
            Ok(Ok(body)) => Ok(ok_json(StatusCode::OK, body)),
            Ok(Err(envelope)) => Ok(error_envelope_response(&envelope)),
            Err(err @ QuorixError::Parsing { .. }) => {
                if let QuorixError::Parsing { ref reason, .. } = err
                    && reason.contains("JSON document root must be an object")
                {
                    let mut envelope = crate::server::err_to_http_envelope(&err);
                    let stripped = envelope
                        .error
                        .reason
                        .strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                        .unwrap_or(&envelope.error.reason)
                        .to_owned();
                    envelope.error.error_type = "json_parse_exception".to_owned();
                    envelope.error.reason = stripped.clone();
                    for rc in &mut envelope.error.root_cause {
                        rc.error_type = "json_parse_exception".to_owned();
                        rc.reason = stripped.clone();
                    }
                    return Ok(error_envelope_response(&envelope));
                }
                Err(err)
            }
            Err(err) => Err(err),
        }
    }
}

fn required_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
    ctx.matched
        .param(name)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn parse_optional_query_f64(
    params: &BTreeMap<String, String>,
    key: &str,
) -> QuorixResult<Option<f64>> {
    match params.get(key) {
        None => Ok(None),
        Some(raw) => raw
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(Some)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("[{key}] must be a finite non-negative number"),
            }),
    }
}

/// Refuses names of indices on a remote cluster (`remote:index`): nothing may be answered from
/// local indices in their place.
fn refuse_remote_indices(expr: Option<&str>) -> QuorixResult<()> {
    let remote = expr
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .find(|name| {
            // Date math names (`<logs-{now/d{yyyy|+01:00}}>`) may hold a colon.
            !name.starts_with('<') && !name.starts_with("-<") && name.contains(':')
        });
    match remote {
        None => Ok(()),
        Some(name) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "cross-cluster search is not supported: [{name}] names an index of a remote cluster"
            ),
        }),
    }
}

pub(crate) use crate::highlight_hits::compute_highlights;

fn lookup_field_mapping<'a>(
    meta: &'a quorix_common::IndexMetadata,
    path: &str,
) -> Option<&'a FieldMapping> {
    if let Some(field) = meta.mapping.fields.get(path) {
        return Some(field);
    }
    let mut parts = path.split('.');
    let first = parts.next()?;
    let mut current = meta.mapping.fields.get(first)?;
    for part in parts {
        current = current.sub_fields.get(part)?;
    }
    Some(current)
}

fn is_text_like_field(ft: FieldType) -> bool {
    matches!(
        ft,
        FieldType::Text
            | FieldType::Keyword
            | FieldType::Wildcard
            | FieldType::ConstantKeyword
            | FieldType::MatchOnlyText
            | FieldType::SearchAsYouType
            | FieldType::FlatObject
    )
}

fn is_numeric_field(ft: FieldType) -> bool {
    matches!(
        ft,
        FieldType::Byte
            | FieldType::Short
            | FieldType::Integer
            | FieldType::Long
            | FieldType::UnsignedLong
            | FieldType::HalfFloat
            | FieldType::Float
            | FieldType::Double
            | FieldType::ScaledFloat
    )
}

fn range_bound_keyword(bound: &RangeBound) -> Option<&str> {
    match bound {
        RangeBound::Included(RangeValue::Keyword(s))
        | RangeBound::Excluded(RangeValue::Keyword(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// Rank feature fields only answer `rank_feature` queries.
fn reject_rank_feature_field(meta: &quorix_common::IndexMetadata, field: &str) -> QuorixResult<()> {
    if let Some(mapping) = lookup_field_mapping(meta, field)
        && matches!(
            mapping.field_type,
            FieldType::RankFeature | FieldType::RankFeatures
        )
    {
        return Err(QuorixError::QueryShard {
            reason: format!(
                "Queries on [{}] fields are not supported",
                mapping.field_type
            ),
            cause: None,
        });
    }
    Ok(())
}

pub(crate) fn validate_query_against_meta(
    meta: &quorix_common::IndexMetadata,
    query: &Query,
) -> QuorixResult<()> {
    match query {
        Query::CombinedFields(q) => {
            let mut shared: Option<String> = None;
            for spec in &q.fields {
                let name = spec.split('^').next().unwrap_or(spec);
                if let Some(mapping) = lookup_field_mapping(meta, name)
                    && !name.contains('*')
                    && matches!(
                        mapping.field_type,
                        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    )
                {
                    let analyzer = quorix_index::field_search_analyzer(mapping)
                        .or(mapping.analyzer.as_deref())
                        .unwrap_or("default")
                        .to_owned();
                    match &shared {
                        Some(first) if *first != analyzer => {
                            return Err(QuorixError::IllegalArgument {
                                reason: "All fields in [combined_fields] query must have the same search analyzer"
                                    .to_owned(),
                            });
                        }
                        _ => shared = Some(analyzer),
                    }
                }
            }
            for spec in &q.fields {
                let name = spec.split('^').next().unwrap_or(spec);
                if name.contains('*') {
                    continue;
                }
                if let Some(mapping) = lookup_field_mapping(meta, name)
                    && !matches!(
                        mapping.field_type,
                        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    )
                {
                    return Err(QuorixError::query_creation_failed(
                        QuorixError::IllegalArgument {
                            reason: format!(
                                "Field [{name}] of type [{}] does not support [combined_fields] queries",
                                mapping.field_type.as_str()
                            ),
                        },
                    ));
                }
            }
        }
        Query::Wildcard(q) => {
            if let Some(mapping) = lookup_field_mapping(meta, &q.field)
                && !is_text_like_field(mapping.field_type)
                && mapping.field_type != quorix_common::FieldType::Derived
            {
                return Err(QuorixError::QueryShard {
                    reason: format!(
                        "Can only use wildcard queries on keyword and text fields - not on [{}] which is of type [{}]",
                        q.field,
                        mapping.field_type.as_str()
                    ),
                    cause: None,
                });
            }
        }
        Query::Prefix(q) => {
            if let Some(mapping) = lookup_field_mapping(meta, &q.field)
                && !is_text_like_field(mapping.field_type)
                && mapping.field_type != quorix_common::FieldType::Derived
            {
                return Err(QuorixError::QueryShard {
                    reason: format!(
                        "Can only use prefix queries on keyword and text fields - not on [{}] which is of type [{}]",
                        q.field,
                        mapping.field_type.as_str()
                    ),
                    cause: None,
                });
            }
        }
        Query::Range(q) => {
            reject_rank_feature_field(meta, &q.field)?;
            if let Some(mapping) = lookup_field_mapping(meta, &q.field) {
                for bound in [&q.lower, &q.upper] {
                    if let Some(raw) = range_bound_keyword(bound) {
                        let floating = matches!(
                            mapping.field_type,
                            FieldType::Float
                                | FieldType::HalfFloat
                                | FieldType::Double
                                | FieldType::ScaledFloat
                        );
                        let unparsable = if floating {
                            // Java accepts surrounding whitespace and `f`/`d` suffixes.
                            quorix_query::float_lit::parse_java_f64(raw).is_err()
                        } else {
                            raw.parse::<f64>().is_err()
                        };
                        if is_numeric_field(mapping.field_type) && unparsable {
                            return Err(QuorixError::query_creation_failed(
                                QuorixError::IllegalArgument {
                                    reason: format!("For input string: \"{raw}\""),
                                },
                            ));
                        }
                    }
                }
            }
        }
        Query::Term(q) => reject_rank_feature_field(meta, &q.field)?,
        Query::Match(q) => reject_rank_feature_field(meta, &q.field)?,
        Query::RankFeature(q) => {
            if let Some(mapping) = lookup_field_mapping(meta, &q.field) {
                if mapping.field_type != FieldType::RankFeature {
                    return Err(QuorixError::QueryShard {
                        reason: format!(
                            "[rank_feature] query only works on [rank_feature] fields and features of [rank_features] fields, not [{}]",
                            mapping.field_type
                        ),
                        cause: None,
                    });
                }
                if matches!(q.function, quorix_query::RankFeatureFunction::Log { .. })
                    && !quorix_index::mapping::schema::field_positive_score_impact(mapping)
                {
                    return Err(QuorixError::QueryShard {
                        reason: "failed to create query: Cannot use the [log] function with a field that has a negative score impact as it would trigger negative scores".to_owned(),
                        cause: None,
                    });
                }
            }
        }
        Query::Bool(b) => {
            for sub in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                validate_query_against_meta(meta, sub)?;
            }
        }
        Query::ConstantScore(c) => validate_query_against_meta(meta, &c.filter)?,
        Query::Nested(n) => validate_query_against_meta(meta, &n.query)?,
        Query::FunctionScore(f) => validate_query_against_meta(meta, &f.query)?,
        _ => {}
    }
    Ok(())
}

fn validate_query_field_types(
    engine: &SingleNodeEngine,
    indices: &[String],
    query: &Query,
) -> QuorixResult<()> {
    for index in indices {
        if let Ok(meta) = engine.get_index_metadata(index) {
            validate_query_against_meta(&meta, query)?;
            crate::field_query_checks::check_field_queries(&meta, query)?;
        }
    }
    Ok(())
}

fn normalize_sort_values_and_order(
    engine: &SingleNodeEngine,
    resolved: &quorix_index::ResolvedTarget,
    sort: &[quorix_search::SortSpec],
    result: &mut crate::engine::EngineSearchResult,
) {
    if sort.is_empty() {
        return;
    }
    let field_types: Vec<Option<FieldType>> = sort
        .iter()
        .map(|spec| match &spec.field {
            quorix_search::SortField::Field(name) => {
                engine.field_type_for_targets(&resolved.indices, name)
            }
            _ => None,
        })
        .collect();
    for hit in &mut result.response.hits {
        if hit.sort.len() < sort.len() {
            hit.sort
                .resize(sort.len(), quorix_search::SortValue::Missing);
        }
        for (idx, key) in hit.sort.iter_mut().enumerate().take(sort.len()) {
            if field_types.get(idx) == Some(&Some(FieldType::Boolean))
                && let quorix_search::SortValue::Bool(b) = *key
            {
                *key = quorix_search::SortValue::U64(u64::from(b));
            }
        }
    }
}

/// Whether `typed_keys` was requested (`?typed_keys` or `?typed_keys=true`).
fn typed_keys_requested(params: &BTreeMap<String, String>) -> bool {
    params
        .get("typed_keys")
        .is_some_and(|v| v.is_empty() || v.eq_ignore_ascii_case("true"))
}

/// Result of a suggest-only request: no search runs, so the response has no hits.
fn suggest_only_result(took: Duration, shards_total: u32) -> crate::engine::EngineSearchResult {
    crate::engine::EngineSearchResult {
        response: quorix_search::SearchResponse {
            took_ms: u64::try_from(took.as_millis()).unwrap_or(u64::MAX),
            timed_out: false,
            total_hits: quorix_query::TotalHits {
                value: 0,
                relation: quorix_query::TotalHitsRelation::Eq,
            },
            max_score: None,
            hits: Vec::new(),
            rag_answer: None,
        },
        hit_indices: Vec::new(),
        shards_total,
        aggregations_json: None,
        pipeline_telemetry: None,
        profile: None,
        hit_extras: Vec::new(),
        terminated_early: None,
        omit_hit_id: false,
        suggest_json: None,
        failures: Vec::new(),
        shards_skipped: 0,
        num_reduce_phases: 1,
        shards_unavailable: 0,
    }
}

/// Collects the problems of a request the way OpenSearch reports them, all in one message.
#[derive(Default)]
struct ValidationErrors(Vec<&'static str>);

impl ValidationErrors {
    fn add_if(&mut self, wrong: bool, message: &'static str) {
        if wrong {
            self.0.push(message);
        }
    }

    fn into_result(self) -> QuorixResult<()> {
        use std::fmt::Write as _;
        if self.0.is_empty() {
            return Ok(());
        }
        let mut reason = "Validation Failed: ".to_owned();
        for (i, message) in self.0.iter().enumerate() {
            let _ = write!(reason, "{}: {message};", i + 1);
        }
        Err(QuorixError::ActionRequestValidation { reason })
    }
}

fn search_exception(reason: &str) -> QuorixError {
    QuorixError::Search {
        reason: reason.to_owned(),
    }
}

/// Rejects option combinations that point in time and scroll searches do not allow.
pub(crate) fn validate_search_options(
    parsed: &ParsedSearch,
    expr: Option<&str>,
    params: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    let request = &parsed.request;
    let scroll = params.contains_key("scroll");
    let pit = request.pit.is_some();
    let has_rescore = !request.rescore.is_empty();
    if pit {
        let mut errors = ValidationErrors::default();
        errors.add_if(
            expr.is_some_and(|e| !e.is_empty()),
            "[indices] cannot be used with point in time",
        );
        errors.add_if(
            names_index_options(params)?,
            "[indicesOptions] cannot be used with point in time",
        );
        errors.add_if(
            params.contains_key("routing"),
            "[routing] cannot be used with point in time",
        );
        errors.add_if(
            params.contains_key("preference"),
            "[preference] cannot be used with point in time",
        );
        errors.into_result()?;
    }
    let mut errors = ValidationErrors::default();
    if scroll {
        errors.add_if(
            parsed.limited_total,
            "disabling [track_total_hits] is not allowed in a scroll context",
        );
        errors.add_if(
            request.from > 0,
            "using [from] is not allowed in a scroll context",
        );
        errors.add_if(
            request.size == 0,
            "[size] cannot be [0] in a scroll context",
        );
        errors.add_if(
            has_rescore,
            "using [rescore] is not allowed in a scroll context",
        );
        errors.add_if(
            param_bool(params, "request_cache", false)?,
            "[request_cache] cannot be used in a scroll context",
        );
        errors.add_if(
            pit,
            "using [point in time] is not allowed in a scroll context",
        );
    }
    let shard_doc_sorts = request
        .sort
        .iter()
        .filter(|s| s.field == quorix_search::SortField::ShardDoc)
        .count();
    errors.add_if(
        shard_doc_sorts > 0 && scroll,
        "_shard_doc cannot be used with scroll. Use PIT + search_after instead.",
    );
    errors.add_if(
        shard_doc_sorts > 0 && !pit,
        "_shard_doc is only supported with point-in-time (PIT). Add a PIT or remove _shard_doc.",
    );
    errors.add_if(
        shard_doc_sorts > 1,
        "duplicate _shard_doc sort detected. Specify it at most once.",
    );
    errors.into_result()?;

    if scroll && request.search_after.is_some() {
        return Err(search_exception(
            "`search_after` cannot be used in a scroll context.",
        ));
    }
    if request.search_after.is_some() && request.from > 0 {
        return Err(search_exception(
            "`from` parameter must be set to 0 when `search_after` is used.",
        ));
    }
    if parsed.slice.is_some() && !scroll && !pit {
        return Err(search_exception(
            "`slice` cannot be used outside of a scroll context or PIT context",
        ));
    }
    if parsed.collapse.is_some() {
        if scroll {
            return Err(search_exception(
                "cannot use `collapse` in a scroll context",
            ));
        }
        if has_rescore {
            return Err(search_exception(
                "cannot use `collapse` in conjunction with `rescore`",
            ));
        }
        let sorted_by_field = matches!(
            (request.sort.as_slice(), &parsed.collapse),
            ([spec], Some(collapse))
                if spec.field == quorix_search::SortField::Field(collapse.field.clone())
        );
        if request.search_after.is_some() && request.sort.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "Sort must contain at least one field.".to_owned(),
            });
        }
        if request.search_after.is_some() && !sorted_by_field {
            return Err(search_exception(
                "collapse field and sort field must be the same when use `collapse` in \
                 conjunction with `search_after`",
            ));
        }
    }
    Ok(())
}

/// Checks a request against the limits set on its indices and applies `slice`.
pub(crate) fn apply_index_limits(
    engine: &SingleNodeEngine,
    indices: &[String],
    parsed: &ParsedSearch,
    scroll: bool,
    request: &mut SearchRequest,
) -> QuorixResult<()> {
    let too_large = |what: String, setting: &str| QuorixError::IllegalArgument {
        reason: format!(
            "{what} This limit can be set by changing the [index.{setting}] index level setting."
        ),
    };
    if request.size != 0 {
        let max = engine.index_limit(
            indices,
            "max_script_fields",
            crate::index_settings::DEFAULT_MAX_SCRIPT_FIELDS,
        );
        if request.script_fields.len() > max {
            return Err(too_large(
                format!(
                    "Trying to retrieve too many script_fields. Must be less than or equal to: \
                     [{max}] but was [{}].",
                    request.script_fields.len()
                ),
                "max_script_fields",
            ));
        }
    }
    request.docvalue_fields =
        crate::docvalue_wildcards::expand(engine, indices, &request.docvalue_fields);
    crate::sort_unmapped::normalize_missing(engine, indices, &mut request.sort);
    crate::sort_unmapped::check_unsigned_long_mix(engine, indices, &request.sort)?;
    let max_docvalue = engine.index_limit(
        indices,
        "max_docvalue_fields_search",
        crate::index_settings::DEFAULT_MAX_DOCVALUE_FIELDS,
    );
    if request.docvalue_fields.len() > max_docvalue {
        return Err(too_large(
            format!(
                "Trying to retrieve too many docvalue_fields. Must be less than or equal to: \
                 [{max_docvalue}] but was [{}].",
                request.docvalue_fields.len()
            ),
            "max_docvalue_fields_search",
        ));
    }
    let limits = crate::search_limits::Limits::of(engine, indices);
    crate::search_limits::check_query(&request.query, &limits)?;
    if let Some(post_filter) = &parsed.post_filter {
        crate::search_limits::check_query(post_filter, &limits)?;
    }
    if !engine.allow_expensive_queries() {
        let string_field = |field: &str| engine.field_kind(indices, field);
        crate::search_limits::check_expensive(&request.query, &string_field)
            .map_err(QuorixError::query_creation_failed)?;
        if let Some(post_filter) = &parsed.post_filter {
            crate::search_limits::check_expensive(post_filter, &string_field)
                .map_err(QuorixError::query_creation_failed)?;
        }
        if let Some(aggs) = &parsed.aggs {
            // The filter of an aggregation fails as it is, not as the query of the search.
            crate::search_limits::check_expensive_aggs(aggs, &string_field)?;
        }
        for clause in &request.rescore {
            crate::search_limits::check_expensive(&clause.query, &string_field)
                .map_err(QuorixError::query_creation_failed)?;
        }
        if !request.derived.is_empty() {
            return Err(QuorixError::query_creation_failed(
                crate::search_limits::expensive_derived(),
            ));
        }
        crate::search_limits::forbid_expensive_query_strings(&mut request.query);
    }
    if request.timeout.is_none() && !parsed.timeout_off {
        request.timeout = engine.default_search_timeout();
    }
    if let Some(aggs) = &parsed.aggs {
        crate::search_limits::check_aggs(aggs, &limits)?;
    }
    if let Some(highlight) = &parsed.highlight {
        let invalid = highlight.invalid_max_analyzer_offset.or_else(|| {
            highlight
                .fields
                .values()
                .find_map(|field| field.invalid_max_analyzer_offset)
        });
        if let Some(value) = invalid {
            return Err(QuorixError::IllegalArgument {
                reason: format!("the value [{value}] of max_analyzer_offset is invalid"),
            });
        }
        if highlight.fields.keys().any(|field| {
            let cfg = highlight.resolve_for_field(field);
            cfg.highlight_type == quorix_query::HighlightType::Unified
                && cfg.boundary_scanner == quorix_query::BoundaryScanner::Chars
        }) {
            return Err(QuorixError::IllegalArgument {
                reason: "Invalid boundary scanner type: chars".to_owned(),
            });
        }
    }
    if let Some(fields) = engine.index_default_fields(indices) {
        crate::search_limits::fill_default_fields(&mut request.query, &fields);
    }
    request.max_result_window =
        engine.index_limit(indices, "max_result_window", request.max_result_window);
    let window = request.from.saturating_add(request.size);
    // Every index checks the page against its own window.
    if !scroll && window > request.max_result_window {
        return Err(QuorixError::IllegalArgument {
            reason: quorix_search::coordinator::result_window_message(
                request.max_result_window,
                window,
            ),
        });
    }
    if scroll && window > request.max_result_window {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Batch size is too large, size must be less than or equal to: [{}] but was \
                 [{window}]. Scroll batch sizes cost as much memory as result windows so they \
                 are controlled by the [index.max_result_window] index level setting.",
                request.max_result_window
            ),
        });
    }
    // The limit of the rescore window follows the result window unless it is set.
    let max_rescore = engine.index_limit(indices, "max_rescore_window", request.max_result_window);
    if let Some(clause) = request.rescore.iter().find(|c| c.window_size > max_rescore) {
        return Err(too_large(
            format!(
                "Rescore window [{}] is too large. It must be less than [{max_rescore}]. This \
                 prevents allocating massive heaps for storing the results to be rescored.",
                clause.window_size
            ),
            "max_rescore_window",
        ));
    }
    let Some(slice) = &parsed.slice else {
        return Ok(());
    };
    let setting = if scroll {
        "max_slices_per_scroll"
    } else {
        "max_slices_per_pit"
    };
    let max_slices = engine.index_limit(indices, setting, 1024);
    if slice.max as usize > max_slices {
        let error = too_large(
            format!(
                "The number of slices [{}] is too large. It must be less than [{max_slices}].",
                slice.max
            ),
            setting,
        );
        return Err(match error {
            QuorixError::IllegalArgument { reason } if !scroll => {
                QuorixError::RejectedExecution { reason }
            }
            other => other,
        });
    }
    engine.validate_slice_field(indices, &slice.field)?;
    let query = std::mem::replace(&mut request.query, Query::match_none());
    request.query = Query::Bool(quorix_query::BoolQuery {
        must: vec![query],
        filter: vec![Query::Slice(slice.clone())],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    });
    Ok(())
}

/// Checks the fields used by a request against the mappings of its indices.
pub(crate) fn validate_search_fields(
    engine: &SingleNodeEngine,
    indices: &[String],
    parsed: &ParsedSearch,
    request: &SearchRequest,
) -> QuorixResult<()> {
    if let Some(aggs) = parsed.aggs.as_ref() {
        engine.validate_agg_fielddata(indices, aggs)?;
        crate::agg_formats::check_value_formats(engine, indices, aggs)?;
    }
    validate_query_field_types(engine, indices, &request.query)?;
    if !parsed.range_checks.is_empty() {
        for index in indices {
            if let Ok(meta) = engine.get_index_metadata(index) {
                crate::range_strict::check(&meta, &parsed.range_checks)?;
            }
        }
    }
    engine.validate_sort_specs(indices, &request.sort, &parsed.unmapped_sort_fields)?;
    if let Some(collapse) = &parsed.collapse {
        engine.validate_collapse_field(indices, &collapse.field)?;
    }
    engine.validate_docvalue_fields(indices, &request.docvalue_fields)?;
    if request.derived.is_empty() {
        engine.validate_script_fields(indices, &request.script_fields)?;
    }
    crate::inner_hits::validate_inner_hits(engine, indices, &request.query)?;
    if !request.rescore.is_empty() && !quorix_search::sort::is_fast_score_only_sort(&request.sort) {
        return Err(QuorixError::IllegalArgument {
            reason: "Cannot use [sort] option in conjunction with [rescore].".to_owned(),
        });
    }
    Ok(())
}

/// Whether a search may answer with the indices that run when others fail: the request
/// parameter, else the cluster setting.
pub(crate) fn allow_partial_results(
    engine: &SingleNodeEngine,
    params: &BTreeMap<String, String>,
) -> QuorixResult<bool> {
    if params.contains_key("allow_partial_search_results") {
        return param_bool(params, "allow_partial_search_results", true);
    }
    Ok(engine.default_allow_partial_results())
}

/// Checks the request against every index alone, the way every shard checks it before it runs:
/// fields, sorts, limits. Returns the positions of the indices that pass; the others are
/// returned as failures. Fails when every index fails or when a failure is not allowed.
fn check_indices_with_scope(
    engine: &SingleNodeEngine,
    indices: &[String],
    scope: Option<&SearchScope>,
    parsed: &ParsedSearch,
    request: &SearchRequest,
    scroll: bool,
    allow_partial: bool,
) -> QuorixResult<(Vec<usize>, Vec<quorix_common::ShardSearchFailure>)> {
    let (kept, failures) =
        probe_indices_with_scope(engine, indices, scope, parsed, request, scroll)?;
    if !failures.is_empty() && (kept.is_empty() || !allow_partial) {
        let total = scope
            .filter(|s| s.has_unit_groups())
            .map_or(indices.len(), |s| s.snapshot.units.len());
        return Err(crate::engine::failed_phase(total, failures));
    }
    Ok((kept, failures))
}

/// [`check_indices_with_scope`] without the rule that decides whether the failures end the search.
fn probe_indices_with_scope(
    engine: &SingleNodeEngine,
    indices: &[String],
    scope: Option<&SearchScope>,
    parsed: &ParsedSearch,
    request: &SearchRequest,
    scroll: bool,
) -> QuorixResult<(Vec<usize>, Vec<quorix_common::ShardSearchFailure>)> {
    let mut kept = Vec::with_capacity(indices.len());
    let mut failures = Vec::new();
    for (position, index) in indices.iter().enumerate() {
        let one = std::slice::from_ref(index);
        let mut probe = request.clone();
        // Queries without fields search the default fields of the index, which are checked too.
        if let Some(fields) = engine.index_default_fields(one) {
            crate::search_limits::fill_default_fields(&mut probe.query, &fields);
        }
        let checked = validate_search_fields(engine, one, parsed, &probe)
            .and_then(|()| apply_index_limits(engine, one, parsed, scroll, &mut probe));
        match checked {
            Ok(()) => kept.push(position),
            Err(err @ (QuorixError::Unauthorized { .. } | QuorixError::Forbidden { .. })) => {
                return Err(err);
            }
            Err(err) => {
                if let Some(scope) = scope.filter(|s| s.has_unit_groups()) {
                    for unit in scope.snapshot.units.iter().filter(|u| u.target == position) {
                        failures.push(engine.unit_failure(
                            index,
                            unit.shard.key.shard,
                            err.clone(),
                        ));
                    }
                } else {
                    failures.push(engine.shard_failure(index, err));
                }
            }
        }
    }
    Ok((kept, failures))
}

/// Search pipeline of a request (`?search_pipeline=` before `index.search.default_pipeline`);
/// `_none` switches the default of the index off.
pub(super) fn active_search_pipeline(
    engine: &SingleNodeEngine,
    requested: Option<&str>,
    indices: &[String],
) -> QuorixResult<Option<Arc<quorix_search::SearchPipelineDefinition>>> {
    if let Some(json) =
        requested.and_then(|r| r.strip_prefix(crate::search_dsl::INLINE_PIPELINE_MARK))
    {
        return quorix_search::SearchPipelineDefinition::parse("_ad_hoc_pipeline", json.as_bytes())
            .map(|p| Some(Arc::new(p)));
    }
    let id = match requested {
        Some(id) => Some(id.to_owned()),
        None => engine.resolve_default_search_pipeline(indices),
    };
    match id {
        Some(id) if id != "_none" => {
            engine
                .try_get_search_pipeline(&id)?
                .map(Some)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("Pipeline {id} is not defined"),
                })
        }
        _ => Ok(None),
    }
}

/// Request that reads the hits of `parsed`, with what highlighting and collapsing need.
pub(crate) fn hit_request(parsed: &ParsedSearch) -> SearchRequest {
    let mut request = parsed.request.clone();
    request.keep_full_source = parsed.highlight.is_some()
        || !parsed.fetch_fields.is_empty()
        || crate::stored_hit_fields::wants_values(request.stored_fields.as_deref());
    if let Some(collapse) = &parsed.collapse {
        request.collapse = Some(collapse.field.clone());
        if !request
            .docvalue_fields
            .iter()
            .any(|d| d.field == collapse.field)
        {
            request
                .docvalue_fields
                .push(quorix_search::DocValueFieldSpec::new(
                    collapse.field.clone(),
                ));
        }
    }
    request
}

/// Runs `search` and counts its time as the query phase when no part of it did.
fn run_as_query<T>(engine: &SingleNodeEngine, search: impl FnOnce() -> T) -> T {
    use crate::request_phases::{Phase, add, spent};
    let before = spent(Phase::Query);
    let started = Instant::now();
    let result = search();
    if spent(Phase::Query) == before {
        add(engine.request_stats(), Phase::Query, started.elapsed());
    }
    result
}

/// Leaves the result of a query phase as it is.
fn keep_result(_: &mut crate::engine::EngineSearchResult) -> QuorixResult<()> {
    Ok(())
}

/// One search over a fixed set of segments. Plain, point in time and scroll searches all run
/// through it, so every option works the same in each of them.
struct SearchRun<'a> {
    engine: &'a SingleNodeEngine,
    scope: &'a SearchScope,
    parsed: &'a ParsedSearch,
    /// Queries of the request that carry a `_name`.
    named_queries: &'a [(String, Query)],
    /// Whether `matched_queries` carries the score of each query (`include_named_queries_score`).
    named_scores: bool,
    sec: &'a SecurityContext,
    /// Whether the indices that run answer when others fail.
    allow_partial: bool,
}

/// Page of a search and the sort values that a scroll continues after.
struct SearchPage {
    result: crate::engine::EngineSearchResult,
    last_sort_values: Option<Vec<quorix_search::SortValue>>,
    /// The scope the page was read from: the indices that did not fail.
    scope: SearchScope,
    /// Positions of those indices in the scope the search started with.
    kept: Vec<usize>,
}

impl SearchRun<'_> {
    /// Runs `request` and adds everything the response shows for its hits. `after_query` sees the
    /// result before highlighting and the other per-hit sections are added.
    fn execute(
        &self,
        request: &SearchRequest,
        aggs: Option<&quorix_agg::AggTree>,
        scroll: bool,
        after_query: impl FnOnce(&mut crate::engine::EngineSearchResult) -> QuorixResult<()>,
    ) -> QuorixResult<SearchPage> {
        let Self {
            engine,
            scope,
            parsed,
            sec,
            allow_partial,
            ..
        } = *self;
        let started_with = engine.shard_total_of(&scope.resolved);
        engine.require_embedding_provider_for_scope(scope, &request.query)?;
        for clause in &request.rescore {
            engine.require_embedding_provider_for_scope(scope, &clause.query)?;
        }
        let crate::engine::PartialRun {
            value: mut result,
            scope: kept_scope,
            kept,
            failures,
        } = run_as_query(engine, || {
            engine.run_partial(scope, allow_partial, |scope| {
                engine.search_scope_with_aggs(
                    scope,
                    request,
                    aggs,
                    parsed.post_filter.as_ref(),
                    sec,
                    scroll,
                )
            })
        })?;
        result.failures = failures;
        result.shards_total = started_with;
        let last_sort_values = result.response.hits.last().map(|h| h.sort.clone());
        for hit in &mut result.response.hits {
            hit.sort.truncate(request.sort.len());
        }
        let run = SearchRun {
            scope: &kept_scope,
            ..*self
        };
        if let Some(limit) = parsed.terminate_after.filter(|&limit| limit > 0) {
            run.terminate_after(request, limit, &mut result)?;
        }
        run.decorate(request, &mut result, after_query)?;
        Ok(SearchPage {
            result,
            last_sort_values,
            scope: kept_scope,
            kept,
        })
    }

    /// Adds to the hits of `result` everything the request asks to see with them.
    fn decorate(
        &self,
        request: &SearchRequest,
        result: &mut crate::engine::EngineSearchResult,
        after_query: impl FnOnce(&mut crate::engine::EngineSearchResult) -> QuorixResult<()>,
    ) -> QuorixResult<()> {
        let &SearchRun {
            engine,
            scope,
            parsed,
            named_queries,
            named_scores,
            sec,
            ..
        } = self;
        let fetch_started = std::time::Instant::now();
        if let Some(names) = request.stored_fields.as_deref() {
            crate::stored_hit_fields::populate(scope, names, result)
                .map_err(|err| self.fetch_failed(err))?;
        }
        after_query(result)?;

        normalize_sort_values_and_order(engine, scope, &request.sort, result);
        if quorix_query::joining::query_has_inner_hits(&request.query) {
            engine
                .populate_inner_hits(scope, &request.query, result, sec)
                .map_err(|err| self.fetch_failed(err))?;
        }
        engine.populate_ignored_metadata(scope, result, sec);
        crate::join_field::populate_routing(scope, result, sec);
        if !parsed.fetch_fields.is_empty() {
            let skip = request.derived.keys().map(String::as_str).collect();
            crate::fetch_fields::populate(scope, &parsed.fetch_fields, &skip, result, sec)
                .map_err(|err| self.fetch_failed(err))?;
            crate::derived_overlay::populate_fields(
                scope,
                &parsed.fetch_fields,
                &request.derived,
                result,
                sec,
            )
            .map_err(|err| self.fetch_failed(err))?;
        }
        engine
            .populate_matched_queries(scope, named_queries, named_scores, result, sec)
            .map_err(|err| self.fetch_failed(err))?;
        if !parsed.ltr_log_specs.is_empty() {
            crate::ltr_sltr::populate_ltr_logs(
                engine,
                scope,
                &parsed.ltr_log_specs,
                request,
                &parsed.sltr_queries,
                result,
                sec,
            )
            .map_err(|err| self.fetch_failed(err))?;
        }
        let hit_count = result.response.hits.len();
        if result.hit_extras.len() < hit_count {
            result.hit_extras.resize_with(hit_count, || None);
        }
        let mut expanding = std::time::Duration::ZERO;
        if let Some(collapse) = &parsed.collapse {
            let started = Instant::now();
            crate::request_phases::run(
                engine.request_stats(),
                crate::request_phases::Phase::Expand,
                || self.expand_groups(request, collapse, result),
            )
            .map_err(|err| self.fetch_failed(err))?;
            expanding = started.elapsed();
        }
        if let Some(percolate) = &parsed.percolate {
            for hit in &mut result.response.hits {
                percolate.apply_fields(hit);
            }
        }
        if let Some(highlight) = &parsed.highlight {
            let highlights = if let Some(percolate) = &parsed.percolate {
                percolate
                    .compute_highlights(engine, highlight, &result.response.hits, sec)
                    .map_err(|err| self.fetch_failed(err))?
            } else {
                let highlight_fields: Vec<String> = highlight.fields.keys().cloned().collect();
                let derived_sources = crate::derived_overlay::highlight_sources(
                    scope,
                    &highlight_fields,
                    &request.derived,
                    &result.response.hits,
                    sec,
                )
                .map_err(|err| self.fetch_failed(err))?;
                crate::highlight_hits::compute_highlights_in_scope(
                    engine,
                    highlight,
                    &request.query,
                    &result.response.hits,
                    &derived_sources,
                    Some(scope),
                    sec,
                )
                .map_err(|err| self.fetch_failed(err))?
            };
            for (slot, extra) in result.hit_extras.iter_mut().zip(highlights) {
                if let Some(extra) = extra {
                    slot.get_or_insert_with(serde_json::Map::new).extend(extra);
                }
            }
        }
        if request.explain {
            for (hit, slot) in result.response.hits.iter().zip(&mut result.hit_extras) {
                let shard = engine.shard_of_document(&hit.index, &hit.id);
                let map = slot.get_or_insert_with(serde_json::Map::new);
                map.insert(
                    "_shard".to_owned(),
                    serde_json::json!(format!("[{}][{shard}]", hit.index)),
                );
                map.insert(
                    "_node".to_owned(),
                    serde_json::json!(engine.local_node().id.as_str()),
                );
            }
        }
        if parsed.version || parsed.seq_no_primary_term {
            for (hit, slot) in result.response.hits.iter().zip(&mut result.hit_extras) {
                let entry = engine.hit_version(scope, hit, sec);
                let map = slot.get_or_insert_with(serde_json::Map::new);
                if parsed.version {
                    map.insert(
                        "_version".to_owned(),
                        serde_json::json!(entry.as_ref().map_or(1, |e| e.version)),
                    );
                }
                if parsed.seq_no_primary_term {
                    map.insert(
                        "_seq_no".to_owned(),
                        serde_json::json!(entry.as_ref().map_or(0, |e| e.seq_no.as_i64())),
                    );
                    map.insert(
                        "_primary_term".to_owned(),
                        serde_json::json!(entry.as_ref().map_or(1, |e| e.primary_term.as_u64())),
                    );
                }
            }
        }
        result.omit_hit_id = request
            .stored_fields
            .as_deref()
            .is_some_and(|sf| sf.len() == 1 && sf[0] == "_none_");
        crate::request_phases::add(
            engine.request_stats(),
            crate::request_phases::Phase::Fetch,
            fetch_started.elapsed().saturating_sub(expanding),
        );
        if hit_count > 0 {
            let took = fetch_started.elapsed();
            scope.for_each_shard(|shard| {
                shard.stats.on_fetch(took, &scope.stats_groups);
            });
        }
        Ok(())
    }

    /// The error of a failure while the hits of the search were read: the shard failed in the
    /// fetch phase. The index is known only when there is one.
    fn fetch_failed(&self, err: QuorixError) -> QuorixError {
        if !crate::engine::is_shard_error(&err) {
            return err;
        }
        let index = match self.scope.indices.as_slice() {
            [only] => only.as_str(),
            _ => "",
        };
        // A search over one shard fetches in the same request as it queries.
        let phase = if self.engine.shard_total_of(&self.scope.resolved) == 1 {
            "query"
        } else {
            "fetch"
        };
        QuorixError::ShardFailed {
            phase: phase.to_owned(),
            failure: Box::new(self.engine.shard_failure(index, err)),
        }
    }

    /// Adds the `inner_hits` of a collapsed search: one search per hit and entry, limited to the
    /// documents of the same group.
    fn expand_groups(
        &self,
        request: &SearchRequest,
        collapse: &crate::search_dsl::CollapseSpec,
        result: &mut crate::engine::EngineSearchResult,
    ) -> QuorixResult<()> {
        for (name, parsed) in &collapse.inner_hits {
            let parsed = ParsedSearch {
                has_query: true,
                post_filter: self.parsed.post_filter.clone(),
                ..parsed.clone()
            };
            let mut inner = hit_request(&parsed);
            inner.index_name.clone_from(&request.index_name);
            inner.derived.clone_from(&request.derived);
            inner.max_result_window = request.max_result_window;
            // Sorting by score alone is the default order, and `stored_fields` is not read here.
            if matches!(inner.sort.as_slice(), [spec] if spec.field == quorix_search::SortField::Score && spec.order == quorix_search::SortOrder::Desc)
            {
                inner.sort.clear();
            }
            inner.stored_fields = None;
            let run = SearchRun {
                parsed: &parsed,
                ..*self
            };
            for (hit, extras) in result.response.hits.iter().zip(&mut result.hit_extras) {
                let value = hit
                    .fields
                    .get(&collapse.field)
                    .and_then(|values| values.first())
                    .and_then(|v| serde_json::to_value(v).ok())
                    .filter(|v| !v.is_null());
                let in_group = match value {
                    Some(value) => serde_json::json!({"match": {&collapse.field: value}}),
                    None => serde_json::json!({
                        "bool": {"must_not": [{"exists": {"field": &collapse.field}}]}
                    }),
                };
                let in_group = quorix_query::parse_query_dsl(&in_group.to_string())?;
                // Without a query the hits of a group have no score.
                let (must, filter) = if self.parsed.has_query {
                    (vec![request.query.clone()], vec![in_group])
                } else {
                    (Vec::new(), vec![request.query.clone(), in_group])
                };
                inner.query = Query::Bool(quorix_query::BoolQuery {
                    must,
                    filter,
                    should: Vec::new(),
                    must_not: Vec::new(),
                    minimum_should_match: None,
                    boost: 1.0,
                });
                let page = run.execute(&inner, None, false, keep_result)?;
                let mut bytes = Vec::with_capacity(256);
                write_hits(&mut bytes, &page.result, parsed.omit_total);
                let groups = extras
                    .get_or_insert_with(serde_json::Map::new)
                    .entry("inner_hits")
                    .or_insert_with(|| serde_json::json!({}));
                groups[name] = serde_json::json!({ "hits": crate::search_dsl::raw_json(bytes)? });
            }
        }
        Ok(())
    }

    /// The `fields`, `docvalue_fields` and `script_fields` of nested hits: those of the inner
    /// hits of a `nested` query over the same root documents.
    fn nested_top_hits_extras(
        &self,
        request: &SearchRequest,
        spec: &quorix_agg::TopHitsSpec,
        index: &str,
        keys: &[&TopHitKey],
        found: &mut TopHitsExtras,
    ) -> QuorixResult<()> {
        let mut wanted = serde_json::Map::new();
        for (name, text) in [
            ("script_fields", &spec.script_fields),
            ("fields", &spec.fields),
            ("docvalue_fields", &spec.docvalue_fields_raw),
        ] {
            if let Some(value) = text
                .as_deref()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok())
            {
                wanted.insert(name.to_owned(), value);
            }
        }
        if wanted.is_empty() || keys.is_empty() {
            return Ok(());
        }
        // Root ids by nested path.
        let mut paths: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for key in keys {
            let Some(place) = &key.nested else {
                continue;
            };
            let mut level = serde_json::from_str::<serde_json::Value>(place).ok();
            let mut path = Vec::new();
            while let Some(mut entry) = level {
                let Some(field) = entry.get("field").and_then(serde_json::Value::as_str) else {
                    break;
                };
                path.push(field.to_owned());
                level = entry.get_mut("_nested").map(serde_json::Value::take);
            }
            paths.entry(path.join(".")).or_default().push(&key.id);
        }
        // Every nested document of a root, not only the first few.
        wanted.insert("name".to_owned(), "_top".into());
        wanted.insert("size".to_owned(), 65_536.into());
        wanted.insert("_source".to_owned(), false.into());
        let chunk = request.max_result_window.clamp(1, 1000);
        for (path, mut ids) in paths {
            ids.sort_unstable();
            ids.dedup();
            for part in ids.chunks(chunk) {
                let body = serde_json::json!({
                    "size": part.len(),
                    "_source": false,
                    "track_total_hits": false,
                    "query": {"bool": {
                        "must": {"nested": {
                            "path": path,
                            "query": {"match_all": {}},
                            "inner_hits": wanted,
                        }},
                        "filter": {"ids": {"values": part}},
                    }},
                });
                let parsed = parse_search_request_with_limit(
                    body.to_string().as_bytes(),
                    &BTreeMap::new(),
                    self.engine.bool_max_clause_count(),
                )?;
                let mut inner = hit_request(&parsed);
                inner.index_name.clone_from(&request.index_name);
                inner.derived.clone_from(&request.derived);
                inner.max_result_window = request.max_result_window;
                let run = SearchRun {
                    parsed: &parsed,
                    named_queries: &[],
                    named_scores: false,
                    ..*self
                };
                let page = run.execute(&inner, None, false, keep_result)?;
                let mut bytes = Vec::with_capacity(256);
                write_hits(&mut bytes, &page.result, true);
                let hits = serde_json::from_slice::<serde_json::Value>(&bytes).map_err(|err| {
                    QuorixError::Internal {
                        reason: format!("failed to render top hits: {err}"),
                        caused_by: None,
                    }
                })?;
                let roots = hits.get("hits").and_then(serde_json::Value::as_array);
                for root in roots.into_iter().flatten() {
                    let nested = root
                        .pointer("/inner_hits/_top/hits/hits")
                        .and_then(serde_json::Value::as_array);
                    for hit in nested
                        .into_iter()
                        .flatten()
                        .filter_map(serde_json::Value::as_object)
                    {
                        if let Some(mut key) = crate::search_dsl::top_hit_key(hit)
                            && let Some(fields) = hit.get("fields")
                        {
                            index.clone_into(&mut key.index);
                            let extra =
                                serde_json::Map::from_iter([("fields".to_owned(), fields.clone())]);
                            found.insert(key, extra);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Runs the normal search over the documents a `top_hits` aggregation returned, so its hits
    /// get highlights, explanations, script fields, formatted fields and versions from the same
    /// code as the hits of the search itself. Every index is searched on its own, because two
    /// of them may hold the same `_id`; the security context is that of the request.
    fn top_hits_extras(
        &self,
        request: &SearchRequest,
        spec: &quorix_agg::TopHitsSpec,
        keys: &[TopHitKey],
    ) -> QuorixResult<TopHitsExtras> {
        let mut by_index: BTreeMap<&str, Vec<&TopHitKey>> = BTreeMap::new();
        for key in keys {
            by_index.entry(&key.index).or_default().push(key);
        }
        let mut found = TopHitsExtras::new();
        for (index, keys) in by_index {
            let Some(position) = self.scope.indices.iter().position(|name| name == index) else {
                continue;
            };
            let scope = self.scope.restrict(&[position]);
            let run = SearchRun {
                scope: &scope,
                ..*self
            };
            run.index_top_hits_extras(request, spec, index, &keys, &mut found)?;
        }
        Ok(found)
    }

    /// [`Self::top_hits_extras`] for the hits of the one index of the scope.
    fn index_top_hits_extras(
        &self,
        request: &SearchRequest,
        spec: &quorix_agg::TopHitsSpec,
        index: &str,
        keys: &[&TopHitKey],
        found: &mut TopHitsExtras,
    ) -> QuorixResult<()> {
        let raw = |text: &Option<String>| {
            text.as_deref()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok())
        };
        let chunk = request.max_result_window.clamp(1, 1000);
        let (nested_keys, root_keys): (Vec<&TopHitKey>, Vec<&TopHitKey>) =
            keys.iter().partition(|key| key.nested.is_some());
        self.nested_top_hits_extras(request, spec, index, &nested_keys, found)?;
        let mut unique: Vec<&String> = root_keys.iter().map(|key| &key.id).collect();
        unique.sort();
        unique.dedup();
        for part in unique.chunks(chunk) {
            let mut body = serde_json::json!({
                "size": part.len(),
                "_source": false,
                "track_total_hits": false,
                "version": spec.version,
                "seq_no_primary_term": spec.seq_no_primary_term,
                // Explanations run on the request query below, without the `_id` filter.
                "explain": false,
            });
            for (key, value) in [
                ("highlight", raw(&spec.highlight)),
                ("script_fields", raw(&spec.script_fields)),
                ("fields", raw(&spec.fields)),
                ("docvalue_fields", raw(&spec.docvalue_fields_raw)),
                (
                    "stored_fields",
                    spec.stored_names().map(|names| serde_json::json!(names)),
                ),
            ] {
                if let Some(value) = value {
                    body[key] = value;
                }
            }
            let parsed = parse_search_request_with_limit(
                body.to_string().as_bytes(),
                &BTreeMap::new(),
                self.engine.bool_max_clause_count(),
            )?;
            let mut inner = hit_request(&parsed);
            inner.index_name.clone_from(&request.index_name);
            inner.derived.clone_from(&request.derived);
            inner.max_result_window = request.max_result_window;
            let in_ids = quorix_query::parse_query_dsl(
                &serde_json::json!({"ids": {"values": part}}).to_string(),
            )?;
            // Highlights are computed for the query of the search.
            let (must, filter) = if self.parsed.has_query {
                (vec![request.query.clone()], vec![in_ids])
            } else {
                (Vec::new(), vec![request.query.clone(), in_ids])
            };
            inner.query = Query::Bool(quorix_query::BoolQuery {
                must,
                filter,
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
            let run = SearchRun {
                parsed: &parsed,
                named_queries: &[],
                named_scores: false,
                ..*self
            };
            let page = run.execute(&inner, None, false, keep_result)?;
            let explanations: std::collections::HashMap<&str, serde_json::Value> = if spec.explain {
                let docs: Vec<(usize, u32)> = page
                    .result
                    .response
                    .hits
                    .iter()
                    .map(|h| (h.segment_index, h.doc_id))
                    .collect();
                let explained = self
                    .engine
                    .explain_search_hits(self.scope, request, &docs, self.sec)?;
                page.result
                    .response
                    .hits
                    .iter()
                    .zip(explained)
                    .map(|(hit, exp)| {
                        let value =
                            serde_json::to_value(&exp).map_err(|err| QuorixError::Internal {
                                reason: format!("failed to render top hit explanation: {err}"),
                                caused_by: None,
                            })?;
                        Ok((
                            hit.id.as_str(),
                            crate::top_hits_support::explained_query(&value, self.parsed.has_query),
                        ))
                    })
                    .collect::<QuorixResult<_>>()?
            } else {
                std::collections::HashMap::new()
            };
            let mut bytes = Vec::with_capacity(256);
            write_hits(&mut bytes, &page.result, true);
            let hits = serde_json::from_slice::<serde_json::Value>(&bytes).map_err(|err| {
                QuorixError::Internal {
                    reason: format!("failed to render top hits: {err}"),
                    caused_by: None,
                }
            })?;
            let Some(items) = hits.get("hits").and_then(serde_json::Value::as_array) else {
                continue;
            };
            for item in items {
                let Some(id) = item.get("_id").and_then(serde_json::Value::as_str) else {
                    continue;
                };
                let mut extra = serde_json::Map::new();
                for key in [
                    "highlight",
                    "fields",
                    "inner_hits",
                    "_version",
                    "_seq_no",
                    "_primary_term",
                ] {
                    if let Some(value) = item.get(key) {
                        extra.insert(key.to_owned(), value.clone());
                    }
                }
                if let Some(value) = explanations.get(id) {
                    extra.insert("_explanation".to_owned(), value.clone());
                    let shard = self.engine.shard_of_document(index, id);
                    extra.insert(
                        "_shard".to_owned(),
                        serde_json::json!(format!("[{index}][{shard}]")),
                    );
                    extra.insert(
                        "_node".to_owned(),
                        serde_json::json!(self.engine.local_node().id.as_str()),
                    );
                }
                found.insert(
                    TopHitKey {
                        index: index.to_owned(),
                        id: id.to_owned(),
                        nested: None,
                    },
                    extra,
                );
            }
        }
        Ok(())
    }

    /// Limits a result to the first `limit` matching documents per shard unit.
    fn terminate_after(
        &self,
        request: &SearchRequest,
        limit: u64,
        result: &mut crate::engine::EngineSearchResult,
    ) -> QuorixResult<()> {
        let cap = usize::try_from(limit).unwrap_or(usize::MAX);
        if self.scope.has_unit_groups() || self.scope.indices.len() > 1 {
            let Some(mut limited) = self
                .engine
                .terminate_after_units(self.scope, request, cap, self.sec)?
            else {
                result.terminated_early = Some(false);
                return Ok(());
            };
            limited.aggregations_json = result.aggregations_json.take();
            limited.terminated_early = Some(true);
            *result = limited;
            return Ok(());
        }
        let exceeded_total = result.response.total_hits.value > limit;
        if !exceeded_total && result.response.hits.len() as u64 <= limit {
            result.terminated_early = Some(false);
            return Ok(());
        }
        if !request.sort.is_empty() {
            let first_ids =
                self.engine
                    .first_n_matching_ids(self.scope, &request.query, cap, self.sec)?;
            if !first_ids.is_empty() {
                let limited = SearchRequest {
                    query: Query::Ids(quorix_query::IdsQuery {
                        values: first_ids,
                        boost: 1.0,
                    }),
                    from: 0,
                    size: cap,
                    ..request.clone()
                };
                let mut limited = self
                    .engine
                    .search_scope(self.scope, &limited, self.sec, false)?;
                limited.response.total_hits.value = limit;
                limited.aggregations_json = result.aggregations_json.take();
                *result = limited;
            }
        } else {
            if exceeded_total {
                result.response.total_hits.value = limit;
            }
            result.response.hits.truncate(cap);
            result.hit_indices.truncate(cap);
        }
        result.terminated_early = Some(true);
        Ok(())
    }
}

/// What a scroll keeps between two pages besides its cursor.
struct ScrollState {
    scope: Arc<SearchScope>,
    parsed: ParsedSearch,
    named_queries: Vec<(String, Query)>,
    named_scores: bool,
    /// Best score of the whole result, repeated on every page.
    max_score: Option<f32>,
    /// Suggestions of the first page, repeated on every page.
    suggest_json: Option<String>,
    /// Indices of the search, with the ones that failed when it started.
    shards_total: u32,
    shards_unavailable: u32,
    failures: Vec<quorix_common::ShardSearchFailure>,
    created: Instant,
    /// Set once the context is registered; one that was refused is not a scroll.
    registered: Arc<std::sync::atomic::AtomicBool>,
    /// Set when the node that asked merges this scroll with those of other nodes.
    step: Option<steps::StepScroll>,
}

impl Drop for ScrollState {
    /// The context is freed (cleared, expired or evicted): every shard counts one scroll.
    fn drop(&mut self) {
        if !self.registered.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let lifetime = self.created.elapsed();
        self.scope.for_each_shard(|shard| {
            shard.stats.on_scroll_freed(lifetime);
        });
    }
}

/// Whether the parameters change how names of indices are resolved.
fn names_index_options(params: &BTreeMap<String, String>) -> QuorixResult<bool> {
    let states = params.get("expand_wildcards").map(String::as_str);
    Ok(param_bool(params, "ignore_unavailable", false)?
        || !param_bool(params, "allow_no_indices", true)?
        || !param_bool(params, "ignore_throttled", true)?
        || states.is_some_and(|states| states != "open"))
}

/// The key and the id that a search with a point in time repeats in its answer.
fn pit_id(request: &SearchRequest) -> Option<(&str, &str)> {
    request.pit.as_ref().map(|pit| ("pit_id", pit.id.as_str()))
}

/// Returns the next page of a scroll search.
pub(crate) fn run_scroll(
    engine: &SingleNodeEngine,
    scroll_id: &str,
    keep_alive: Option<&str>,
    sec: &SecurityContext,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    let started = Instant::now();
    if let Some(ka) = keep_alive {
        crate::keep_alive_limit::check_scroll_keep_alive(engine, ka)?;
    }
    let contexts = engine.search_contexts();
    let cursor = contexts
        .checkout_scroll_and_refresh(scroll_id, keep_alive, sec)?
        .cursor;
    let state = cursor
        .attachment
        .and_then(|a| a.downcast::<ScrollState>().ok())
        // A part of a scroll over several nodes is read only by the step of its page.
        .filter(|state| state.step.is_none())
        .ok_or_else(|| QuorixError::ResourceNotFound {
            resource_type: "scroll".to_owned(),
            resource_id: scroll_id.to_owned(),
            reason: format!("No search context found for id [{scroll_id}]"),
        })?;
    let mut result = if cursor.exhausted {
        suggest_only_result(
            started.elapsed(),
            engine.shard_total_of(&state.scope.resolved),
        )
    } else {
        let mut request = cursor.request;
        request.search_after = cursor.last_sort_values.clone();
        if cursor.total_hits.is_some() {
            request.track_total_hits = quorix_query::TrackTotalHits::Count(0);
        }
        let (scope, sec) = engine.scope_for_user(Arc::clone(&state.scope), sec)?;
        let run = SearchRun {
            engine,
            scope: &scope,
            parsed: &state.parsed,
            named_queries: &state.named_queries,
            named_scores: state.named_scores,
            sec: &sec,
            allow_partial: true,
        };
        let page = run.execute(&request, None, true, keep_result)?;
        let exhausted = page.result.response.hits.len() < request.size;
        contexts.update_scroll_cursor(
            scroll_id,
            page.last_sort_values.or(cursor.last_sort_values),
            exhausted,
        );
        let mut page_result = page.result;
        if let Some(sem) = crate::semantic_highlight::resolve_plan(
            state.parsed.highlight.as_ref(),
            &request.query,
            state.parsed.semantic_highlighting_batch,
        ) {
            crate::semantic_highlight::apply_to_engine_result(
                engine,
                &sem,
                &mut page_result,
                &sec,
            )?;
        }
        page_result
    };
    if let Some(total) = cursor.total_hits {
        result.response.total_hits = total;
    }
    result.shards_total = state.shards_total;
    result.shards_unavailable = state.shards_unavailable;
    let page_failures = std::mem::take(&mut result.failures);
    result.failures.clone_from(&state.failures);
    result.failures.extend(page_failures);
    result.response.max_score = state.max_score;
    result.suggest_json.clone_from(&state.suggest_json);
    // Without a new time the context ends with this page, so it names no id.
    let next = keep_alive.map(|_| ("_scroll_id", scroll_id));
    write_search_response(out, &result, false, None, next);
    Ok(())
}

/// The answer for a search that fails while the results of the shards are put together: a
/// failed fetch phase that names the exception as its cause.
fn reduce_failure_envelope(
    cause: quorix_common::CausedBy,
    status: StatusCode,
) -> OpenSearchErrorEnvelope {
    let mut error = OpenSearchErrorBody::from_root_cause(
        RootCause::new("search_phase_execution_exception", ""),
        Some(Box::new(cause)),
    );
    error.root_cause.clear();
    error.phase = Some("fetch".to_owned());
    error.grouped = Some(true);
    error.failed_shards = Some(Vec::new());
    OpenSearchErrorEnvelope {
        error,
        status: status.as_u16(),
    }
}

/// The answer for a search that tried to create more buckets than `search.max_buckets` allows,
/// or whose pipeline aggregations cannot add up.
pub(crate) fn too_many_buckets_envelope(err: &QuorixError) -> Option<OpenSearchErrorEnvelope> {
    match err {
        QuorixError::CircuitBreaking {
            reason,
            bytes_limit,
            ..
        } => {
            let detail = reason.strip_prefix(crate::engine::TOO_MANY_BUCKETS_MARKER)?;
            let mut cause = quorix_common::CausedBy::new("too_many_buckets_exception", detail);
            cause.max_buckets = Some(*bytes_limit);
            Some(reduce_failure_envelope(
                cause,
                StatusCode::SERVICE_UNAVAILABLE,
            ))
        }
        QuorixError::AggregationExecution { reason }
            if reason.starts_with("buckets_path must reference") =>
        {
            let cause = quorix_common::CausedBy::new("aggregation_execution_exception", reason);
            Some(reduce_failure_envelope(
                cause,
                StatusCode::INTERNAL_SERVER_ERROR,
            ))
        }
        _ => None,
    }
}

/// The error answer of a search failure whose type or status OpenSearch changes, if any.
pub(crate) fn search_failure_envelope(err: &QuorixError) -> Option<OpenSearchErrorEnvelope> {
    if let Some(envelope) = too_many_buckets_envelope(err) {
        return Some(envelope);
    }
    if let QuorixError::Parsing { reason, .. } = err
        && reason.contains("JSON document root must be an object")
    {
        let mut envelope = crate::server::err_to_http_envelope(err);
        let stripped = envelope
            .error
            .reason
            .strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
            .unwrap_or(&envelope.error.reason)
            .to_owned();
        envelope.error.error_type = "json_parse_exception".to_owned();
        envelope.error.reason = stripped.clone();
        for rc in &mut envelope.error.root_cause {
            rc.error_type = "json_parse_exception".to_owned();
            rc.reason = stripped.clone();
        }
        return Some(envelope);
    }
    None
}

/// Parses and validates a search request without running it. Returns whether it only asks for
/// suggestions.
pub(crate) fn precheck_search(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
) -> QuorixResult<bool> {
    let rewritten_body = crate::search_dsl::rewrite_stored_scripts(engine, body)?;
    let effective_body = rewritten_body.as_deref().unwrap_or(body);
    let parsed =
        parse_search_request_with_limit(effective_body, params, engine.bool_max_clause_count())?;
    validate_search_options(&parsed, expr, params).map_err(|err| match err {
        QuorixError::Search { .. } => {
            crate::engine::failed_phase(1, vec![engine.shard_failure("", err)])
        }
        other => other,
    })?;
    Ok(parsed.suggest_only)
}

pub(crate) fn decode_header_filters(
    engine: &SingleNodeEngine,
    headers: &hyper::HeaderMap,
) -> QuorixResult<Option<BTreeMap<String, Vec<String>>>> {
    let marker = headers
        .get(crate::cluster_service::NODE_CALL_HEADER)
        .and_then(|v| v.to_str().ok());
    if !engine.cluster().is_node_call(marker) {
        return Ok(None);
    }
    let Some(raw) = headers.get(crate::remote_search::FILTERS_HEADER) else {
        return Ok(None);
    };
    let text = raw.to_str().map_err(|_| QuorixError::IllegalArgument {
        reason: "invalid index filters header: not valid UTF-8".to_owned(),
    })?;
    crate::remote_search::decode_index_filters(text).map(Some)
}

fn apply_explicit_filters(
    resolved: &mut quorix_index::ResolvedTarget,
    filters: &BTreeMap<String, Vec<String>>,
) {
    resolved.index_filters = filters
        .iter()
        .filter(|(name, list)| !list.is_empty() && resolved.indices.contains(*name))
        .map(|(name, list)| (name.clone(), list.clone()))
        .collect();
}

pub(crate) fn run_search(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    out: &mut Vec<u8>,
    status: Option<u16>,
) -> QuorixResult<()> {
    run_search_with_filters(engine, expr, body, params, sec, None, out, status)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_search_with_filters(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    explicit_filters: Option<&BTreeMap<String, Vec<String>>>,
    out: &mut Vec<u8>,
    status: Option<u16>,
) -> QuorixResult<()> {
    let running = engine.request_stats().begin(None);
    let tell = match params.get("phase_took") {
        Some(_) => param_bool(params, "phase_took", false)?,
        None => engine.default_phase_took(),
    };
    let start = out.len();
    let (result, spent) = crate::request_phases::collect(|| {
        // The whole search sees one `now`.
        moment::at(Some(moment::now_millis()), || {
            crate::ml_handler::with_ml_caller_security(sec, || {
                run_search_as_with_filters(
                    engine,
                    expr,
                    body,
                    params,
                    sec,
                    explicit_filters,
                    out,
                    status,
                    None,
                )
            })
        })
    });
    result?;
    running.finish();
    if tell {
        const BEFORE: &[u8] = b",\"timed_out\":";
        if let Some(at) = out[start..]
            .windows(BEFORE.len())
            .position(|window| window == BEFORE)
        {
            let member = format!(",{}", crate::request_phases::phase_took(&spent));
            out.splice(start + at..start + at, member.into_bytes());
        }
    }
    Ok(())
}

/// [`run_search`], or with `step` only its query step over the indices that the step names.
#[allow(clippy::too_many_arguments)]
fn run_search_as(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    out: &mut Vec<u8>,
    status: Option<u16>,
    step: Option<&steps::Asked<'_>>,
) -> QuorixResult<()> {
    run_search_as_with_filters(engine, expr, body, params, sec, None, out, status, step)
}

#[allow(clippy::too_many_arguments)]
fn run_search_as_with_filters(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    explicit_filters: Option<&BTreeMap<String, Vec<String>>>,
    out: &mut Vec<u8>,
    status: Option<u16>,
    step: Option<&steps::Asked<'_>>,
) -> QuorixResult<()> {
    let ignore = param_bool(params, "ignore_unavailable", false)?;
    let allow = param_bool(params, "allow_no_indices", true)?;
    let dated = match expr {
        Some(names) if names.contains('<') => Some(crate::index_date_math::resolve_text(names)?),
        _ => None,
    };
    let expr = dated.as_deref().or(expr);
    let rewritten_body = crate::search_dsl::rewrite_stored_scripts(engine, body)?;
    let rollup = if step.is_none() {
        crate::rollup_search::prepare(
            engine,
            expr,
            rewritten_body.as_deref().unwrap_or(body),
            params,
            ignore,
            allow,
        )?
    } else {
        crate::rollup_search::Prepared::default()
    };
    let effective_body = rollup
        .body
        .as_deref()
        .or(rewritten_body.as_deref())
        .unwrap_or(body);
    let resolved_body = engine.resolve_terms_lookups_in_body(effective_body, sec)?;
    let effective_body = resolved_body.as_deref().unwrap_or(effective_body);
    let (percolated, percolate_matches) =
        if effective_body.windows(11).any(|w| w == b"\"percolate\"") {
            let targets = match step {
                Some(asked) => asked.indices().to_vec(),
                None => engine.resolve_search_targets(expr, ignore, allow)?.indices,
            };
            match engine.resolve_percolate_in_body(&targets, effective_body, sec)? {
                Some((bytes, matches)) => (Some(bytes), Some(Arc::new(matches))),
                None => (None, None),
            }
        } else {
            (None, None)
        };
    let effective_body = percolated.as_deref().unwrap_or(effective_body);
    // Like any other shard failure, a script nobody stored is reported once the indices are known.
    let missing_script = crate::search_dsl::missing_stored_script(effective_body);
    let parsed_body = match &missing_script {
        Some(_) => b"{}",
        None => effective_body,
    };
    let (mut parsed, shard_parse_error) =
        match quorix_query::sltr::scoped(crate::ltr_sltr::resolver_for(engine, sec), || {
            parse_search_request_with_limit(parsed_body, params, engine.bool_max_clause_count())
        }) {
            Ok(parsed) => (
                parsed,
                missing_script.map(|id| QuorixError::ResourceNotFound {
                    resource_type: "script".to_owned(),
                    reason: format!("unable to find script [{id}] in cluster state"),
                    resource_id: id,
                }),
            ),
            Err(err @ QuorixError::QueryShard { .. }) => (
                parse_search_request_with_limit(b"{}", params, engine.bool_max_clause_count())?,
                Some(err),
            ),
            Err(err) if crate::query_param_errors::raised_on_shards(&err) => (
                parse_search_request_with_limit(b"{}", params, engine.bool_max_clause_count())?,
                Some(crate::query_param_errors::shard_failure(err)),
            ),
            Err(err) => return Err(err),
        };
    parsed.percolate = percolate_matches;
    // A search option that a shard refuses fails on the shards, after the indices are known.
    let options_error = match validate_search_options(&parsed, expr, params) {
        _ if shard_parse_error.is_some() => shard_parse_error,
        Err(err @ QuorixError::Search { .. }) => Some(err),
        Err(err) => return Err(err),
        Ok(()) => None,
    };
    let typed_keys = typed_keys_requested(params);
    let scroll = params.get("scroll");
    if let Some(ka) = scroll {
        crate::keep_alive_limit::check_scroll_keep_alive(engine, ka)?;
    }
    let mut request = hit_request(&parsed);
    if scroll.is_some() {
        request.track_total_hits = quorix_query::TrackTotalHits::Accurate;
    }
    for (name, boost) in &parsed.indices_boost {
        // The first entry that names an index wins.
        for index in engine
            .resolve_search_targets(Some(name), ignore, allow)?
            .indices
        {
            request.index_boosts.push((index, *boost));
        }
    }

    // A point in time brings its own indices and segments.
    let open_scope = match &request.pit {
        Some(pit) => {
            if let Some(ka) = &pit.keep_alive {
                crate::keep_alive_limit::check_pit_keep_alive(engine, ka)?;
            }
            let pinned = engine.open_pit_scope(pit, sec)?;
            if let Some(step) = step
                && (step.shard_bases().is_some() || step.slice_shards().is_some())
            {
                let mut cloned = (*pinned).clone();
                if let Some(bases) = step.shard_bases() {
                    cloned.shard_bases = bases.clone();
                }
                if let Some(slices) = step.slice_shards() {
                    cloned.slice_shards = slices.clone();
                }
                Arc::new(cloned)
            } else {
                pinned
            }
        }
        None => {
            refuse_remote_indices(expr)?;
            let expand_closed = match params.get("expand_wildcards") {
                Some(raw) => {
                    let mut closed = false;
                    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        match tok {
                            "closed" | "all" => closed = true,
                            "open" | "hidden" | "none" => {}
                            other => {
                                return Err(QuorixError::IllegalArgument {
                                    reason: format!("No valid expand wildcard value [{other}]"),
                                });
                            }
                        }
                    }
                    closed
                }
                None => false,
            };
            let resolved =
                engine.resolve_search_targets_expanding(expr, ignore, allow, expand_closed)?;
            let mut resolved = engine.searchable_targets(resolved, sec)?;
            engine.restrict_search_routing(&mut resolved, expr, params)?;
            if let Some(step) = step {
                resolved
                    .indices
                    .retain(|name| step.indices().contains(name));
                match step.index_filters() {
                    Some(filters) => apply_explicit_filters(&mut resolved, filters),
                    None => resolved
                        .index_filters
                        .retain(|name, _| resolved.indices.contains(name)),
                }
                let step_units = step.units();
                if !step_units.is_empty() {
                    engine.check_local_in_sync_units(&resolved.indices, step_units)?;
                    for name in &resolved.indices {
                        if let Some(list) = step_units.get(name) {
                            resolved
                                .index_shards
                                .insert(name.clone(), list.iter().copied().collect());
                        }
                    }
                }
            } else if let Some(filters) = explicit_filters {
                apply_explicit_filters(&mut resolved, filters);
            }
            let mut opened = engine.open_search_scope(resolved)?;
            if let Some(step) = step {
                if let Some(bases) = step.shard_bases() {
                    opened.shard_bases = bases.clone();
                }
                if let Some(slices) = step.slice_shards() {
                    opened.slice_shards = slices.clone();
                }
            }
            opened.stats_groups = crate::stats_counters::search_stats_groups(effective_body);
            Arc::new(opened)
        }
    };
    let (scope, limited_sec) = engine.scope_for_user(Arc::clone(&open_scope), sec)?;
    let sec = &limited_sec;
    let allow_partial = allow_partial_results(engine, params)?;
    let total_indices = scope.indices.len();
    let total_shards = engine.shard_total_of(&scope.resolved);
    if let Some(err) = options_error {
        let failures = if scope.has_unit_groups() {
            scope
                .snapshot
                .units
                .iter()
                .map(|unit| {
                    engine.unit_failure(
                        &scope.indices[unit.target],
                        unit.shard.key.shard,
                        err.clone(),
                    )
                })
                .collect()
        } else {
            scope
                .indices
                .iter()
                .map(|index| engine.shard_failure(index, err.clone()))
                .collect()
        };
        return Err(crate::engine::failed_phase(
            total_shards.max(1) as usize,
            failures,
        ));
    }
    if !engine.allow_expensive_queries() {
        let mut refused = Vec::new();
        for index in &scope.indices {
            let one = std::slice::from_ref(index);
            let kind = |field: &str| engine.field_kind(one, field);
            if let Some(err) = scope.filters_for(index).iter().find_map(|filter| {
                let filter = quorix_query::parse_query_dsl(filter).ok()?;
                crate::search_limits::check_expensive(&filter, &kind).err()
            }) {
                refused.push(engine.shard_failure(index, QuorixError::query_creation_failed(err)));
            }
        }
        if !refused.is_empty() {
            return Err(crate::engine::failed_phase(total_indices, refused));
        }
    }
    // Every index checks the request alone; the ones that fail are left out.
    // A step with no index left still answers: the other nodes may have some.
    let (kept, mut failures) = if step.is_some() && allow_partial {
        probe_indices_with_scope(
            engine,
            &scope.indices,
            Some(&scope),
            &parsed,
            &request,
            scroll.is_some(),
        )?
    } else {
        check_indices_with_scope(
            engine,
            &scope.indices,
            Some(&scope),
            &parsed,
            &request,
            scroll.is_some(),
            allow_partial,
        )?
    };
    let (open_scope, scope) = if kept.len() == total_indices {
        (open_scope, scope)
    } else {
        (
            Arc::new(open_scope.restrict(&kept)),
            Arc::new(scope.restrict(&kept)),
        )
    };
    request.index_name = scope.indices.first().cloned().unwrap_or_default();
    apply_index_limits(
        engine,
        &scope.indices,
        &parsed,
        scroll.is_some(),
        &mut request,
    )?;

    if let Some(step) = step {
        let prepared = steps::Prepared {
            engine,
            open_scope: &open_scope,
            scroll: scroll.map(String::as_str),
            scope: &scope,
            parsed: &parsed,
            request: &request,
            body: effective_body,
            sec,
            allow_partial,
            total_shards,
            pre_filter_shard_size: params
                .get("pre_filter_shard_size")
                .and_then(|v| v.parse::<u32>().ok()),
        };
        return match step {
            steps::Asked::Query { message, peer } => {
                steps::query(message, peer, &prepared, failures, out)
            }
            steps::Asked::Dfs { message } => steps::dfs(message, &prepared, failures, out),
        };
    }

    // Suggest-only request: the suggesters run, no query phase does.
    if parsed.suggest_only
        && let Some(suggest) = &parsed.suggest
    {
        let started = Instant::now();
        let (suggest_json, suggest_failures) =
            engine.suggest_json(&scope, suggest, typed_keys, &request.source_filter, sec)?;
        let mut result = suggest_only_result(started.elapsed(), total_shards);
        failures.extend(suggest_failures);
        result.failures = failures;
        result.suggest_json = Some(suggest_json);
        write_search_response(out, &result, parsed.omit_total, status, pit_id(&request));
        return Ok(());
    }

    let active_pipeline = if step.is_none() {
        active_search_pipeline(engine, parsed.search_pipeline.as_deref(), &scope.indices)?
    } else {
        None
    };
    let want_telemetry = parsed.verbose_pipeline || parsed.profile;
    let mut telemetry = active_pipeline
        .as_ref()
        .filter(|_| want_telemetry)
        .map(|p| quorix_search::PipelineExecutionTelemetry::new(&p.id));

    if let Some(ref pipeline) = active_pipeline {
        crate::pipeline_source::export(&parsed, &mut request);
        pipeline.execute_request_processors(&mut request, telemetry.as_mut())?;
        crate::pipeline_source::import(&mut parsed, &request);
        pipeline.execute_phase_results_processors(&mut request, telemetry.as_mut())?;
        for proc in &pipeline.phase_results_processors {
            match proc {
                quorix_search::PhaseResultsProcessor::NormalizationProcessor { .. } => {
                    engine.neural_stats().record_normalization_processor();
                }
                quorix_search::PhaseResultsProcessor::ScoreRankerProcessor { .. } => {
                    engine.neural_stats().record_score_ranker_processor();
                }
            }
        }
    }

    let request_cache_param_allows = params
        .get("request_cache")
        .is_none_or(|v| !v.eq_ignore_ascii_case("false"));
    let body_has_dynamic_token = effective_body.windows(4).any(|w| w == b"\"now")
        || effective_body.windows(12).any(|w| w == b"random_score");
    let is_agg_or_count_only = parsed.aggs.is_some() || !parsed.omit_total;
    let request_cache_eligible = request.size == 0
        && failures.is_empty()
        && is_agg_or_count_only
        && request_cache_param_allows
        && scope.resolved.unassigned_shards == 0
        && !request.explain
        && scroll.is_none()
        && request.pit.is_none()
        && !parsed.profile
        && !parsed.verbose_pipeline
        && active_pipeline.is_none()
        && status.is_none()
        && !body_has_dynamic_token
        // The answer of a rollup search is repaired after the search; the body that the cache
        // would key on is the rewritten one, which several searches share.
        && rollup.body.is_none()
        && parsed.sltr_queries.is_empty()
        && parsed.ltr_log_specs.is_empty()
        && sec.dls.is_unrestricted()
        && sec.fls.is_unrestricted()
        && sec.masking.is_empty();
    let request_cache_key = if request_cache_eligible {
        engine
            .request_cache_snapshot(&scope)
            .map(|shard_generations| {
                use std::fmt::Write as _;
                let mut query_params = String::new();
                for (k, v) in params {
                    if k == "request_cache" {
                        continue;
                    }
                    let _ = write!(query_params, "{}:{}:{}:{};", k.len(), k, v.len(), v);
                }
                // An alias finds the documents that its filter and routing leave over; the same
                // index under its own name, or under another alias, finds others.
                for (index, filters) in &scope.resolved.index_filters {
                    for filter in filters {
                        let _ = write!(query_params, "filter:{index}:{}:{filter};", filter.len());
                    }
                }
                crate::engine::RequestCacheKey {
                    shard_generations,
                    security_epoch: sec.security_epoch,
                    principal_id: sec.principal.username.clone(),
                    tenant: sec.tenant.clone(),
                    body: effective_body.to_vec(),
                    query_params,
                }
            })
    } else {
        None
    };
    if let Some(ref key) = request_cache_key
        && let Some(cached) = engine.get_request_cache(key)
    {
        scope.note_request_cache(true);
        out.extend_from_slice(&cached);
        return Ok(());
    }
    if request_cache_key.is_some() {
        scope.note_request_cache(false);
    }

    let search_started = Instant::now();
    let mut named_queries = if effective_body.windows(7).any(|w| w == b"\"_name\"") {
        extract_named_queries(effective_body)
    } else {
        Vec::new()
    };
    for sltr in &parsed.sltr_queries {
        if let Some(name) = &sltr.name
            && !named_queries.iter().any(|(existing, _)| existing == name)
        {
            named_queries.push((name.clone(), Query::Sltr(sltr.clone())));
        }
    }
    let named_scores = params
        .get("include_named_queries_score")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let can_match = crate::request_phases::run(
        engine.request_stats(),
        crate::request_phases::Phase::CanMatch,
        || {
            crate::can_match::filter_scope(
                engine,
                &scope,
                &crate::can_match::CanMatchInput {
                    query: &request.query,
                    aggs: parsed.aggs.as_ref(),
                    has_suggest: parsed.suggest.is_some(),
                    pre_filter_shard_size: params
                        .get("pre_filter_shard_size")
                        .and_then(|v| v.parse::<u32>().ok()),
                    total_shards,
                    dfs: request.dfs_statistics,
                    sort: &request.sort,
                    search_after: request.search_after.as_deref(),
                    omit_total: parsed.omit_total,
                },
                sec,
            )
        },
    );
    let (open_scope, exec_scope) = if let Some(kept_units) = &can_match.kept_units {
        (
            Arc::new(open_scope.restrict_units(kept_units)),
            Arc::new(scope.restrict_units(kept_units)),
        )
    } else if can_match.kept.len() == scope.indices.len() {
        (open_scope, Arc::clone(&scope))
    } else {
        (
            Arc::new(open_scope.restrict(&can_match.kept)),
            Arc::new(scope.restrict(&can_match.kept)),
        )
    };
    let run = SearchRun {
        engine,
        scope: &exec_scope,
        parsed: &parsed,
        named_queries: &named_queries,
        named_scores,
        sec,
        allow_partial,
    };
    let SearchPage {
        mut result,
        last_sort_values,
        scope: kept_scope,
        kept: kept_after,
    } = run.execute(&request, parsed.aggs.as_ref(), scroll.is_some(), |result| {
        let Some(pipeline) = &active_pipeline else {
            return Ok(());
        };
        let neural = engine.neural_provider();
        pipeline.execute_response_processors_with_neural(
            &mut result.response,
            Some(&request),
            neural.as_deref(),
            telemetry.as_mut(),
        )?;
        // Keep `hit_indices` aligned after `truncate_hits`, `collapse`, or `rerank`.
        result.hit_indices = result
            .response
            .hits
            .iter()
            .map(|h| h.index.clone())
            .collect();
        result.pipeline_telemetry = telemetry.take();
        Ok(())
    })?;
    if let Some(sem) = crate::semantic_highlight::resolve_plan(
        parsed.highlight.as_ref(),
        &request.query,
        parsed.semantic_highlighting_batch,
    ) {
        crate::semantic_highlight::apply_to_engine_result(engine, &sem, &mut result, sec)?;
    }
    // What the rest of the request reads is what did not fail.
    let open_scope = if kept_after.len() == exec_scope.indices.len() {
        open_scope
    } else {
        Arc::new(open_scope.restrict(&kept_after))
    };
    let scope = Arc::new(kept_scope);
    let run = SearchRun {
        scope: &scope,
        ..run
    };
    failures.append(&mut result.failures);
    result.failures = failures;
    result.shards_total = total_shards + scope.resolved.unassigned_shards;
    result.shards_unavailable = scope.resolved.unassigned_shards;
    let batch = params
        .get("batched_reduce_size")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(crate::reduce_phases::DEFAULT_BATCH);
    result.num_reduce_phases = crate::reduce_phases::phases(total_shards as usize, batch);
    result.shards_skipped = can_match.skipped;
    if let Some(suggest) = &parsed.suggest {
        let suggest_started = std::time::Instant::now();
        let (suggest_json, suggest_failures) =
            engine.suggest_json(&scope, suggest, typed_keys, &request.source_filter, sec)?;
        let suggest_took = suggest_started.elapsed();
        scope.for_each_shard(|shard| {
            shard.stats.on_suggest(suggest_took, &scope.stats_groups);
        });
        result.suggest_json = Some(suggest_json);
        result.failures.extend(suggest_failures);
    }
    if let (Some(json), Some(tree)) = (result.aggregations_json.as_mut(), parsed.aggs.as_ref()) {
        let inner_hits = quorix_query::joining::query_has_inner_hits(&request.query);
        *json = enrich_top_hits_in_aggregations(json, tree, inner_hits, &mut |_, spec, keys| {
            run.top_hits_extras(&request, spec, keys)
        })?;
        // After the search layer: it needs the `_id` that `stored_fields: _none_` hides.
        let only_index = match scope.indices.as_slice() {
            [only] => only,
            _ => &request.index_name,
        };
        *json = inject_top_hits_index_in_aggregations(json, tree, only_index)?;
        if typed_keys {
            *json = apply_typed_keys_to_aggregations(json, tree, &|field| {
                engine.field_or_flat_leaf_type_for_targets(&scope.indices, field)
            })?;
        }
        // OpenSearch only emits `terminated_early: true` on `size: 0` agg queries whose count
        // can terminate early (e.g. `match_all`, `term`, `match`, `exists`, not `range`).
        if result.terminated_early.is_none()
            && request.size == 0
            && parsed.post_filter.is_none()
            && !scope.snapshot.segments.is_empty()
            && !engine.scope_has_nested_fields(&scope)
            && !steps::aggs_skip_early_termination(tree)
            && steps::query_supports_early_termination(&request.query)
        {
            result.terminated_early = Some(true);
        }
    }
    crate::rollup_search::finish(&rollup, &mut result.aggregations_json);

    if parsed.profile {
        let run_hits = |scope: &SearchScope,
                        variant: &ParsedSearch,
                        variant_request: &SearchRequest,
                        named: bool| {
            let probe = SearchRun {
                scope,
                parsed: variant,
                named_queries: if named { &named_queries } else { &[] },
                ..run
            };
            probe
                .execute(variant_request, None, false, keep_result)
                .map(|_| ())
        };
        let profile = crate::profile::build(&crate::profile::ProfileInput {
            engine,
            scope: &scope,
            sec,
            body: effective_body,
            request: &request,
            parsed: &parsed,
            result: &result,
            run_hits: &run_hits,
        });
        result.profile = Some(profile);
    }

    let registered = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let scroll_id = match scroll {
        Some(keep_alive) => {
            let cursor = quorix_search::ScrollCursorState {
                last_sort_values,
                exhausted: result.response.hits.len() < request.size,
                total_hits: Some(result.response.total_hits),
                attachment: Some(Arc::new(ScrollState {
                    scope: Arc::clone(&open_scope),
                    parsed: ParsedSearch {
                        aggs: None,
                        suggest: None,
                        ..parsed.clone()
                    },
                    named_queries,
                    named_scores,
                    max_score: result.response.max_score,
                    suggest_json: result.suggest_json.clone(),
                    shards_total: result.shards_total,
                    shards_unavailable: result.shards_unavailable,
                    failures: result.failures.clone(),
                    created: Instant::now(),
                    registered: Arc::clone(&registered),
                    step: None,
                })),
                request: request.clone(),
            };
            // A shard that cannot open one more scroll context fails like any shard.
            Some(
                engine
                    .register_scroll(&open_scope, keep_alive, cursor, sec)
                    .map_err(|err| match err {
                        QuorixError::RejectedExecution { .. } => {
                            let failures = open_scope
                                .indices
                                .iter()
                                .map(|index| engine.shard_failure(index, err.clone()))
                                .collect();
                            crate::engine::failed_phase(open_scope.indices.len(), failures)
                        }
                        other => other,
                    })?,
            )
            .inspect(|_| registered.store(true, std::sync::atomic::Ordering::Release))
        }
        None => None,
    };

    let result_bytes: u64 = result
        .response
        .hits
        .iter()
        .map(|h| {
            h.source
                .as_ref()
                .map_or(0u64, |b| b.len() as u64)
                .saturating_add(h.full_source.as_ref().map_or(0u64, |b| b.len() as u64))
                .saturating_add(256)
        })
        .fold(0u64, u64::saturating_add)
        .saturating_mul(2);
    let _response_res = engine
        .breaker_registry()
        .reserve(quorix_common::BreakerKind::Request, result_bytes)?;
    let response_start = out.len();
    write_search_response(
        out,
        &result,
        parsed.omit_total,
        status,
        scroll_id
            .as_deref()
            .map(|id| ("_scroll_id", id))
            .or_else(|| pit_id(&request)),
    );
    drop(_response_res);
    if let Some(key) = request_cache_key
        && result.failures.is_empty()
        && !result.response.timed_out
    {
        engine.put_request_cache(
            key,
            hyper::body::Bytes::copy_from_slice(&out[response_start..]),
        );
    }
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    {
        let elapsed_ns = search_started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let memory_bytes = (body.len() + out.len() + result.response.hits.len() * 256) as u64;
        let cpu_ns = elapsed_ns.saturating_add(result.response.hits.len() as u64 * 1_000);
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let source = if body.is_empty() {
            None
        } else {
            std::str::from_utf8(body).ok().map(str::to_owned)
        };
        engine
            .top_queries_tracker()
            .record(quorix_plugins::QueryObservation {
                timestamp_ms,
                indices: scope.indices.clone(),
                search_type: "query_then_fetch".to_owned(),
                node_id: engine.local_node().id.as_str().to_owned(),
                total_shards: u64::from(engine.shard_total_of(&scope.resolved).max(1)),
                source,
                measurements: quorix_plugins::QueryMeasurements {
                    latency_ns: elapsed_ns.max(1),
                    cpu_ns: cpu_ns.max(1),
                    memory_bytes,
                },
            });
    }
    #[cfg(not(any(feature = "all-plugins", feature = "plugin-relevance")))]
    let _ = search_started;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _update body
// ---------------------------------------------------------------------------------------------

fn object_bytes(value: &ArenaValue<'_>, name: &str) -> QuorixResult<Bytes> {
    let ArenaValue::Object(_) = value else {
        return Err(QuorixError::Parsing {
            reason: format!("[{name}] must be an object"),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let mut out = Vec::with_capacity(128);
    write_arena_value(&mut out, value);
    Ok(Bytes::from(out))
}

fn arena_value_to_script_param(value: &ArenaValue<'_>) -> quorix_query::ScriptParam {
    match value {
        ArenaValue::Null => quorix_query::ScriptParam::Null,
        ArenaValue::Bool(b) => quorix_query::ScriptParam::Bool(*b),
        ArenaValue::Number(num) => {
            if let Some(i) = num.as_i64() {
                quorix_query::ScriptParam::Int(i)
            } else if let Some(f) = num.as_f64() {
                quorix_query::ScriptParam::Float(f)
            } else {
                quorix_query::ScriptParam::Null
            }
        }
        ArenaValue::Str(s) => quorix_query::ScriptParam::String((*s).to_owned()),
        ArenaValue::Array(items) => quorix_query::ScriptParam::Array(
            items.iter().map(arena_value_to_script_param).collect(),
        ),
        ArenaValue::Object(obj) => {
            let mut map = std::collections::BTreeMap::new();
            for f in obj.iter() {
                map.insert(f.key.to_owned(), arena_value_to_script_param(&f.value));
            }
            quorix_query::ScriptParam::Object(map)
        }
    }
}

fn parse_script_spec_arena(value: &ArenaValue<'_>) -> QuorixResult<quorix_query::ScriptSpec> {
    match value {
        ArenaValue::Str(src) => {
            let spec = quorix_query::ScriptSpec::painless(*src);
            spec.validate()?;
            Ok(spec)
        }
        ArenaValue::Object(obj) => {
            let mut spec = quorix_query::ScriptSpec::default();
            for f in obj.iter() {
                match (f.key, &f.value) {
                    ("source", ArenaValue::Str(s)) => spec.source = (*s).to_owned(),
                    ("lang", ArenaValue::Str(s)) => spec.lang = (*s).to_owned(),
                    ("params", ArenaValue::Object(params)) => {
                        for p in params.iter() {
                            spec.params
                                .insert(p.key.to_owned(), arena_value_to_script_param(&p.value));
                        }
                    }
                    (other, _) => {
                        return Err(QuorixError::Parsing {
                            reason: format!("unknown field [{other}] in [script]"),
                            line: None,
                            col: None,
                            caused_by: None,
                        });
                    }
                }
            }
            spec.validate()?;
            Ok(spec)
        }
        _ => Err(QuorixError::Parsing {
            reason: "[script] must be a string or object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn parse_update_body(body: &[u8]) -> QuorixResult<(UpdateRequest, Option<SourceFilter>)> {
    let mut request = UpdateRequest::default();
    let mut filter = None;
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: script or doc is missing;".to_owned(),
        });
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    for field in doc.root.iter() {
        match (field.key, &field.value) {
            ("doc", v) => request.doc = Some(object_bytes(v, "doc")?),
            ("upsert", v) => request.upsert = Some(object_bytes(v, "upsert")?),
            ("doc_as_upsert", ArenaValue::Bool(b)) => request.doc_as_upsert = *b,
            ("scripted_upsert", ArenaValue::Bool(b)) => request.scripted_upsert = *b,
            ("detect_noop", ArenaValue::Bool(b)) => request.detect_noop = *b,
            ("script", v) => request.script = Some(parse_script_spec_arena(v)?),
            ("_source", ArenaValue::Bool(true)) => filter = Some(SourceFilter::All),
            ("_source", ArenaValue::Bool(false)) => filter = Some(SourceFilter::None),
            ("_source", ArenaValue::Str(s)) => {
                filter = Some(SourceFilter::Filtered {
                    includes: s.split(',').map(|p| p.trim().to_owned()).collect(),
                    excludes: Vec::new(),
                });
            }
            ("_source", ArenaValue::Array(items)) => {
                filter = Some(SourceFilter::Filtered {
                    includes: items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect(),
                    excludes: Vec::new(),
                });
            }
            ("_source", ArenaValue::Object(obj)) => {
                let list = |key: &str| -> Vec<String> {
                    obj.get(key)
                        .map(|v| match v {
                            ArenaValue::Str(s) => vec![(*s).to_owned()],
                            ArenaValue::Array(items) => items
                                .iter()
                                .filter_map(|i| i.as_str().map(str::to_owned))
                                .collect(),
                            _ => Vec::new(),
                        })
                        .unwrap_or_default()
                };
                filter = Some(SourceFilter::Filtered {
                    includes: list("includes"),
                    excludes: list("excludes"),
                });
            }
            (other, _) => return Err(crate::doc_checks::unknown_update_field(other)),
        }
    }
    crate::doc_checks::validate_update(&request)?;
    Ok((request, filter))
}

// ---------------------------------------------------------------------------------------------
// _bulk
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BulkSourceRange {
    start: usize,
    end: usize,
}

impl BulkSourceRange {
    fn get(self, payload: &Bytes) -> &[u8] {
        &payload[self.start..self.end]
    }

    fn slice(self, payload: &Bytes) -> Bytes {
        payload.slice(self.start..self.end)
    }
}

struct OwnedBulkItem<'a> {
    op: BulkOp,
    index: Option<std::borrow::Cow<'a, str>>,
    id: Option<std::borrow::Cow<'a, str>>,
    routing: Option<std::borrow::Cow<'a, str>>,
    if_seq_no: Option<i64>,
    if_primary_term: Option<u64>,
    version: Option<u64>,
    version_type: Option<std::borrow::Cow<'a, str>>,
    retry_on_conflict: Option<u32>,
    pipeline: Option<std::borrow::Cow<'a, str>>,
    require_alias: Option<bool>,
    source_filter: Option<std::borrow::Cow<'a, str>>,
    source_loc: BulkSourceRange,
    parse_error: Option<String>,
}

fn extract_named_queries(body: &[u8]) -> Vec<(String, Query)> {
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(body) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(query_val) = root.get("query") {
        collect_named_query_clauses(query_val, &mut out);
    }
    // Queries of a rescore clause are named like the main query.
    let rescores = match root.get("rescore") {
        Some(serde_json::Value::Array(items)) => items.iter().collect(),
        Some(item) => vec![item],
        None => Vec::new(),
    };
    for rescore in rescores {
        if let Some(inner) = rescore.pointer("/query/rescore_query") {
            collect_named_query_clauses(inner, &mut out);
        }
    }
    out
}

fn collect_named_query_clauses(val: &serde_json::Value, out: &mut Vec<(String, Query)>) {
    let Some(obj) = val.as_object() else {
        return;
    };
    for (clause_type, inner) in obj {
        if clause_type == "bool" {
            if let Some(bobj) = inner.as_object() {
                for key in ["must", "should", "filter", "must_not"] {
                    match bobj.get(key) {
                        Some(serde_json::Value::Array(arr)) => {
                            for item in arr {
                                collect_named_query_clauses(item, out);
                            }
                        }
                        Some(item @ serde_json::Value::Object(_)) => {
                            collect_named_query_clauses(item, out);
                        }
                        _ => {}
                    }
                }
            }
            continue;
        }
        if let Some(inner_obj) = inner.as_object() {
            // Check direct `_name` on the clause body (e.g. `match_all`, `exists`, etc.)
            if let Some(name) = inner_obj.get("_name").and_then(serde_json::Value::as_str) {
                let mut cleaned = inner_obj.clone();
                cleaned.remove("_name");
                let mut wrapper = serde_json::Map::new();
                wrapper.insert(clause_type.clone(), serde_json::Value::Object(cleaned));
                if let Ok(json_bytes) = serde_json::to_vec(&serde_json::Value::Object(wrapper))
                    && let Ok(parsed_q) = quorix_query::parse_query_dsl_bytes(&json_bytes)
                {
                    out.push((name.to_owned(), parsed_q));
                }
            } else {
                // Check single-field sub-object `_name` (e.g. `match: { title: { _name, query } }`,
                // `term: { category: { _name, value } }`).
                for (field, fval) in inner_obj {
                    if let Some(fobj) = fval.as_object()
                        && let Some(name) = fobj.get("_name").and_then(serde_json::Value::as_str)
                    {
                        let mut cleaned_f = fobj.clone();
                        cleaned_f.remove("_name");
                        let mut cleaned_inner = inner_obj.clone();
                        cleaned_inner.insert(field.clone(), serde_json::Value::Object(cleaned_f));
                        let mut wrapper = serde_json::Map::new();
                        wrapper.insert(
                            clause_type.clone(),
                            serde_json::Value::Object(cleaned_inner),
                        );
                        if let Ok(json_bytes) =
                            serde_json::to_vec(&serde_json::Value::Object(wrapper))
                            && let Ok(parsed_q) = quorix_query::parse_query_dsl_bytes(&json_bytes)
                        {
                            out.push((name.to_owned(), parsed_q));
                        }
                    }
                }
            }
            if clause_type == "nested"
                && let Some(sub) = inner_obj.get("query")
            {
                collect_named_query_clauses(sub, out);
            }
        }
    }
}

fn bulk_item_concurrency(item: &OwnedBulkItem<'_>) -> QuorixResult<ConcurrencyCheck> {
    match (item.if_seq_no, item.if_primary_term) {
        (Some(seq), Some(term)) => {
            return Ok(ConcurrencyCheck::IfSeqNoAndTerm {
                if_seq_no: seq,
                if_primary_term: term,
            });
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: ifSeqNo is set, but primary term is [0];".to_owned(),
            });
        }
        (None, None) => {}
    }
    let version_type = match item.version_type.as_deref() {
        None | Some("internal") => VersionType::Internal,
        Some("external" | "external_gt") => VersionType::External,
        Some("external_gte") => VersionType::ExternalGte,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("No version type match [{other}]"),
            });
        }
    };
    if item.version.is_some() && version_type == VersionType::Internal {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: internal versioning can not be used for optimistic concurrency control. Please use `if_seq_no` and `if_primary_term` instead;".to_owned(),
        });
    }
    match item.version {
        Some(version) => Ok(ConcurrencyCheck::Version {
            version,
            version_type,
        }),
        None if version_type != VersionType::Internal => {
            Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: version type is set but version is missing;"
                    .to_owned(),
            })
        }
        None => Ok(ConcurrencyCheck::None),
    }
}

/// Permissions of the user for the items of one `_bulk` request, checked once per index and
/// operation.
struct BulkPermissions<'a> {
    engine: &'a SingleNodeEngine,
    sec: &'a SecurityContext,
    checked: hashbrown::HashMap<(String, &'static str), Option<QuorixError>>,
}

impl<'a> BulkPermissions<'a> {
    fn new(engine: &'a SingleNodeEngine, sec: &'a SecurityContext) -> Self {
        Self {
            engine,
            sec,
            checked: hashbrown::HashMap::new(),
        }
    }

    /// The error of an item that the user may not run on `index`.
    fn check(&mut self, index: &str, op: BulkOp) -> Option<QuorixError> {
        // Without roles there is nothing to look up for every document.
        self.sec.access.as_ref()?;
        self.checked
            .entry((index.to_owned(), op.as_str()))
            .or_insert_with(|| {
                crate::access::check_bulk_item(self.engine, self.sec, index, op).err()
            })
            .clone()
    }
}

/// Where one written item of a `_bulk` answer has its `_shards` object.
struct ItemMark {
    /// Offset of the first byte of the item (after the separating comma).
    start: usize,
    /// Offset at which the `_shards` object belongs.
    shards_at: usize,
    /// Offset after the last byte of the item.
    end: usize,
    index: String,
    key: Option<quorix_common::ShardKey>,
    /// Index into the list of flush outcomes (partial flushes followed by the final one).
    flush_gen: usize,
    wrote_wal: bool,
    action: &'static str,
    id: String,
    /// Answer of the write itself (a node without copies answers `1/1/0`).
    ack: crate::replication::ShardAck,
}

/// Fills the `_shards` of the written items. Each item reads only its own flush generation's WAL
/// error or replication ack so one failing unit or later flush never alters sibling items' answers.
fn with_shard_answers(
    results: Vec<u8>,
    marks: &[ItemMark],
    flushes: &[crate::engine::FlushOutcome],
    state: &quorix_common::ClusterState,
) -> (Vec<u8>, bool) {
    let mut out = Vec::with_capacity(results.len() + marks.len() * 48);
    let mut cursor = 0usize;
    let mut failed = false;
    let mut last_copies: Option<(&str, u64)> = None;
    let write_err = |out: &mut Vec<u8>, mark: &ItemMark, err: &QuorixError| {
        out.push(b'{');
        write_key(out, mark.action);
        out.push(b'{');
        write_key(out, "_index");
        write_json_str(out, &mark.index);
        out.push(b',');
        write_key(out, "_id");
        write_json_str(out, &mark.id);
        out.extend_from_slice(b",\"status\":");
        let mut err_json = Vec::new();
        let status = write_quorix_error(&mut err_json, err);
        write_u64(out, u64::from(status));
        out.extend_from_slice(b",\"error\":");
        out.extend_from_slice(&err_json);
        out.extend_from_slice(b"}}");
    };
    for mark in marks {
        let flushed = flushes.get(mark.flush_gen);
        if mark.wrote_wal
            && let Some(key) = mark.key
            && let Some(flushed) = flushed
            && let Some(err) = flushed.wal_errors.get(&key)
        {
            failed = true;
            out.extend_from_slice(&results[cursor..mark.start]);
            write_err(&mut out, mark, err);
            cursor = mark.end;
            continue;
        }
        let unit_ack = mark
            .key
            .and_then(|key| flushed.and_then(|f| f.acks.get(&key)));
        match unit_ack {
            Some(Err(err)) => {
                failed = true;
                out.extend_from_slice(&results[cursor..mark.start]);
                write_err(&mut out, mark, err);
            }
            Some(Ok(ack)) => {
                let copy_count = if let Some((cached, count)) = last_copies
                    && cached == mark.index.as_str()
                {
                    count
                } else {
                    let count = copies_of(state, &mark.index);
                    last_copies = Some((mark.index.as_str(), count));
                    count
                };
                out.extend_from_slice(&results[cursor..mark.shards_at]);
                write_shards(
                    &mut out,
                    &mark.index,
                    mark.key.map_or(0, |k| k.shard),
                    ack,
                    copy_count,
                );
                out.extend_from_slice(&results[mark.shards_at..mark.end]);
            }
            None => {
                let copy_count = if let Some((cached, count)) = last_copies
                    && cached == mark.index.as_str()
                {
                    count
                } else {
                    let count = copies_of(state, &mark.index);
                    last_copies = Some((mark.index.as_str(), count));
                    count
                };
                out.extend_from_slice(&results[cursor..mark.shards_at]);
                write_shards(
                    &mut out,
                    &mark.index,
                    mark.key.map_or(0, |k| k.shard),
                    &mark.ack,
                    copy_count,
                );
                out.extend_from_slice(&results[mark.shards_at..mark.end]);
            }
        }
        cursor = mark.end;
    }
    out.extend_from_slice(&results[cursor..]);
    (out, failed)
}

/// The `get` object of an `update` item that asked for the source back.
fn update_get_json(seq_no: i64, primary_term: u64, source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(source.len() + 64);
    out.extend_from_slice(b"{\"_seq_no\":");
    crate::json_out::write_i64(&mut out, seq_no);
    out.extend_from_slice(b",\"_primary_term\":");
    write_u64(&mut out, primary_term);
    out.extend_from_slice(b",\"found\":true,\"_source\":");
    out.extend_from_slice(source);
    out.push(b'}');
    out
}

/// An `index` action with `op_type=create` is a `create`, and answers as one.
fn item_op(meta: &crate::sax::BulkActionMeta<'_>) -> BulkOp {
    if meta.op == BulkOp::Index && meta.op_type_create {
        BulkOp::Create
    } else {
        meta.op
    }
}

pub(crate) fn run_bulk(
    engine: &SingleNodeEngine,
    payload: &Bytes,
    timeout: Option<std::time::Duration>,
    sec: &SecurityContext,
) -> QuorixResult<Vec<u8>> {
    let empty_ids = BTreeSet::new();
    execute_bulk(
        engine,
        payload,
        None,
        None,
        None,
        RefreshPolicy::None,
        false,
        None,
        timeout,
        sec,
        &SourceFilter::None,
        false,
        false,
        None,
        &empty_ids,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_bulk(
    engine: &SingleNodeEngine,
    payload: &Bytes,
    default_index: Option<&str>,
    default_pipeline: Option<&str>,
    default_routing: Option<&str>,
    refresh: RefreshPolicy,
    require_alias: bool,
    wait_for_active_shards: Option<String>,
    timeout: Option<std::time::Duration>,
    sec: &SecurityContext,
    default_source: &SourceFilter,
    error_trace: bool,
    pipeline_done: bool,
    resize_copy_target: Option<quorix_common::IndexUuid>,
    generated_ids: &BTreeSet<usize>,
) -> QuorixResult<Vec<u8>> {
    let started = Instant::now();
    // Validate UTF-8 once for the whole payload and frame NDJSON action lines; document bodies
    // are parsed once in Pass 2 (or on demand for update/pipeline/invalid-action/missing-index
    // items) so valid bulk documents avoid a second UTF-8 scan and second SAX parse.
    let payload_str = std::str::from_utf8(payload).map_err(|err| {
        crate::sax::parser::parsing_error(
            payload,
            err.valid_up_to(),
            format!("invalid UTF-8: {err}"),
        )
    })?;
    let mut pool = DocArenaPool::new();
    let mut items: Vec<OwnedBulkItem<'_>> = Vec::new();
    parse_bulk_ndjson_framed(payload_str, |meta, doc_range| {
        let source_loc = match doc_range {
            None => BulkSourceRange { start: 0, end: 0 },
            Some(range) => BulkSourceRange {
                start: range.start,
                end: range.end,
            },
        };
        items.push(OwnedBulkItem {
            op: item_op(meta),
            require_alias: meta.require_alias,
            source_filter: meta.source.clone(),
            index: meta.index.as_ref().map(|c| {
                // A name that cannot be resolved fails later as an invalid index name.
                if c.contains('<') {
                    let name = c.as_ref();
                    std::borrow::Cow::Owned(
                        crate::index_date_math::resolve_text(name)
                            .unwrap_or_else(|_| name.to_owned()),
                    )
                } else {
                    c.clone()
                }
            }),
            id: meta.id.clone(),
            routing: meta.routing.clone(),
            if_seq_no: meta.if_seq_no,
            if_primary_term: meta.if_primary_term,
            version: meta.version,
            version_type: meta.version_type.clone(),
            retry_on_conflict: meta.retry_on_conflict,
            pipeline: meta.pipeline.clone(),
            source_loc,
            parse_error: None,
        });
        Ok(())
    })?;
    if let Some(routing) = default_routing {
        // The `routing` of the URL is the default of every item that names none.
        for item in items.iter_mut().filter(|item| item.routing.is_none()) {
            item.routing = Some(std::borrow::Cow::Borrowed(routing));
        }
    }
    if items.is_empty() {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: no requests added;".to_owned(),
        });
    }
    // Preserve `validate_bulk_items` parity: malformed doc JSON suppresses action-line errors.
    for item in &mut items {
        let needs_check = item.index.as_deref().or(default_index).is_none()
            || (matches!(item.op, BulkOp::Update | BulkOp::Delete) && item.id.is_none())
            || item.id.as_deref().is_some_and(|id| id.len() > 512);
        if needs_check && item.op.requires_source_line() {
            let src = item.source_loc.get(payload);
            if let Err(err) = parse_document_dedup(src, &mut pool) {
                let reason = match err {
                    QuorixError::Parsing { reason, .. } => reason
                        .strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                        .unwrap_or(&reason)
                        .to_owned(),
                    other => other.to_string(),
                };
                item.parse_error = Some(reason);
            }
        }
    }

    crate::doc_checks::validate_bulk_items(items.iter().map(|item| {
        (
            item.parse_error.is_some(),
            matches!(item.op, BulkOp::Update | BulkOp::Delete),
            item.index.as_deref().or(default_index),
            item.id.as_deref(),
        )
    }))?;
    for item in &items {
        if item.parse_error.is_none()
            && let Some(idx) = item.index.as_deref().or(default_index)
        {
            crate::remote_clusters::refuse_remote_write(idx)?;
        }
    }

    let mut permissions = BulkPermissions::new(engine, sec);
    let denied: Vec<Option<QuorixError>> = items
        .iter()
        .map(|item| permissions.check(item.index.as_deref().or(default_index)?, item.op))
        .collect();

    // Per-index closed and write blocks are enforced per item below, matching OpenSearch `_bulk`.

    // Pass 1.5: batch ingest pipeline execution for `index`/`create` items sharing the same
    // `(initial_pipeline, final_pipeline)` so `text_embedding` and `sparse_encoding` coalesce
    // across the entire `_bulk` request into batched `NeuralInferenceProvider` calls.
    type PreprocessedBulkItem =
        QuorixResult<(String, Option<String>, Option<String>, Vec<u8>, bool)>;
    // A denied item never reaches a pipeline or a write path: it already has its result.
    let mut preprocessed: Vec<Option<PreprocessedBulkItem>> =
        denied.into_iter().map(|denied| denied.map(Err)).collect();
    let mut ingest_started: Option<std::time::Instant> = None;
    {
        type BulkPipelineKey = (Option<String>, Option<String>, Option<String>);
        let mut groups: BTreeMap<BulkPipelineKey, Vec<usize>> = BTreeMap::new();
        // Hoist pipeline resolution once per distinct `(index, override_pipeline)` per bulk.
        type PipelineCache<'a> =
            hashbrown::HashMap<(&'a str, Option<&'a str>), (Option<String>, Option<String>, bool)>;
        let mut pipeline_cache: PipelineCache<'_> = hashbrown::HashMap::new();
        if !pipeline_done {
            let bulk_state = engine.metadata_store().current_state();
            for (i, item) in items.iter().enumerate() {
                if item.parse_error.is_some()
                    || preprocessed[i].is_some()
                    || !matches!(item.op, BulkOp::Index | BulkOp::Create)
                {
                    continue;
                }
                let Some(index) = item.index.as_deref().or(default_index) else {
                    continue;
                };
                let override_p = item.pipeline.as_deref().or(default_pipeline);
                let (initial, final_p, has_semantic) = pipeline_cache
                    .entry((index, override_p))
                    .or_insert_with(|| {
                        let (init, fin) = engine.resolve_ingest_pipelines(index, override_p);
                        let sem = crate::semantic::index_has_semantic_fields(&bulk_state, index);
                        (init, fin, sem)
                    });
                if initial.is_some() || final_p.is_some() || *has_semantic {
                    let sem_idx = has_semantic.then(|| index.to_owned());
                    groups
                        .entry((initial.clone(), final_p.clone(), sem_idx))
                        .or_default()
                        .push(i);
                }
            }
        }
        if !groups.is_empty() {
            ingest_started = Some(std::time::Instant::now());
            let state = engine.metadata_store().current_state();
            let neural = engine.neural_provider();
            for ((initial, final_p, _sem_hint), idxs) in groups {
                let mut docs: Vec<crate::ingest::IngestDoc> = Vec::with_capacity(idxs.len());
                let mut valid_idxs: Vec<usize> = Vec::with_capacity(idxs.len());
                for &idx in &idxs {
                    let item = &items[idx];
                    let index = item.index.as_deref().or(default_index).unwrap_or("");
                    let src = item.source_loc.get(payload);
                    match crate::ingest::IngestDoc::from_json_source(
                        index.to_owned(),
                        item.id.as_deref().map(str::to_owned),
                        item.routing.as_deref().map(str::to_owned),
                        src,
                    ) {
                        Ok(d) => {
                            docs.push(d);
                            valid_idxs.push(idx);
                        }
                        Err(e) => {
                            preprocessed[idx] = Some(Err(e));
                        }
                    }
                }
                if docs.is_empty() {
                    continue;
                }
                let mut errs: Vec<Option<QuorixError>> =
                    crate::ml_handler::with_ml_caller_security(sec, || {
                        if initial.is_some() || final_p.is_some() {
                            match crate::ingest::PipelineExecutor::execute_batch_chain_with_neural(
                                &state,
                                initial.as_deref(),
                                final_p.as_deref(),
                                &mut docs,
                                neural.as_deref(),
                            ) {
                                Ok(errs) => Ok(errs),
                                Err(batch_err) => Err(batch_err),
                            }
                        } else {
                            Ok(vec![None; docs.len()])
                        }
                    })
                    .unwrap_or_else(|batch_err| {
                        for idx in &valid_idxs {
                            preprocessed[*idx] = Some(Err(batch_err.clone()));
                        }
                        Vec::new()
                    });
                if errs.is_empty() && !docs.is_empty() {
                    continue;
                }
                // Apply automatic semantic field ingestion grouped by effective target index
                // (a user pipeline may have rewritten `_index`).
                let mut by_target: BTreeMap<String, Vec<usize>> = BTreeMap::new();
                for (pos, doc) in docs.iter().enumerate() {
                    if doc.dropped || errs[pos].is_some() {
                        continue;
                    }
                    let Some(target_idx) =
                        crate::semantic::resolve_semantic_target_index(&state, &doc.index)
                    else {
                        continue;
                    };
                    if let Some(meta) = state.index_by_name(target_idx)
                        && quorix_index::mapping_has_semantic_fields(&meta.mapping)
                    {
                        by_target
                            .entry(target_idx.to_owned())
                            .or_default()
                            .push(pos);
                    }
                }
                crate::ml_handler::with_ml_caller_security(sec, || {
                    for (target_idx, positions) in by_target {
                        let Some(meta) = state.index_by_name(&target_idx) else {
                            continue;
                        };
                        crate::semantic::apply_semantic_fields_subset(
                            &meta.mapping,
                            engine.ml_state(),
                            &mut docs,
                            &mut errs,
                            &positions,
                            neural.as_deref(),
                        );
                    }
                });
                for ((idx, doc), err_opt) in valid_idxs.into_iter().zip(docs).zip(errs) {
                    // A pipeline may send the document to another index.
                    let err_opt = err_opt.or_else(|| permissions.check(&doc.index, items[idx].op));
                    if let Some(err) = err_opt {
                        preprocessed[idx] = Some(Err(err));
                    } else {
                        let bytes = doc.source_to_json_bytes();
                        preprocessed[idx] =
                            Some(Ok((doc.index, doc.id, doc.routing, bytes, doc.dropped)));
                    }
                }
            }
        }
    }
    let ingest_took =
        ingest_started.map(|at| u64::try_from(at.elapsed().as_millis()).unwrap_or(u64::MAX));

    // Pass 2: execute with strict per-item partial-success semantics. Eligible `index`/`create`
    // items targeting one existing index run through the concurrent hoisted-target fast path;
    // the remaining items fall back to the sequential write path.
    let mut results: Vec<u8> = Vec::with_capacity(items.len() * 160);
    let mut errors = false;
    let mut wal_batch = crate::engine::WriteBatch {
        wait_for_active_shards,
        timeout,
        deadline: Some(
            std::time::Instant::now()
                + timeout.unwrap_or(crate::active_shards::DEFAULT_WRITE_TIMEOUT),
        ),
        refresh: refresh.refreshes(),
        ..Default::default()
    };
    type PrecomputedItem = (
        QuorixResult<WriteOutcome>,
        Option<quorix_common::ShardKey>,
        usize,
    );
    let mut precomputed: Vec<Option<PrecomputedItem>> = (0..items.len()).map(|_| None).collect();
    {
        let mut raw_targets: hashbrown::HashMap<
            &str,
            Option<Vec<Arc<crate::engine::BulkIndexTarget>>>,
        > = hashbrown::HashMap::new();
        let mut candidate = vec![false; items.len()];
        let mut sequential_ids: hashbrown::HashSet<&str> = hashbrown::HashSet::new();
        let alias_state = items
            .iter()
            .any(|item| item.require_alias.unwrap_or(require_alias))
            .then(|| engine.metadata_store().current_state());
        // Pass A: identify fast-path candidates and collect `_id`s touched by sequential ops so
        // per-id ordering is always preserved.
        for (idx, item) in items.iter().enumerate() {
            let item_index = item.index.as_deref().or(default_index);
            let missing_required_alias = item.op != BulkOp::Delete
                && item.require_alias.unwrap_or(require_alias)
                && item_index.is_some_and(|name| {
                    alias_state
                        .as_ref()
                        .is_some_and(|state| state.alias(name).is_none())
                });
            let eligible = resize_copy_target.is_none()
                && item.parse_error.is_none()
                && !missing_required_alias
                && preprocessed[idx].is_none()
                && matches!(item.op, BulkOp::Index | BulkOp::Create)
                && item.routing.is_none()
                && item_index.is_some();
            if eligible {
                let index = item_index.expect("eligible index present");
                let target_opt = raw_targets
                    .entry(index)
                    .or_insert_with(|| engine.prepare_bulk_targets(index).ok().flatten());
                if let Some(targets) = target_opt
                    && (item.op == BulkOp::Create || targets[0].data_stream.is_none())
                    && bulk_item_concurrency(item).is_ok()
                {
                    candidate[idx] = true;
                    continue;
                }
            }
            if let Some(id) = item.id.as_deref() {
                sequential_ids.insert(id);
            }
        }
        // Pass B: group candidates by resolved shard unit, generating auto ids before routing.
        let mut auto_ids: Vec<Option<quorix_index::id_index::FlakeId>> = Vec::new();
        let mut fast_groups: BTreeMap<
            quorix_common::ShardKey,
            (Arc<crate::engine::BulkIndexTarget>, Vec<usize>),
        > = BTreeMap::new();
        for (idx, item) in items.iter().enumerate() {
            if !candidate[idx] {
                continue;
            }
            if let Some(id) = item.id.as_deref()
                && sequential_ids.contains(id)
            {
                continue;
            }
            let index = item
                .index
                .as_deref()
                .or(default_index)
                .expect("candidate index present");
            let Some(Some(targets)) = raw_targets.get(index) else {
                continue;
            };
            let target = if targets[0].unit_count <= 1 {
                match targets.iter().find(|t| t.shard.key.shard == 0).cloned() {
                    Some(t) => t,
                    None => {
                        precomputed[idx] = Some((
                            Err(QuorixError::NoLocalCopy {
                                index: format!("{index}[0]"),
                            }),
                            None,
                            0,
                        ));
                        continue;
                    }
                }
            } else {
                let picked = if let Some(id) = item.id.as_deref() {
                    crate::engine::SingleNodeEngine::pick_bulk_target(targets, id, None)
                } else {
                    if auto_ids.is_empty() {
                        auto_ids.resize(items.len(), None);
                    }
                    let flake = targets[0].shard.pool.next_auto_id();
                    auto_ids[idx] = Some(flake);
                    let id_str = flake.to_base64_url_string();
                    crate::engine::SingleNodeEngine::pick_bulk_target(targets, &id_str, None)
                };
                match picked {
                    Ok(t) => t,
                    Err(err) => {
                        precomputed[idx] = Some((Err(err), None, 0));
                        continue;
                    }
                }
            };
            fast_groups
                .entry(target.shard.key)
                .or_insert_with(|| (target, Vec::new()))
                .1
                .push(idx);
        }
        let mut ready_groups: Vec<(Vec<usize>, crate::engine::BulkGroup<'_>)> =
            Vec::with_capacity(fast_groups.len());
        let mut total_fast_docs = 0usize;
        for (_, (target, group_indices)) in fast_groups {
            let duplicate_id = if group_indices.len() <= 1 {
                false
            } else if group_indices.len() <= 16 {
                let mut dup = false;
                'dup: for (a, &idx_a) in group_indices.iter().enumerate() {
                    let Some(id_a) = items[idx_a].id.as_deref() else {
                        continue;
                    };
                    for &idx_b in &group_indices[a + 1..] {
                        if items[idx_b].id.as_deref() == Some(id_a) {
                            dup = true;
                            break 'dup;
                        }
                    }
                }
                dup
            } else {
                let mut seen_ids: hashbrown::HashSet<&str> =
                    hashbrown::HashSet::with_capacity(group_indices.len());
                let mut dup = false;
                for &idx in &group_indices {
                    if let Some(id) = items[idx].id.as_deref()
                        && !seen_ids.insert(id)
                    {
                        dup = true;
                        break;
                    }
                }
                dup
            };
            if duplicate_id {
                continue;
            }
            let mut inputs = Vec::with_capacity(group_indices.len());
            for &idx in &group_indices {
                let item = &items[idx];
                let Ok(concurrency) = bulk_item_concurrency(item) else {
                    continue;
                };
                inputs.push(crate::engine::BulkIndexInput {
                    source: item.source_loc.slice(payload),
                    source_str: Some(&payload_str[item.source_loc.start..item.source_loc.end]),
                    id: item.id.as_deref().map(std::borrow::Cow::Borrowed),
                    auto_id: auto_ids.get(idx).copied().flatten(),
                    generated_id: generated_ids.contains(&idx),
                    create_only: item.op == BulkOp::Create,
                    if_seq_no: item.if_seq_no,
                    if_primary_term: item.if_primary_term,
                    version: item.version,
                    version_type: item.version_type.as_deref().map(str::to_owned),
                    concurrency,
                });
            }
            if inputs.len() != group_indices.len() {
                continue;
            }
            total_fast_docs += inputs.len();
            ready_groups.push((group_indices, crate::engine::BulkGroup { target, inputs }));
        }
        let store_outcomes =
            |precomputed: &mut [Option<PrecomputedItem>],
             group_indices: &[usize],
             key: quorix_common::ShardKey,
             outcomes: Vec<(crate::engine::BulkIndexOutcome, usize)>| {
                for (&idx, (outcome, flush_gen)) in group_indices.iter().zip(outcomes) {
                    let result = match outcome {
                        crate::engine::BulkIndexOutcome::Indexed { outcome, .. }
                        | crate::engine::BulkIndexOutcome::Done(outcome) => Ok(outcome),
                        crate::engine::BulkIndexOutcome::Failed(err) => Err(err),
                        crate::engine::BulkIndexOutcome::NeedsSequential => {
                            Err(QuorixError::Internal {
                                reason: "bulk fast path left unresolved sequential item".to_owned(),
                                caused_by: None,
                            })
                        }
                    };
                    precomputed[idx] = Some((result, Some(key), flush_gen));
                }
            };
        if ready_groups.len() > 1 && total_fast_docs >= 64 {
            let mut indices_per_group = Vec::with_capacity(ready_groups.len());
            let mut keys = Vec::with_capacity(ready_groups.len());
            let mut groups = Vec::with_capacity(ready_groups.len());
            for (group_indices, group) in ready_groups {
                indices_per_group.push(group_indices);
                keys.push(group.target.shard.key);
                groups.push(group);
            }
            let group_outcomes = engine.bulk_index_groups(groups, &mut wal_batch);
            for ((group_indices, key), outcomes) in
                indices_per_group.into_iter().zip(keys).zip(group_outcomes)
            {
                store_outcomes(&mut precomputed, &group_indices, key, outcomes);
            }
        } else {
            for (group_indices, group) in ready_groups {
                let key = group.target.shard.key;
                let outcomes =
                    engine.bulk_index_documents(&group.target, &group.inputs, Some(&mut wal_batch));
                store_outcomes(&mut precomputed, &group_indices, key, outcomes);
            }
        }
    }
    // Items that took part in a write, in order: where their `_shards` goes, so that the answer
    // of the copies can be written after the operations were replicated.
    let mut marks: Vec<ItemMark> = Vec::new();
    // Read `action.auto_create_index` lazily, at most once per bulk request, and cache the
    // decision per missing index name.
    let mut auto_create_state: Option<(
        Arc<quorix_common::ClusterState>,
        QuorixResult<crate::cluster_settings::AutoCreatePolicy>,
    )> = None;
    let mut auto_create_missing: hashbrown::HashMap<&str, Option<QuorixError>> =
        hashbrown::HashMap::new();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            results.push(b',');
        }
        let source = item.source_loc.get(payload);
        let action = item.op.as_str();
        let index = item.index.as_deref().or(default_index);
        let item_start = results.len();
        results.push(b'{');
        write_key(&mut results, action);
        let mut update_get: Option<Vec<u8>> = None;
        let mut item_key: Option<quorix_common::ShardKey> = None;
        let mut item_wrote_wal = false;
        let item_flush_gen;
        let outcome: QuorixResult<WriteOutcome> = if let Some(ref parse_reason) = item.parse_error {
            errors = true;
            let err_index = index.unwrap_or("");
            results.push(b'{');
            write_key(&mut results, "_index");
            write_json_str(&mut results, err_index);
            results.push(b',');
            write_key(&mut results, "_id");
            let auto_id = if item.id.is_none() && matches!(item.op, BulkOp::Index | BulkOp::Create)
            {
                Some(engine.next_auto_id(index))
            } else {
                None
            };
            match item.id.as_deref().or(auto_id.as_deref()) {
                Some(id) => write_json_str(&mut results, id),
                None => results.extend_from_slice(b"null"),
            }
            results.extend_from_slice(
                b",\"status\":400,\"error\":{\"type\":\"mapper_parsing_exception\",\"reason\":\"failed to parse\",\"caused_by\":{\"type\":\"json_parse_exception\",\"reason\":",
            );
            write_json_str(&mut results, parse_reason);
            results.extend_from_slice(b"}}}}");
            continue;
        } else if let Some((result, key, flush_gen)) = precomputed[i].take() {
            item_key = key;
            item_wrote_wal = result.is_ok();
            item_flush_gen = flush_gen;
            result
        } else if item.op != BulkOp::Delete
            && item.require_alias.unwrap_or(require_alias)
            && let Some(idx_name) = index
            && engine
                .metadata_store()
                .current_state()
                .alias(idx_name)
                .is_none()
        {
            errors = true;
            let reason = format!(
                "no such index [{idx_name}] and [require_alias] request flag is [true] and [{idx_name}] is not an alias"
            );
            results.push(b'{');
            write_key(&mut results, "_index");
            write_json_str(&mut results, idx_name);
            results.push(b',');
            write_key(&mut results, "_id");
            match item.id.as_deref() {
                Some(id) => write_json_str(&mut results, id),
                None => results.extend_from_slice(b"null"),
            }
            results.extend_from_slice(
                b",\"status\":404,\"error\":{\"type\":\"index_not_found_exception\",\"reason\":",
            );
            write_json_str(&mut results, &reason);
            results.extend_from_slice(b",\"index_uuid\":\"_na_\",\"index\":");
            write_json_str(&mut results, idx_name);
            results.extend_from_slice(b"}}");
            results.push(b'}');
            continue;
        } else {
            wal_batch.last_key = None;
            wal_batch.last_wal_key = None;
            let seq_result = match index {
                None => Err(QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: index is missing;".to_owned(),
                }),
                Some(index) => {
                    if let Some(pre) = preprocessed[i].take() {
                        match pre {
                            Err(e) => Err(e),
                            Ok((eff_index, eff_id, _, _, true)) => Ok(WriteOutcome {
                                index: eff_index,
                                shard: 0,
                                id: eff_id.unwrap_or_default(),
                                version: 0,
                                result: WriteResult::Noop,
                                seq_no: -1,
                                primary_term: 0,
                                forced_refresh: false,
                                shards: crate::replication::ShardAck::single(),
                            }),
                            Ok((eff_index, eff_id, eff_routing, eff_bytes, false)) => {
                                let opts = WriteOptions {
                                    create_only: item.op == BulkOp::Create,
                                    if_seq_no: item.if_seq_no,
                                    if_primary_term: item.if_primary_term,
                                    version: item.version,
                                    version_type: item.version_type.as_deref().map(str::to_owned),
                                    refresh: RefreshPolicy::None,
                                    routing: eff_routing,
                                    pipeline: Some("_none".to_owned()),
                                    pipeline_done: true,
                                    resize_copy_target,
                                    generated_id: generated_ids.contains(&i),
                                    user: None,
                                    wait_for_active_shards: None,
                                    timeout: None,
                                    ..Default::default()
                                };
                                engine.index_doc_canonical_by_name_with_wal_batch(
                                    &eff_index,
                                    eff_id.as_deref(),
                                    &eff_bytes,
                                    &opts,
                                    Some(&mut wal_batch),
                                )
                            }
                        }
                    } else {
                        let external_delete = item.op == BulkOp::Delete
                            && item.version.is_some()
                            && matches!(
                                item.version_type.as_deref(),
                                Some("external" | "external_gt" | "external_gte")
                            );
                        let missing_err =
                            if matches!(item.op, BulkOp::Index | BulkOp::Create | BulkOp::Update)
                                || external_delete
                            {
                                if let Some(cached) = auto_create_missing.get(index) {
                                    cached.clone()
                                } else {
                                    let (state, policy) =
                                        auto_create_state.get_or_insert_with(|| {
                                            let state = engine.metadata_store().current_state();
                                            let policy = engine.auto_create_policy(&state);
                                            (state, policy)
                                        });
                                    let err = if state.index_by_name(index).is_none()
                                        && state.alias(index).is_none()
                                        && state.data_stream(index).is_none()
                                    {
                                        match policy {
                                            // OpenSearch `TransportBulkAction` skips `shouldAutoCreate`
                                            // when `needToCheck()` is false (global `false`), so bulk
                                            // items report plain `no such index [x]` with
                                            // `resource.type: index_expression`.
                                            Ok(policy) if policy.need_to_check() => {
                                                policy.check(index).err()
                                            }
                                            Ok(_) => {
                                                Some(crate::doc_checks::missing_index_expression(
                                                    QuorixError::IndexNotFound {
                                                        index: index.to_owned(),
                                                        index_uuid: None,
                                                    },
                                                ))
                                            }
                                            Err(err) => Some(err.clone()),
                                        }
                                    } else {
                                        None
                                    };
                                    auto_create_missing.insert(index, err.clone());
                                    err
                                }
                            } else {
                                None
                            };
                        if let Some(err) = missing_err {
                            if item.op != BulkOp::Delete
                                && let Err(parse_err) = parse_document_dedup(source, &mut pool)
                            {
                                Err(parse_err)
                            } else {
                                Err(err)
                            }
                        } else {
                            let opts = WriteOptions {
                                create_only: item.op == BulkOp::Create,
                                if_seq_no: item.if_seq_no,
                                if_primary_term: item.if_primary_term,
                                version: item.version,
                                version_type: item.version_type.as_deref().map(str::to_owned),
                                refresh: RefreshPolicy::None,
                                routing: item.routing.as_deref().map(str::to_owned),
                                pipeline: item
                                    .pipeline
                                    .as_deref()
                                    .map(str::to_owned)
                                    .or_else(|| default_pipeline.map(str::to_owned)),
                                pipeline_done,
                                resize_copy_target,
                                generated_id: generated_ids.contains(&i),
                                user: sec.access.is_some().then(|| sec.clone()),
                                wait_for_active_shards: None,
                                timeout: None,
                                ..Default::default()
                            };
                            match item.op {
                                BulkOp::Index | BulkOp::Create => engine
                                    .index_doc_canonical_by_name_with_wal_batch(
                                        index,
                                        item.id.as_deref(),
                                        source,
                                        &opts,
                                        Some(&mut wal_batch),
                                    ),
                                BulkOp::Delete => match item.id.as_deref() {
                                    Some(id) => engine
                                        .delete_doc_with_wal_batch(
                                            index,
                                            id,
                                            &opts,
                                            Some(&mut wal_batch),
                                        )
                                        .map_err(crate::doc_checks::missing_index_expression),
                                    None => Err(QuorixError::ActionRequestValidation {
                                        reason: "Validation Failed: 1: id is missing;".to_owned(),
                                    }),
                                },
                                BulkOp::Update => match item.id.as_deref() {
                                    None => Err(QuorixError::ActionRequestValidation {
                                        reason: "Validation Failed: 1: id is missing;".to_owned(),
                                    }),
                                    Some(id) => parse_update_body(source).and_then(
                                        |(mut req, body_filter)| {
                                            req.retry_on_conflict =
                                                item.retry_on_conflict.unwrap_or(0);
                                            req.retry_on_conflict_given =
                                                item.retry_on_conflict.is_some();
                                            req.via_bulk = true;
                                            let filter = match &item.source_filter {
                                                Some(raw) => serde_json::from_str(raw)
                                                    .map_err(|err| QuorixError::Parsing {
                                                        reason: err.to_string(),
                                                        line: None,
                                                        col: None,
                                                        caused_by: None,
                                                    })
                                                    .and_then(|v| {
                                                        crate::doc_reads::source_filter_of(&v)
                                                    })?,
                                                None => body_filter
                                                    .unwrap_or_else(|| default_source.clone()),
                                            };
                                            engine
                                                .update_doc_with_batch(
                                                    index,
                                                    id,
                                                    &req,
                                                    &opts,
                                                    Some(&mut wal_batch),
                                                )
                                                .map(|(o, snap)| {
                                                    if !matches!(filter, SourceFilter::None)
                                                        && let Some(snap) = snap
                                                        && let Ok(Some(projected)) =
                                                            project(&filter, &snap.source)
                                                    {
                                                        update_get = Some(update_get_json(
                                                            snap.seq_no,
                                                            snap.primary_term,
                                                            &projected,
                                                        ));
                                                    }
                                                    o
                                                })
                                        },
                                    ),
                                },
                            }
                        }
                    }
                }
            };
            item_flush_gen = wal_batch.flushes.len();
            seq_result
        };
        match outcome {
            Ok(o) => {
                results.push(b'{');
                write_key(&mut results, "_index");
                write_json_str(&mut results, &o.index);
                results.push(b',');
                write_key(&mut results, "_id");
                write_json_str(&mut results, &o.id);
                results.extend_from_slice(b",\"_version\":");
                write_u64(&mut results, o.version);
                results.extend_from_slice(b",\"result\":\"");
                results.extend_from_slice(o.result.as_str().as_bytes());
                results.extend_from_slice(b"\",");
                let shards_at = if o.result == WriteResult::Noop {
                    results.extend_from_slice(
                        b"\"_shards\":{\"total\":0,\"successful\":0,\"failed\":0}",
                    );
                    None
                } else {
                    Some(results.len())
                };
                results.extend_from_slice(b",\"_seq_no\":");
                crate::json_out::write_i64(&mut results, o.seq_no);
                results.extend_from_slice(b",\"_primary_term\":");
                write_u64(&mut results, o.primary_term);
                if refresh == RefreshPolicy::Immediate
                    && (o.http_status() < 400 || o.result == WriteResult::NotFound)
                    && o.result != WriteResult::Noop
                {
                    results.extend_from_slice(b",\"forced_refresh\":true");
                }
                results.extend_from_slice(b",\"status\":");
                write_u64(&mut results, u64::from(o.http_status()));
                if let Some(get) = &update_get {
                    results.extend_from_slice(b",\"get\":");
                    results.extend_from_slice(get);
                }
                results.push(b'}');
                if let Some(shards_at) = shards_at {
                    marks.push(ItemMark {
                        start: item_start,
                        shards_at,
                        end: results.len() + 1,
                        index: o.index.clone(),
                        key: item_key.or_else(|| wal_batch.last_key.take()),
                        flush_gen: item_flush_gen,
                        wrote_wal: item_wrote_wal || wal_batch.last_wal_key.take().is_some(),
                        action,
                        id: o.id.clone(),
                        ack: o.shards.clone(),
                    });
                }
                if o.http_status() >= 400 && o.result != WriteResult::NotFound {
                    errors = true;
                }
            }
            Err(err) => {
                errors = true;
                if let QuorixError::Parsing { reason, .. } = &err
                    && let Some(stripped) =
                        reason.strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                {
                    let err_index = index.unwrap_or("");
                    results.push(b'{');
                    write_key(&mut results, "_index");
                    write_json_str(&mut results, err_index);
                    results.push(b',');
                    write_key(&mut results, "_id");
                    let auto_id =
                        if item.id.is_none() && matches!(item.op, BulkOp::Index | BulkOp::Create) {
                            Some(engine.next_auto_id(index))
                        } else {
                            None
                        };
                    match item.id.as_deref().or(auto_id.as_deref()) {
                        Some(id) => write_json_str(&mut results, id),
                        None => results.extend_from_slice(b"null"),
                    }
                    results.extend_from_slice(
                        b",\"status\":400,\"error\":{\"type\":\"mapper_parsing_exception\",\"reason\":\"failed to parse\",\"caused_by\":{\"type\":\"json_parse_exception\",\"reason\":",
                    );
                    write_json_str(&mut results, stripped);
                    results.extend_from_slice(b"}}}}");
                    continue;
                }
                let err_index = index.map_or_else(String::new, |raw| {
                    let state = engine.metadata_store().current_state();
                    state
                        .data_stream(raw)
                        .and_then(|ds| ds.current_write_index().map(str::to_owned))
                        .or_else(|| {
                            // An alias shows the index it writes to.
                            if state.index_by_name(raw).is_some() {
                                return None;
                            }
                            let bindings = state.alias(raw)?;
                            state
                                .write_index_for_alias(raw)
                                .map(str::to_owned)
                                .or_else(|| {
                                    (bindings.len() == 1)
                                        .then(|| bindings.keys().next().cloned())
                                        .flatten()
                                })
                        })
                        .unwrap_or_else(|| raw.to_owned())
                });
                let outer_index = if matches!(err, QuorixError::IndexClosed { .. }) {
                    index.unwrap_or_default()
                } else {
                    err_index.as_str()
                };
                results.push(b'{');
                write_key(&mut results, "_index");
                write_json_str(&mut results, outer_index);
                results.push(b',');
                write_key(&mut results, "_id");
                match item.id.as_deref() {
                    Some(id) => write_json_str(&mut results, id),
                    None => results.extend_from_slice(b"null"),
                }
                results.extend_from_slice(b",\"status\":");
                let mut err_json = Vec::new();
                let status = write_quorix_error(&mut err_json, &err);
                write_u64(&mut results, u64::from(status));
                results.extend_from_slice(b",\"error\":");
                if error_trace {
                    let is_expr = matches!(
                        &err,
                        QuorixError::ResourceNotFound { resource_type, .. }
                            if resource_type == "index_expression"
                    );
                    results.extend_from_slice(&crate::doc_reads::item_error_json(
                        &err, &err_index, true, true, is_expr,
                    ));
                } else {
                    results.extend_from_slice(&err_json);
                }
                results.push(b'}');
            }
        }
        results.push(b'}');
    }

    // Group-commit all remaining buffered WAL entries (one fsync per touched shard unit)
    // before refreshing/responding, keeping outcomes of any earlier partial flushes.
    let mut flushes = std::mem::take(&mut wal_batch.flushes);
    let touched_units = std::mem::take(&mut wal_batch.touched);
    wal_batch.refresh = refresh.refreshes();
    flushes.push(engine.flush_wal_batch(wal_batch)?);
    let state_after_flush = engine.metadata_store().current_state();
    let (results, replication_failed) =
        with_shard_answers(results, &marks, &flushes, &state_after_flush);
    errors |= replication_failed;

    if refresh.refreshes() {
        let mut failed_units: hashbrown::HashSet<(String, u32)> = hashbrown::HashSet::new();
        for flushed in &flushes {
            for key in flushed.wal_errors.keys() {
                if let Some(meta) = state_after_flush.index_by_uuid(&key.uuid) {
                    failed_units.insert((meta.name.clone(), key.shard));
                }
            }
        }
        let to_refresh: Vec<(String, u32)> = touched_units
            .into_iter()
            .filter(|unit| !failed_units.contains(unit))
            .collect();
        engine.refresh_units_parallel(&to_refresh)?;
    }

    let took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut out = Vec::with_capacity(results.len() + 64);
    out.extend_from_slice(b"{\"took\":");
    write_u64(&mut out, took);
    if let Some(ms) = ingest_took {
        out.extend_from_slice(b",\"ingest_took\":");
        write_u64(&mut out, ms);
    }
    out.extend_from_slice(b",\"errors\":");
    write_bool(&mut out, errors);
    out.extend_from_slice(b",\"items\":[");
    out.extend_from_slice(&results);
    out.extend_from_slice(b"]}");
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// _mget
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// HttpHandler
// ---------------------------------------------------------------------------------------------

impl<F: HttpHandler> HttpHandler for CoreHttpHandler<F> {
    fn handle(&self, mut ctx: HttpRequestContext) -> BoxFuture<'_, Resp> {
        Box::pin(async move {
            if !self.engine.search_steps_enabled() {
                ctx.headers
                    .remove(crate::cluster_service::GENERATED_ID_HEADER);
                ctx.headers
                    .remove(crate::cluster_service::GENERATED_IDS_HEADER);
                ctx.headers
                    .remove(crate::cluster_service::PIPELINE_DONE_HEADER);
            }
            let route = ctx.matched.route;
            if route.namespace != "core" {
                return self.fallback.handle(ctx).await;
            }
            let method = ctx.method.clone();
            let is_get = method == Method::GET;
            let is_head = method == Method::HEAD;
            let result: Option<QuorixResult<Resp>> = match route.operation_group {
                "info" | "ping" => Some(Ok(if is_head {
                    self.info.to_head_response()
                } else {
                    self.info.to_response()
                })),
                "index" => Some(self.op_index(&ctx, false).await),
                "create" => Some(self.op_index(&ctx, true).await),
                "get" => Some(self.op_get(&ctx, is_head).await),
                "exists" => Some(self.op_get(&ctx, true).await),
                "get_source" => Some(self.op_get_source(&ctx, false).await),
                "exists_source" => Some(self.op_get_source(&ctx, true).await),
                "delete" => Some(self.op_delete(&ctx).await),
                "update" => Some(self.op_update(&ctx).await),
                "bulk" | "bulk_stream" => Some(self.op_bulk(&ctx).await),
                "mget" => Some(self.op_mget(&ctx).await),
                "search" => Some(self.op_search(&ctx).await),
                "msearch" => Some(self.op_msearch(&ctx).await),
                "count" => Some(self.op_count(&ctx).await),
                _ => None,
            };
            let _ = is_get;
            match result {
                Some(Ok(resp)) => resp,
                Some(Err(err)) => error_response(&crate::allocation::with_request_timeout(
                    err,
                    ctx.query.extra.get("timeout").map(String::as_str),
                    route.operation_group == "update",
                )),
                None => self.fallback.handle(ctx).await,
            }
        })
    }
}

#[cfg(test)]
mod shard_answer_tests {
    use super::*;

    #[test]
    fn write_shards_reports_actual_shard_unit_on_failure() {
        let ack = crate::replication::ShardAck {
            total: 2,
            successful: 1,
            failed: vec![crate::replication::CopyFailure {
                node: "node-b".to_owned(),
                error: QuorixError::Timeout {
                    reason: "replica timed out".to_owned(),
                },
                primary: false,
            }],
        };
        let mut out = Vec::new();
        write_shards(&mut out, "logs", 2, &ack, 2);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("\"_shard\":2,"));
        assert!(text.contains("\"_node\":\"node-b\""));
    }

    #[test]
    fn write_write_outcome_reports_actual_shard_unit_on_failure() {
        let outcome = WriteOutcome {
            index: "logs".to_owned(),
            shard: 3,
            id: "doc-1".to_owned(),
            version: 1,
            result: WriteResult::Created,
            seq_no: 0,
            primary_term: 1,
            forced_refresh: false,
            shards: crate::replication::ShardAck {
                total: 2,
                successful: 1,
                failed: vec![crate::replication::CopyFailure {
                    node: "node-c".to_owned(),
                    error: QuorixError::Timeout {
                        reason: "replica timed out".to_owned(),
                    },
                    primary: false,
                }],
            },
        };
        let mut out = Vec::new();
        write_write_outcome(&mut out, &outcome, 2);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("\"_shard\":3,"));
        assert!(text.contains("\"_node\":\"node-c\""));
    }

    #[test]
    fn bulk_wal_failure_on_unit_one_errors_only_its_items_and_still_replicates_both_units() {
        use std::sync::Mutex;

        use quorix_common::{
            IndexUuid, LocalWalMetadataStore, SegmentUlid, ShardKey, ShardMath, ThreadPoolRegistry,
        };

        struct FailUnitOneWal;
        impl crate::engine::NodePersistence for FailUnitOneWal {
            fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
                Ok(())
            }

            fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
                Ok(())
            }

            fn on_wal_record(
                &self,
                _index: &str,
                key: ShardKey,
                _op: &crate::engine::WalOp<'_>,
            ) -> QuorixResult<()> {
                if key.shard == 1 {
                    return Err(QuorixError::Io {
                        reason: "wal append failed for unit 1".to_owned(),
                        caused_by: None,
                    });
                }
                Ok(())
            }

            fn on_wal_records_batch(
                &self,
                _index: &str,
                key: ShardKey,
                _primary_term: u64,
                _records: Vec<crate::engine::WalBatchEntry>,
            ) -> QuorixResult<()> {
                if key.shard == 1 {
                    return Err(QuorixError::Io {
                        reason: "wal append failed for unit 1".to_owned(),
                        caused_by: None,
                    });
                }
                Ok(())
            }

            fn on_segment_flushed(
                &self,
                _index: &str,
                _key: ShardKey,
                _ulid: SegmentUlid,
                _doc_count: u32,
                _qseg_bytes: &[u8],
                _file_xxh3_128: u128,
                _active_segments: &[(SegmentUlid, u32, u64, u128)],
                _max_seq_no: u64,
                _primary_term: u64,
            ) -> QuorixResult<()> {
                Ok(())
            }
        }

        #[derive(Default)]
        struct RecordingHook(Mutex<Vec<(ShardKey, Vec<String>)>>);
        impl crate::replication::ReplicationHook for RecordingHook {
            fn begin_write(
                &self,
                _uuid: &IndexUuid,
                _index: &str,
                _wait_for_active_shards: Option<&str>,
            ) -> QuorixResult<crate::replication::WritePermit> {
                Ok(crate::replication::WritePermit {
                    term: 1,
                    guard: Box::new(()),
                })
            }

            fn replicate(
                &self,
                batch: crate::replication::OpBatch,
            ) -> QuorixResult<crate::replication::ShardAck> {
                let ids = batch.ops.iter().map(|op| op.id.clone()).collect();
                self.0
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push((batch.key, ids));
                Ok(crate::replication::ShardAck::single())
            }
        }

        let store = Arc::new(LocalWalMetadataStore::in_memory(
            crate::engine::fresh_uuid(),
            "wal-repl-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            8 * 1024 * 1024,
            Some(Arc::new(FailUnitOneWal)),
        )
        .expect("engine");
        let hook = Arc::new(RecordingHook::default());
        engine
            .set_replication_hook(Arc::clone(&hook) as Arc<dyn crate::replication::ReplicationHook>)
            .expect("hook");
        engine.enable_multi_shard_for_test("split_wal");
        engine
            .create_index(
                "split_wal",
                br#"{"settings":{"number_of_shards":2,"number_of_replicas":0}}"#,
            )
            .expect("create");
        let meta = engine.get_index_metadata("split_wal").expect("meta");
        let math = ShardMath {
            routing_num_shards: meta.settings.routing_num_shards,
            routing_factor: meta.settings.routing_factor,
            partition_size: 1,
        };
        let id0 = (0..10_000)
            .map(|i| format!("u0-{i}"))
            .find(|s| math.doc_shard(s, None) == 0)
            .expect("id for unit 0");
        let id1 = (0..10_000)
            .map(|i| format!("u1-{i}"))
            .find(|s| math.doc_shard(s, None) == 1)
            .expect("id for unit 1");
        let body = format!(
            "{{\"index\":{{\"_id\":\"{id0}\"}}}}\n{{\"v\":0}}\n{{\"index\":{{\"_id\":\"{id1}\"}}}}\n{{\"v\":1}}\n"
        );
        let raw = execute_bulk(
            &engine,
            &Bytes::from(body),
            Some("split_wal"),
            None,
            None,
            RefreshPolicy::None,
            false,
            None,
            None,
            &SecurityContext::unrestricted(),
            &SourceFilter::None,
            false,
            false,
            None,
            &BTreeSet::new(),
        )
        .expect("bulk answer");
        let json: serde_json::Value = serde_json::from_slice(&raw).expect("parse answer");
        assert_eq!(json["errors"], true);
        let items = json["items"].as_array().expect("items");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["index"]["status"], 201);
        assert!(items[0]["index"]["error"].is_null());
        assert_eq!(items[1]["index"]["status"], 500);
        assert!(!items[1]["index"]["error"].is_null());

        let seen = hook.0.lock().unwrap_or_else(|p| p.into_inner());
        let key0 = ShardKey::new(meta.uuid, 0);
        let key1 = ShardKey::new(meta.uuid, 1);
        assert!(
            seen.iter()
                .any(|(k, ids)| *k == key0 && ids.iter().any(|id| id == &id0))
        );
        assert!(
            seen.iter()
                .any(|(k, ids)| *k == key1 && ids.iter().any(|id| id == &id1))
        );
        drop(seen);
        let retained1 = engine.ops_above_of(key1, -1).expect("retained unit 1");
        assert!(retained1.iter().any(|op| op.id == id1));
    }

    #[test]
    fn bulk_over_two_shards_flushes_first_waits_for_second_and_keeps_per_flush_answers() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use quorix_common::{IndexUuid, ShardKey, ShardMath};

        type ReplicatedCall = (ShardKey, Vec<(String, u64)>, bool);

        struct State {
            events: Vec<String>,
            replicated: Vec<ReplicatedCall>,
            unit0_replicates: usize,
            unit1_blocked_once: bool,
        }

        struct Guard(Arc<AtomicUsize>, Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
                self.1.store(true, Ordering::Release);
            }
        }

        struct TwoShardHook {
            unit0: ShardKey,
            unit1: ShardKey,
            live_permits: Arc<AtomicUsize>,
            unit0_first_dropped: Arc<AtomicBool>,
            state: Mutex<State>,
        }

        impl crate::replication::ReplicationHook for TwoShardHook {
            fn begin_write(
                &self,
                _uuid: &IndexUuid,
                _index: &str,
                _wait_for_active_shards: Option<&str>,
            ) -> QuorixResult<crate::replication::WritePermit> {
                Ok(crate::replication::WritePermit {
                    term: 1,
                    guard: Box::new(()),
                })
            }

            fn begin_write_shard(
                &self,
                key: ShardKey,
                index: &str,
                _wait_for_active_shards: Option<&str>,
                timeout: Option<std::time::Duration>,
            ) -> QuorixResult<crate::replication::WritePermit> {
                let held = self.live_permits.load(Ordering::Acquire);
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let label = if key == self.unit0 { "u0" } else { "u1" };
                st.events
                    .push(format!("begin:{label}:{timeout:?}:held={held}"));
                if key == self.unit1
                    && timeout == Some(std::time::Duration::ZERO)
                    && !st.unit1_blocked_once
                {
                    st.unit1_blocked_once = true;
                    return Err(QuorixError::UnavailableShards {
                        index: index.to_owned(),
                        index_uuid: Some(key.uuid.to_string()),
                        shard: Some(quorix_common::ShardId::new(key.shard)),
                        reason: "primary shard is not active (state: Promoting); timeout while waiting for it".to_owned(),
                    });
                }
                if key == self.unit1 && timeout.is_some_and(|d| !d.is_zero()) {
                    // Simulate a promotion drain on unit 0: it completes only when unit 0's
                    // first permit has already been released.
                    assert_eq!(
                        held, 0,
                        "must release unit 0 permit before waiting on unit 1"
                    );
                    assert!(
                        self.unit0_first_dropped.load(Ordering::Acquire),
                        "unit 0 permit must be dropped before waiting on unit 1"
                    );
                }
                self.live_permits.fetch_add(1, Ordering::AcqRel);
                let dropped_flag = if key == self.unit0 {
                    Arc::clone(&self.unit0_first_dropped)
                } else {
                    Arc::new(AtomicBool::new(false))
                };
                Ok(crate::replication::WritePermit {
                    term: 1,
                    guard: Box::new(Guard(Arc::clone(&self.live_permits), dropped_flag)),
                })
            }

            fn replicate(
                &self,
                batch: crate::replication::OpBatch,
            ) -> QuorixResult<crate::replication::ShardAck> {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let label = if batch.key == self.unit0 { "u0" } else { "u1" };
                let ops: Vec<(String, u64)> = batch
                    .ops
                    .iter()
                    .map(|op| (op.id.clone(), op.seq_no))
                    .collect();
                st.events
                    .push(format!("replicate:{label}:refresh={}", batch.refresh));
                st.replicated.push((batch.key, ops, batch.refresh));
                if batch.key == self.unit0 {
                    st.unit0_replicates += 1;
                    if st.unit0_replicates == 1 {
                        return Ok(crate::replication::ShardAck {
                            total: 2,
                            successful: 2,
                            failed: Vec::new(),
                        });
                    }
                    // Second flush of the same shard fails: must NOT overwrite the first item.
                    return Err(QuorixError::ServiceUnavailable {
                        reason: "second flush lost primary".to_owned(),
                    });
                }
                Ok(crate::replication::ShardAck::single())
            }
        }

        let engine = SingleNodeEngine::new().expect("engine");
        engine.enable_multi_shard_for_test("split_wait");
        engine
            .create_index(
                "split_wait",
                br#"{"settings":{"number_of_shards":2,"number_of_replicas":0}}"#,
            )
            .expect("create");
        let meta = engine.get_index_metadata("split_wait").expect("meta");
        let math = ShardMath {
            routing_num_shards: meta.settings.routing_num_shards,
            routing_factor: meta.settings.routing_factor,
            partition_size: 1,
        };
        let u0_ids: Vec<String> = (0..10_000)
            .map(|i| format!("a-{i}"))
            .filter(|s| math.doc_shard(s, None) == 0)
            .take(2)
            .collect();
        let u1_id = (0..10_000)
            .map(|i| format!("b-{i}"))
            .find(|s| math.doc_shard(s, None) == 1)
            .expect("u1 id");
        let unit0 = ShardKey::new(meta.uuid, 0);
        let unit1 = ShardKey::new(meta.uuid, 1);
        let hook = Arc::new(TwoShardHook {
            unit0,
            unit1,
            live_permits: Arc::new(AtomicUsize::new(0)),
            unit0_first_dropped: Arc::new(AtomicBool::new(false)),
            state: Mutex::new(State {
                events: Vec::new(),
                replicated: Vec::new(),
                unit0_replicates: 0,
                unit1_blocked_once: false,
            }),
        });
        engine
            .set_replication_hook(Arc::clone(&hook) as Arc<dyn crate::replication::ReplicationHook>)
            .expect("hook");

        // Item 0 (unit 0) and item 1 (unit 1) take the fast path in shard order, so unit 0 runs
        // first, then unit 1 hits the closed check, flushes unit 0, waits, and writes unit 1.
        // Item 2 (unit 0, routed update) runs in pass 2, flushing unit 0 a second time.
        let body = format!(
            "{{\"index\":{{\"_id\":\"{}\"}}}}\n{{\"v\":1}}\n\
             {{\"index\":{{\"_id\":\"{u1_id}\"}}}}\n{{\"v\":2}}\n\
             {{\"update\":{{\"_id\":\"{}\",\"routing\":\"{}\"}}}}\n{{\"doc\":{{\"v\":3}},\"doc_as_upsert\":true}}\n",
            u0_ids[0], u0_ids[1], u0_ids[1]
        );
        let raw = execute_bulk(
            &engine,
            &Bytes::from(body),
            Some("split_wait"),
            None,
            None,
            RefreshPolicy::Immediate,
            false,
            None,
            Some(std::time::Duration::from_secs(30)),
            &SecurityContext::unrestricted(),
            &SourceFilter::None,
            false,
            false,
            None,
            &BTreeSet::new(),
        )
        .expect("bulk");
        let json: serde_json::Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(json["errors"], true);
        let items = json["items"].as_array().expect("items");
        assert_eq!(items.len(), 3);
        // Item 0 keeps the ack from partial flush 0 (2/2) despite unit 0 failing in flush 1.
        assert_eq!(items[0]["index"]["status"], 201);
        assert_eq!(items[0]["index"]["_shards"]["successful"], 2);
        // Item 1 succeeds after unit 1 opens.
        assert_eq!(items[1]["index"]["status"], 201);
        // Item 2 gets the error from flush 1.
        assert_eq!(items[2]["update"]["status"], 503);
        assert!(
            items[2]["update"]["error"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("second flush lost primary"))
        );

        let st = hook.state.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(st.unit0_replicates, 2);
        assert_eq!(st.replicated.len(), 3);
        assert!(st.events[0].starts_with("begin:u0:Some(") && st.events[0].ends_with(":held=0"));
        assert_eq!(st.events[1], "begin:u1:Some(0ns):held=1");
        assert_eq!(st.events[2], "replicate:u0:refresh=true");
        assert!(st.events[3].starts_with("begin:u1:Some(") && st.events[3].ends_with(":held=0"));
        // Per-shard order: u0 item 0 replicated in flush 0 before u0 item 2 in flush 1.
        assert_eq!(st.replicated[0].0, unit0);
        assert_eq!(st.replicated[0].1[0].0, u0_ids[0]);
        assert!(st.replicated[0].2);
        let u0_second = st
            .replicated
            .iter()
            .skip(1)
            .find(|(k, _, _)| *k == unit0)
            .expect("second u0 replicate");
        assert_eq!(u0_second.1[0].0, u0_ids[1]);
        assert!(u0_second.1[0].1 > st.replicated[0].1[0].1);
        assert_eq!(hook.live_permits.load(Ordering::Acquire), 0);
    }

    #[test]
    fn paced_bulk_writers_do_not_starve_search_and_bound_waiters() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .expect("single-blocking runtime");

        rt.block_on(async {
            let engine = SingleNodeEngine::new().expect("engine");
            engine
                .create_index("search_ok", br#"{}"#)
                .expect("create index");
            // Hold pressure deterministically with a switch so every waiter stays parked without
            // relying on wall-clock sleeps or timeouts.
            let limit = 1024 * 1024 * 1024u64;
            let used = limit * 79 / 100;
            let (release_tx, release_rx) = tokio::sync::watch::channel(false);
            engine.set_test_pressure_override(Some((
                quorix_common::MemoryPressureLevel::Soft,
                used,
                limit,
            )));
            engine.set_test_pressure_gate(Some(release_rx));

            let mut handles = Vec::with_capacity(crate::engine::MAX_PRESSURE_WAITERS);
            for _ in 0..crate::engine::MAX_PRESSURE_WAITERS {
                let eng = Arc::clone(&engine);
                handles.push(tokio::spawn(async move {
                    await_bulk_memory_pressure(&eng).await
                }));
            }
            engine.test_pressure_waiters_full().notified().await;
            assert_eq!(
                engine.pressure_waiters_count(),
                crate::engine::MAX_PRESSURE_WAITERS
            );

            // While all 64 waiters are held, 8 more requests must all be rejected immediately.
            let mut rejected_count = 0usize;
            for _ in 0..8 {
                match await_bulk_memory_pressure(&engine).await {
                    Err(QuorixError::RejectedExecution { .. }) => rejected_count += 1,
                    other => panic!("expected RejectedExecution while queue full, got {other:?}"),
                }
            }
            assert_eq!(rejected_count, 8);

            // With max_blocking_threads(1), a blocking search task must still run and answer
            // while all 64 writers are parked asynchronously.
            let search_eng = Arc::clone(&engine);
            let search_res = blocking(move || {
                let mut out = Vec::new();
                run_search(
                    &search_eng,
                    Some("search_ok"),
                    br#"{"query":{"match_all":{}}}"#,
                    &BTreeMap::new(),
                    &SecurityContext::unrestricted(),
                    &mut out,
                    None,
                )?;
                Ok(out)
            })
            .await
            .expect("search ok");
            let parsed: serde_json::Value = serde_json::from_slice(&search_res).expect("json");
            assert_eq!(parsed["hits"]["total"]["value"], 0);

            // Release pressure switch and verify every queued waiter completes cleanly.
            let _ = release_tx.send(true);
            engine.set_test_pressure_gate(None);
            engine.set_test_pressure_override(None);

            let mut ok_count = 0usize;
            for h in handles {
                match h.await.expect("join") {
                    Ok(()) => ok_count += 1,
                    Err(other) => panic!("unexpected error: {other}"),
                }
            }
            assert_eq!(ok_count, crate::engine::MAX_PRESSURE_WAITERS);
            assert_eq!(engine.pressure_waiters_count(), 0);
        });
    }
}
