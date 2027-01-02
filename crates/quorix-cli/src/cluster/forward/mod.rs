//! Runs every HTTP request on the node that holds what it needs.
//!
//! The handler sits in front of the engine's handler. A request that this node can answer goes
//! straight to the engine; another goes to the right node, which runs it with its own engine
//! and is never asked to forward it again.

mod bulk;
mod by_query_cluster;
mod cross_cursor;
mod cursor_ids;
mod doc_refs;
mod fanout;
mod http_parts;
mod json_scan;
mod merge;
pub(crate) mod placement;
pub(super) mod repeat;
mod split;
mod steps;
mod table;
mod tasks;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use quorix_common::{
    BoxFuture, ClusterState, IndexUuid, MetadataStore, NO_LEADER_ERROR_TYPE,
    NOT_PRIMARY_ERROR_TYPE, NodeId, OsRng, QuorixError, ShardKey, SystemClock,
};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::remote_search::{FILTERS_HEADER, PEER_HEADER, STEP_HEADER, UNITS_HEADER};
use quorix_http::sql_remote::SQL_STEP_HEADER;
use quorix_http::{FullBytesBody, HttpHandler, HttpRequestContext, Response, error_response};
use quorix_index::{FlakeIdGenerator, resolve_template};
use quorix_transport::NodeCallError;
use tokio::task::JoinSet;
use tokio::time::Instant;

use self::cursor_ids::{IdKind, request_ids, split, strip_request, task_node};
use self::http_parts::{
    node_request, parse_duration, percent_decode, percent_encode, prefix_local, query_value,
    replace_parameter, replace_path_id, to_response,
};
use self::placement::{
    ReadChoice, SearchPreference, UnitTarget, UnitWriteTarget, WriteTarget,
    broadcast_plan_for_state, copies_for_all_units, copies_of, is_split_target,
    parse_preference_checked, pick_read_node, read_node, report_plan_for_state, unit_targets_for,
    write_index, write_index_ref, write_target, write_target_unit,
};
use self::table::{Plan, RequestView, answer_cursor, decide};
use super::core::ClusterCore;
use super::engine_port::ShardEngineOps;
use super::loopback::FORWARD_HEADER;
use super::service::call_node_http;
use super::settings::WRITE_TIMEOUT;
use super::wire::call_error;
use super::write_gate::check_lease;

/// How long a read looks for a node before the engine of this node answers.
const READ_WAIT: Duration = Duration::from_secs(30);
/// Longest pause between two looks at the cluster state while a request waits.
const WAIT_SLICE: Duration = Duration::from_millis(500);
/// Shortest time given to one call to another node.
const MIN_CALL: Duration = Duration::from_secs(10);
/// Maximum number of per-unit bulk groups sent at the same time for one bulk request.
const MAX_BULK_SHARD_CONCURRENCY: usize = 8;
/// What the choice of a node came to.
enum Choice {
    Node(NodeId),
    Wait,
    /// Every untried holder was already tried and failed during a read dispatch.
    NoMore,
    Failed(Response<FullBytesBody>),
}

/// What running a request on a chosen node came to.
enum Outcome {
    /// This node runs it.
    Local,
    /// Another node ran it.
    Remote(NodeId, NodeHttpResponse),
    /// No node could; this is the answer.
    Failed(Response<FullBytesBody>),
}

/// How often the search contexts whose time is over are freed.
const SWEEP_INTERVAL: Duration = Duration::from_secs(30);

/// The forwarding handler.
pub struct ForwardingHandler {
    inner: Arc<dyn HttpHandler>,
    core: Arc<ClusterCore>,
    /// The engine of this node, which plans the searches that go over several nodes.
    engine: Arc<quorix_http::SingleNodeEngine>,
    rotate: AtomicUsize,
    /// Ids for documents that leave this node without one.
    ids: FlakeIdGenerator<SystemClock, OsRng>,
}

/// An `index` or `create` of a bulk request whose pipelines run before it is routed: position,
/// target, `_id`, routing, range of the document in the body, and the pipeline of the action.
type PipelineJob = (
    usize,
    String,
    Option<String>,
    Option<String>,
    std::ops::Range<usize>,
    Option<String>,
);

impl ForwardingHandler {
    /// Puts forwarding in front of `inner`.
    #[must_use]
    pub fn new(
        inner: Arc<dyn HttpHandler>,
        core: Arc<ClusterCore>,
        engine: Arc<quorix_http::SingleNodeEngine>,
    ) -> Arc<Self> {
        engine.enable_search_steps();
        sweep_search_steps(&engine);
        Arc::new(Self {
            inner,
            core,
            engine,
            rotate: AtomicUsize::new(0),
            ids: FlakeIdGenerator::system(),
        })
    }

    fn me(&self) -> &NodeId {
        &self.core.node_id
    }

    fn is_forwarded(&self, ctx: &HttpRequestContext) -> bool {
        super::service::is_node_call(
            &self.core,
            ctx.headers
                .get(FORWARD_HEADER)
                .and_then(|v| v.to_str().ok()),
        )
    }

    async fn route(&self, mut ctx: HttpRequestContext) -> Response<FullBytesBody> {
        if self.core.has_cluster()
            && let Err(fatal) = self.core.metrics().running_state
        {
            return Self::unavailable(format!("raft state machine stopped: {fatal}"));
        }
        if self.is_forwarded(&ctx) {
            if ctx
                .headers
                .remove(cross_cursor::REMOTE_SCROLL_OWNER_HEADER)
                .is_some()
            {
                return match ctx.matched.route.operation_group {
                    "scroll" => self.handle_forwarded_remote_scroll(ctx).await,
                    "clear_scroll" => self.handle_forwarded_remote_scroll_clear(ctx).await,
                    _ => self.inner.handle(ctx).await,
                };
            }
            if ctx
                .headers
                .remove(cross_cursor::REMOTE_PIT_OWNER_HEADER)
                .is_some()
            {
                return match ctx.matched.route.operation_group {
                    "search" => self.handle_forwarded_remote_pit_search(ctx).await,
                    "delete_pit" => self.handle_forwarded_remote_pit_delete(ctx).await,
                    _ => self.inner.handle(ctx).await,
                };
            }
            let group = ctx.matched.route.operation_group;
            let method = ctx.method.as_str().to_owned();
            let query = ctx.uri.query().map(str::to_owned);
            let ack_limit = if self.core.has_cluster() && should_wait_ack(group, &method) {
                match ack_timeout_checked(query.as_deref(), self.core.settings.manager_timeout) {
                    Ok(limit) => Some(limit),
                    Err(err) => return error_response(&err),
                }
            } else {
                None
            };
            let response = if matches!(group, "indices.split" | "indices.shrink" | "indices.clone")
            {
                self.resize_cluster(ctx, group).await
            } else {
                self.inner.handle(ctx).await
            };
            return match ack_limit {
                Some(limit) => {
                    self.finish_leader_ack(group, &method, limit, response)
                        .await
                }
                None => response,
            };
        }
        // Only a node may ask for a step of a search or mark pre-routed writes.
        ctx.headers.remove(STEP_HEADER);
        ctx.headers.remove(PEER_HEADER);
        ctx.headers.remove(UNITS_HEADER);
        ctx.headers.remove(FILTERS_HEADER);
        ctx.headers.remove(SQL_STEP_HEADER);
        ctx.headers.remove(cross_cursor::REMOTE_SCROLL_OWNER_HEADER);
        ctx.headers.remove(cross_cursor::REMOTE_PIT_OWNER_HEADER);
        ctx.headers.remove(repeat::GENERATED_ID_HEADER);
        ctx.headers.remove(repeat::GENERATED_IDS_HEADER);
        ctx.headers.remove(repeat::PIPELINE_DONE_HEADER);
        ctx.headers
            .remove(quorix_http::cluster_service::RESIZE_COPY_HEADER);
        let group = ctx.matched.route.operation_group;
        if group == "info" {
            return self.info(ctx).await;
        }
        if matches!(group, "indices.split" | "indices.shrink" | "indices.clone") {
            return self.resize_at_leader(ctx, group).await;
        }
        if group == "tasks.list"
            || (group == "tasks.cancel" && ctx.matched.param("task_id").is_none())
        {
            return self.tasks_all(ctx).await;
        }
        let query = ctx.uri.query().map(str::to_owned);
        let has_scroll = query_value(query.as_deref(), "scroll").is_some();
        let mut plan = {
            let view = RequestView {
                group,
                method: ctx.method.as_str(),
                index: ctx.matched.param("index"),
            };
            decide(&view)
        };
        if matches!(plan, Plan::Read { .. })
            && let Some(kind) = body_cursor(group, &ctx)
        {
            plan = Plan::Cursor { kind };
        }
        let answers = answer_cursor(group, &plan, has_scroll);
        match plan {
            Plan::Local => self.run_local(ctx, answers).await,
            Plan::Leader => {
                if group == "indices.close" {
                    self.refresh_before_close(&ctx).await;
                }
                self.to_leader(ctx, query.as_deref()).await
            }
            Plan::Primary { target } => self.to_primary(ctx, &target).await,
            Plan::Bulk => self.bulk(ctx).await,
            Plan::FanOut { indices } => self.fan_out(ctx, indices).await,
            Plan::Read { indices, .. } => self.read(ctx, indices, answers).await,
            Plan::Cursor { kind } => self.cursor(ctx, kind).await,
            Plan::Task => self.task(ctx).await,
        }
    }

    async fn resize_at_leader(
        &self,
        ctx: HttpRequestContext,
        group: &str,
    ) -> Response<FullBytesBody> {
        if !self.core.has_cluster() {
            return self.resize_cluster(ctx, group).await;
        }
        let query = ctx.uri.query().map(str::to_owned);
        let ack_limit =
            match ack_timeout_checked(query.as_deref(), self.core.settings.manager_timeout) {
                Ok(limit) => limit,
                Err(err) => return error_response(&err),
            };
        let manager_deadline = Self::deadline(
            query.as_deref(),
            &["cluster_manager_timeout", "master_timeout"],
            self.core.settings.manager_timeout,
        );
        let call_deadline = add_deadline(manager_deadline, ack_limit);
        let request = node_request(&ctx, Self::call_timeout(call_deadline));
        let core = Arc::clone(&self.core);
        let outcome = self
            .dispatch_with_call_deadline(
                &request,
                manager_deadline,
                call_deadline,
                false,
                move |_, _| match core.leader_id() {
                    Some(leader) => Choice::Node(leader),
                    None => Choice::Wait,
                },
            )
            .await;
        match outcome {
            Outcome::Local => {
                let response = self.resize_cluster(ctx, group).await;
                self.finish_leader_ack(group, "POST", ack_limit, response)
                    .await
            }
            Outcome::Remote(_, answer) => to_response(answer, None),
            Outcome::Failed(response) => response,
        }
    }

    async fn refresh_before_close(&self, ctx: &HttpRequestContext) {
        let Some(expr) = ctx.matched.param("index") else {
            return;
        };
        let (open_targets, holders) = {
            let state = self.core.state();
            let opts = quorix_index::IndicesOptions {
                allow_data_streams: false,
                allow_no_indices: true,
                ignore_unavailable: true,
                expand_closed: false,
                ..quorix_index::IndicesOptions::strict_expand_open()
            };
            let Ok(mut targets) = quorix_index::resolve_indices_with(&state, Some(expr), &opts)
            else {
                return;
            };
            let write_indices: BTreeSet<&str> = state
                .data_streams
                .values()
                .filter_map(|ds| ds.current_write_index())
                .collect();
            targets.retain(|name| !write_indices.contains(name.as_str()));
            if targets.is_empty() {
                return;
            }
            let csv = targets.join(",");
            let all: Vec<NodeId> = state.nodes.keys().cloned().collect();
            let holders =
                placement::started_copy_holders_for_state(&state, Some(&csv), &all, |n| {
                    is_present(&state, n)
                });
            (targets, holders)
        };
        if holders.is_empty() {
            return;
        }
        let encoded: Vec<String> = open_targets.iter().map(|n| percent_encode(n)).collect();
        let path = format!("/{}/_refresh", encoded.join(","));
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut calls = Vec::with_capacity(holders.len());
        for node in holders {
            let mut req = base.clone();
            req.method = "POST".to_owned();
            req.path = path.clone();
            req.body = Default::default();
            req.headers.retain(|(k, _)| {
                !matches!(
                    k.to_ascii_lowercase().as_str(),
                    "content-type" | "content-length"
                )
            });
            calls.push((node, req));
        }
        // Best-effort refresh: under default `request` durability, every acknowledged write is
        // already persisted to WAL before ack; `close_index` keeps shards loaded and only sets
        // `index.state = "close"`, and restart replays all WAL ops above `committed_max_seq_no`.
        // Refusing `_close` on an unreachable replica would break closing during node loss.
        let _ = split::call_all(&self.core, calls).await;
    }

    async fn resize_cluster(
        &self,
        mut ctx: HttpRequestContext,
        group: &str,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let query = ctx.uri.query().map(str::to_owned);
        if query_value(query.as_deref(), "copy_settings") == Some("false") {
            return error_response(&QuorixError::IllegalArgument {
                reason: "[copySettings] can not be explicitly set to [false]".to_owned(),
            });
        }
        let Some(source) = ctx.matched.param("index").map(str::to_owned) else {
            return error_response(&QuorixError::IllegalArgument {
                reason: "missing required path parameter [index]".to_owned(),
            });
        };
        let Some(target) = ctx.matched.param("target").map(str::to_owned) else {
            return error_response(&QuorixError::IllegalArgument {
                reason: "missing required path parameter [target]".to_owned(),
            });
        };
        let mode = match group {
            "indices.shrink" => quorix_http::indices_ops::TransformMode::Shrink,
            "indices.split" => quorix_http::indices_ops::TransformMode::Split,
            _ => quorix_http::indices_ops::TransformMode::Clone,
        };
        let verb = match mode {
            quorix_http::indices_ops::TransformMode::Shrink => "shrink",
            quorix_http::indices_ops::TransformMode::Split => "split",
            quorix_http::indices_ops::TransformMode::Clone => "clone",
        };
        let wait = match query_value(query.as_deref(), "wait_for_completion") {
            None | Some("" | "true") => true,
            Some("false") => false,
            Some(other) => {
                return error_response(&QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [wait_for_completion]"
                    ),
                });
            }
        };
        let body = ctx.body.clone();
        if !wait && let Err(err) = self.engine.check_resize_placement_ready() {
            return error_response(&err);
        }
        let runner = ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: AtomicUsize::new(0),
            ids: FlakeIdGenerator::system(),
        };
        let run = move |ctx: HttpRequestContext,
                        status_guard: Option<Arc<quorix_search::TaskGuard>>| async move {
            let pre_target_uuid = quorix_common::IndexUuid::generate(&mut OsRng::new());
            // Mark target active BEFORE proposing CreateResizeTarget; dropping this guard notifies
            // the level-triggered reconciler on every exit path (error, timeout, panic).
            let resize_guard = runner.engine.begin_resize(pre_target_uuid);
            let eng = Arc::clone(&runner.engine);
            let (s, t, b) = (source.clone(), target.clone(), body.clone());
            let body_res: Result<String, QuorixError> = async {
                let (source_uuid, (target_meta, blocks)) = tokio::task::spawn_blocking(move || {
                    let source_uuid = eng.get_index_metadata(&s)?.uuid;
                    let owner = eng.resize_owner_spec(source_uuid);
                    let prepared = eng.prepare_resize_index_with_owner(
                        &s,
                        &t,
                        &b,
                        mode,
                        Some(pre_target_uuid),
                        Some(owner),
                    )?;
                    Ok::<_, QuorixError>((source_uuid, prepared))
                })
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("resize prepare failed: {err}"),
                    caused_by: None,
                })??;
                let target_uuid = target_meta.uuid;
                runner
                    .copy_index_for_resize(
                        &ctx,
                        &source,
                        source_uuid,
                        &target_meta.name,
                        target_uuid,
                        status_guard.as_ref(),
                    )
                    .await?;
                if runner
                    .core
                    .state()
                    .index_by_name(&source)
                    .map(|m| m.uuid)
                    != Some(source_uuid)
                {
                    return Err(QuorixError::IllegalState {
                        reason: format!(
                            "resize source [{source}] was replaced or deleted before finish (expected uuid [{source_uuid}])"
                        ),
                    });
                }
                let eng = Arc::clone(&runner.engine);
                let finish_res = tokio::task::spawn_blocking(move || {
                    eng.finish_resize_blocks_by_uuid(target_uuid, blocks)
                })
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("resize finish failed: {err}"),
                    caused_by: None,
                })?;
                if let Err(err) = finish_res {
                    let state = runner.core.state();
                    let has_owner = state
                        .custom_value(
                            quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                            &target_uuid.to_hyphenated_string(),
                        )
                        .is_some();
                    if let Some(meta) = state.indices.get(&target_uuid)
                        && !has_owner
                        && !meta
                            .settings
                            .extra
                            .contains_key("__quorix_resize_in_progress")
                        && !meta.settings.extra.contains_key("index.blocks.read")
                    {
                        return Ok(meta.name.clone());
                    }
                    return Err(err);
                }
                Ok(target_meta.name.clone())
            }
            .await;
            drop(resize_guard);
            if body_res.is_err() {
                runner
                    .engine
                    .wait_resize_target_removed(pre_target_uuid, std::time::Duration::from_secs(2))
                    .await;
            }
            body_res
        };
        if !wait {
            let index = ctx.matched.param("index").unwrap_or_default().to_owned();
            let target_name = ctx.matched.param("target").unwrap_or_default().to_owned();
            let sec = ctx.security_context.clone();
            let id = quorix_http::admin_task::start_async_with_status(
                &sec,
                "indices:admin/resize",
                format!("{verb} from [{index}] to [{target_name}]"),
                vec![index, target_name],
                false,
                move |status_guard| async move {
                    let name = run(ctx, Some(status_guard)).await?;
                    Ok(serde_json::json!({
                        "acknowledged": true,
                        "shards_acknowledged": true,
                        "index": name,
                    }))
                },
            );
            let bytes =
                serde_json::to_vec(&quorix_http::admin_task::started(&id)).unwrap_or_default();
            return to_response(
                NodeHttpResponse {
                    status: 200,
                    headers: vec![(
                        "content-type".to_owned(),
                        "application/json; charset=UTF-8".to_owned(),
                    )],
                    body: bytes.into(),
                },
                None,
            );
        }
        // Run detached from the client request future so dropping the connection never cancels
        // an in-progress resize midway through copy/finish.
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let _ = tx.send(run(ctx, None).await);
        });
        let outcome = rx.await.unwrap_or_else(|_| {
            Err(QuorixError::Internal {
                reason: "resize task terminated unexpectedly".to_owned(),
                caused_by: None,
            })
        });
        match outcome {
            Ok(name) => {
                let bytes = serde_json::to_vec(&serde_json::json!({
                    "acknowledged": true,
                    "shards_acknowledged": true,
                    "index": name,
                }))
                .unwrap_or_default();
                to_response(
                    NodeHttpResponse {
                        status: 200,
                        headers: vec![(
                            "content-type".to_owned(),
                            "application/json; charset=UTF-8".to_owned(),
                        )],
                        body: bytes.into(),
                    },
                    None,
                )
            }
            Err(err) => error_response(&err),
        }
    }

    async fn run_local(
        &self,
        ctx: HttpRequestContext,
        cursor: Option<IdKind>,
    ) -> Response<FullBytesBody> {
        let response = self.inner.handle(ctx).await;
        match cursor {
            Some(kind) => prefix_local(response, kind, self.me()),
            None => response,
        }
    }

    /// Root answer: in a cluster it shows the uuid of the cluster state.
    async fn info(&self, ctx: HttpRequestContext) -> Response<FullBytesBody> {
        let response = self.inner.handle(ctx).await;
        if !self.core.has_cluster() || !response.status().is_success() {
            return response;
        }
        let uuid = match self.core.cluster_uuid_text() {
            text if text.is_empty() => "_na_".to_owned(),
            text => text,
        };
        let (mut parts, body) = response.into_parts();
        let bytes = body.into_bytes();
        let new = std::str::from_utf8(&bytes).ok().and_then(|text| {
            json_scan::replace_strings(text, |found| {
                (found.path.as_slice() == ["cluster_uuid"] && found.value != uuid)
                    .then(|| uuid.clone())
            })
        });
        match new {
            Some(text) => {
                parts.headers.remove("content-length");
                Response::from_parts(parts, FullBytesBody::new(text.into_bytes()))
            }
            None => Response::from_parts(parts, FullBytesBody::new(bytes)),
        }
    }

    fn deadline(query: Option<&str>, keys: &[&str], default: Duration) -> Instant {
        let wait = keys
            .iter()
            .find_map(|key| query_value(query, key).and_then(parse_duration))
            .unwrap_or(default);
        Instant::now() + wait
    }

    fn unavailable(reason: impl Into<String>) -> Response<FullBytesBody> {
        error_response(&QuorixError::ServiceUnavailable {
            reason: reason.into(),
        })
    }

    /// Waits for a change of the cluster state, at most a slice; `false` when the deadline passed.
    async fn wait_change(&self, deadline: Instant) -> bool {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let mut changes = self.core.raft.subscribe();
        let slice = (deadline - now).min(WAIT_SLICE);
        tokio::select! {
            _ = changes.changed() => {}
            () = tokio::time::sleep(slice) => {}
        }
        true
    }

    fn call_timeout(deadline: Instant) -> Duration {
        deadline
            .saturating_duration_since(Instant::now())
            .max(MIN_CALL)
    }

    /// Finds a node for the request with `choose` and runs the request there, until it ran or
    /// the deadline passed.
    async fn dispatch(
        &self,
        request: &NodeHttpRequest,
        deadline: Instant,
        read: bool,
        choose: impl FnMut(&ClusterState, &[NodeId]) -> Choice,
    ) -> Outcome {
        self.dispatch_with_call_deadline(request, deadline, deadline, read, choose)
            .await
    }

    /// Like [`Self::dispatch`], with a separate `call_deadline` for the node-to-node RPC so
    /// waiting for follower acknowledgements after the commit is not cut off by the manager
    /// discovery timeout.
    async fn dispatch_with_call_deadline(
        &self,
        request: &NodeHttpRequest,
        dispatch_deadline: Instant,
        call_deadline: Instant,
        read: bool,
        mut choose: impl FnMut(&ClusterState, &[NodeId]) -> Choice,
    ) -> Outcome {
        let mut tried: Vec<NodeId> = Vec::new();
        let mut last_read_err: Option<quorix_transport::NodeCallError> = None;
        loop {
            let state = self.core.state();
            let node = match choose(&state, &tried) {
                Choice::Node(node) => node,
                Choice::Failed(response) => return Outcome::Failed(response),
                Choice::NoMore => {
                    return Outcome::Failed(match last_read_err {
                        Some(err) => error_response(&call_error(&err)),
                        None => Self::unavailable(
                            "no node can run the request now; the cluster has no node for it",
                        ),
                    });
                }
                Choice::Wait => {
                    tried.clear();
                    if !self.wait_change(dispatch_deadline).await {
                        return Outcome::Failed(Self::unavailable(
                            "no node can run the request now; the cluster has no node for it",
                        ));
                    }
                    continue;
                }
            };
            if node == *self.me() {
                if read {
                    return Outcome::Local;
                }
                self.core.wait_primaries_applied(dispatch_deadline).await;
            }
            let mut call = request.clone();
            call.timeout = Self::call_timeout(call_deadline);
            match call_node_http(&self.core, &node, call).await {
                Ok(answer) if is_not_run(&answer) => {
                    if !self.wait_change(dispatch_deadline).await {
                        return Outcome::Remote(node, answer);
                    }
                }
                Ok(answer) => return Outcome::Remote(node, answer),
                Err(err) if read => {
                    tried.push(node);
                    if Instant::now() >= dispatch_deadline {
                        return Outcome::Failed(error_response(&call_error(&err)));
                    }
                    last_read_err = Some(err);
                }
                Err(err) if !err.may_have_executed => {
                    if !self.wait_change(dispatch_deadline).await {
                        return Outcome::Failed(error_response(&call_error(&err)));
                    }
                }
                Err(err) => return Outcome::Failed(error_response(&call_error(&err))),
            }
        }
    }

    async fn finish(
        &self,
        ctx: HttpRequestContext,
        outcome: Outcome,
        cursor: Option<IdKind>,
    ) -> Response<FullBytesBody> {
        match outcome {
            Outcome::Local => self.run_local(ctx, cursor).await,
            Outcome::Remote(node, answer) => to_response(answer, cursor.map(|kind| (kind, &node))),
            Outcome::Failed(response) => response,
        }
    }

    async fn to_leader(
        &self,
        ctx: HttpRequestContext,
        query: Option<&str>,
    ) -> Response<FullBytesBody> {
        let group = ctx.matched.route.operation_group;
        let method = ctx.method.as_str().to_owned();
        let track_ack = self.core.has_cluster() && should_wait_ack(group, &method);
        let ack_limit = if track_ack {
            match ack_timeout_checked(query, self.core.settings.manager_timeout) {
                Ok(limit) => Some(limit),
                Err(err) => return error_response(&err),
            }
        } else {
            None
        };
        let manager_deadline = Self::deadline(
            query,
            &["cluster_manager_timeout", "master_timeout"],
            self.core.settings.manager_timeout,
        );
        let call_deadline = ack_limit.map_or(manager_deadline, |limit| {
            add_deadline(manager_deadline, limit)
        });
        let request = node_request(&ctx, Self::call_timeout(call_deadline));
        let core = Arc::clone(&self.core);
        let outcome = self
            .dispatch_with_call_deadline(
                &request,
                manager_deadline,
                call_deadline,
                false,
                move |_, _| match core.leader_id() {
                    Some(leader) => Choice::Node(leader),
                    None => Choice::Wait,
                },
            )
            .await;
        match outcome {
            Outcome::Local => {
                let response = self.run_local(ctx, None).await;
                match ack_limit {
                    Some(limit) => {
                        self.finish_leader_ack(group, &method, limit, response)
                            .await
                    }
                    None => response,
                }
            }
            Outcome::Remote(_, answer) => to_response(answer, None),
            Outcome::Failed(response) => response,
        }
    }

    async fn finish_leader_ack(
        &self,
        group: &str,
        method: &str,
        timeout: Duration,
        response: Response<FullBytesBody>,
    ) -> Response<FullBytesBody> {
        if !response.status().is_success() {
            return response;
        }
        let is_security = is_security_ack_group(group, method);
        let (mut parts, body) = response.into_parts();
        let bytes = body.into_bytes();
        // Security responses carry no `acknowledged` field, so wait on every successful mutation;
        // other operations skip waiting when the handler reports `acknowledged: false`.
        if !is_security && !is_acknowledged_true(&bytes) {
            return Response::from_parts(parts, FullBytesBody::new(bytes));
        }
        let target_version = self.core.state().state_version;
        if self
            .core
            .wait_members_applied(target_version, timeout)
            .await
        {
            return Response::from_parts(parts, FullBytesBody::new(bytes));
        }
        if is_security {
            // OpenSearch Security 3.10.1 (`FlushCacheApiAction` / `AbstractApiAction`) answers
            // HTTP 500 when not every node acknowledges a security configuration change or flush.
            let body = serde_json::json!({
                "status": "INTERNAL_SERVER_ERROR",
                "message": "Timed out waiting for all nodes to apply the security change."
            })
            .to_string();
            return Response::builder()
                .status(500)
                .header("content-type", "application/json; charset=UTF-8")
                .body(FullBytesBody::new(quorix_http::Bytes::from(body)))
                .expect("static response builder");
        }
        match set_acknowledged_false(&bytes) {
            Some(rewritten) => {
                parts.headers.remove("content-length");
                Response::from_parts(parts, FullBytesBody::new(rewritten))
            }
            None => Response::from_parts(parts, FullBytesBody::new(bytes)),
        }
    }

    async fn to_primary(
        &self,
        mut ctx: HttpRequestContext,
        target: &str,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let op = ctx.matched.route.operation_group;
        let query = ctx.uri.query().map(str::to_owned);
        let deadline = Self::deadline(query.as_deref(), &["timeout"], WRITE_TIMEOUT);
        let ack_limit = if op == "indices.convert_shards" && self.core.has_cluster() {
            match ack_timeout_checked(query.as_deref(), self.core.settings.manager_timeout) {
                Ok(limit) => Some(limit),
                Err(err) => return error_response(&err),
            }
        } else {
            None
        };
        let call_deadline = ack_limit.map_or(deadline, |limit| add_deadline(deadline, limit));
        let query_pipeline = query_value(query.as_deref(), "pipeline");
        let require_alias =
            query_value(query.as_deref(), "require_alias").is_some_and(|v| v == "true");
        let is_external_delete = op == "delete"
            && query_value(query.as_deref(), "version").is_some()
            && matches!(
                query_value(query.as_deref(), "version_type"),
                Some("external" | "external_gt" | "external_gte")
            );
        let (is_split, missing, needs_pipeline_before_create, is_missing_ds_tpl) = {
            let state = self.core.state();
            let is_split = is_split_target(&state, target);
            let missing = write_index_ref(&state, target).is_none();
            let is_missing_ds_tpl = missing
                && resolve_template(&state, target).is_some_and(|t| t.data_stream.is_some());
            let needs_pipe = if matches!(op, "index" | "create") && missing {
                let (init, fin) = self.engine.resolve_ingest_pipelines(target, query_pipeline);
                init.is_some() || fin.is_some()
            } else {
                false
            };
            (is_split, missing, needs_pipe, is_missing_ds_tpl)
        };
        if !needs_pipeline_before_create
            && ((matches!(op, "index" | "create")
                && !require_alias
                && !(op == "index" && is_missing_ds_tpl))
                || is_external_delete)
            && missing
            && let Some(response) = self.ensure_index(&ctx, target, deadline).await
        {
            return response;
        }
        let is_split_now = is_split || is_split_target(&self.core.state(), target);
        if (is_split_now || needs_pipeline_before_create) && op != "indices.convert_shards" {
            return self
                .to_primary_split(ctx, target, query.as_deref(), deadline)
                .await;
        }
        let plain = node_request(&ctx, Self::call_timeout(call_deadline));
        let mut request = plain.clone();
        let has_id = ctx.matched.param("id").is_some();
        let mut repeats = match ctx.matched.route.operation_group {
            "update" => has_id && repeat::update_repeats(&ctx.body),
            "indices.convert_shards" => false,
            _ => has_id,
        };
        let mut new_id: Option<String> = None;
        if ctx.matched.route.operation_group != "indices.convert_shards"
            && !has_id
            && repeat::query_takes_id(query.as_deref())
            && repeat::takes_ids(&self.core.state(), target)
        {
            let id = self.ids.next_id().to_string();
            if let Some(path) = repeat::path_with_id(&plain.path, &id, true, None) {
                request.method = "PUT".to_owned();
                request.path = path;
                new_id = Some(id);
                repeats = true;
            }
        }
        // The first try that broke off, and whether its document was found later.
        let mut unclear: Option<Unclear> = None;
        let mut found = false;
        let write_cond = WriteCondition::from_query(op, query.as_deref());
        loop {
            let state = self.core.state();
            let (node, key) = match write_target(&state, target, |n| is_present(&state, n)) {
                WriteTarget::Primary { node, index } => {
                    let key = state
                        .index_by_name(&index)
                        .map(|meta| ShardKey::whole(meta.uuid));
                    (node, key)
                }
                WriteTarget::Unassigned { .. } => {
                    if !self.wait_change(deadline).await {
                        return write_time_up(target, unclear.as_ref());
                    }
                    continue;
                }
                // The engine of this node reports what is wrong with the name.
                WriteTarget::Missing | WriteTarget::Ambiguous => (self.me().clone(), None),
            };
            if let Some(first) = &unclear
                && !first.same_target(key)
            {
                // The name leads to another index now; the document may be in the old one.
                return error_response(&call_error(&first.err));
            }
            if node == *self.me() {
                self.core.wait_primaries_applied(deadline).await;
            }
            let mut call = request.clone();
            call.timeout = Self::call_timeout(call_deadline);
            match call_node_http(&self.core, &node, call).await {
                Ok(answer) if is_not_run(&answer) => {
                    if !self.wait_change(deadline).await {
                        return to_response(answer, None);
                    }
                }
                Ok(mut answer) => {
                    if let Some(first) = &unclear {
                        if let Some(id) = &new_id {
                            if answer.status == 409 && !found {
                                // The first try had arrived. Probe before rewriting so a
                                // concurrent update or delete is never overwritten.
                                let stream = stream_index(&state, target);
                                let probe_index = stream.as_deref().unwrap_or(target);
                                let routing =
                                    query_value(query.as_deref(), "routing").map(percent_decode);
                                match self
                                    .probe_generated_doc(
                                        &plain,
                                        &node,
                                        probe_index,
                                        id,
                                        routing.as_deref(),
                                        &request.body,
                                        deadline,
                                    )
                                    .await
                                {
                                    GeneratedProbe::FoundUnmodified {
                                        seq_no,
                                        primary_term,
                                    } => {
                                        found = true;
                                        if let Some(path) = repeat::path_with_id(
                                            &plain.path,
                                            id,
                                            false,
                                            stream.as_deref(),
                                        ) {
                                            request.path = repeat::path_with_if_seq_no(
                                                &path,
                                                seq_no,
                                                primary_term,
                                            );
                                            continue;
                                        }
                                    }
                                    GeneratedProbe::Unclear => {
                                        return write_time_up(target, Some(first));
                                    }
                                }
                            }
                            if found && answer.status == 409 {
                                return write_time_up(target, Some(first));
                            }
                            if found && answer.status == 200 {
                                answer.status = 201;
                                let text = String::from_utf8_lossy(&answer.body);
                                answer.body = repeat::as_created(&text).into_bytes().into();
                            }
                        } else if let Some(reason) =
                            unclear_conflict_reason(op, &write_cond, answer.status, first)
                        {
                            return error_response(&QuorixError::UnavailableShards {
                                index: target.to_owned(),
                                index_uuid: None,
                                shard: None,
                                reason,
                            });
                        }
                    }
                    return to_response(answer, None);
                }
                Err(err) if repeat::is_unclear(&err) && repeats => {
                    let first = unclear.get_or_insert(Unclear { target: key, err });
                    if !self.wait_change(deadline).await {
                        return write_time_up(target, Some(first));
                    }
                }
                Err(err) if !err.may_have_executed => {
                    if !self.wait_change(deadline).await {
                        return write_time_up(target, unclear.as_ref());
                    }
                }
                Err(err) => return error_response(&call_error(&err)),
            }
        }
    }

    async fn to_primary_split(
        &self,
        ctx: HttpRequestContext,
        target: &str,
        query: Option<&str>,
        deadline: Instant,
    ) -> Response<FullBytesBody> {
        let op = ctx.matched.route.operation_group;
        let update_repeats = op != "update" || repeat::update_repeats(&ctx.body);
        let mut plain = node_request(&ctx, Self::call_timeout(deadline));
        let mut request = plain.clone();
        let mut effective_target = target.to_owned();
        let mut effective_id = ctx.matched.param("id").map(str::to_owned);
        let mut effective_routing = query_value(query, "routing").map(percent_decode);
        let mut rewrote = false;
        let mut pipeline_ran = false;

        if matches!(op, "index" | "create") {
            let override_pipeline = query_value(query, "pipeline").map(str::to_owned);
            let require_alias = query_value(query, "require_alias") == Some("true");
            let (is_alias, has_pipeline) = {
                let state = self.core.state();
                let is_alias = state.alias(&effective_target).is_some();
                let pipeline_target = write_index_ref(&state, &effective_target)
                    .and_then(Result::ok)
                    .unwrap_or(&effective_target);
                let (init, fin) = self
                    .engine
                    .resolve_ingest_pipelines(pipeline_target, override_pipeline.as_deref());
                let has_semantic = state
                    .index_by_name(pipeline_target)
                    .is_some_and(|meta| quorix_index::mapping_has_semantic_fields(&meta.mapping));
                (is_alias, init.is_some() || fin.is_some() || has_semantic)
            };
            if require_alias && !is_alias && !has_pipeline {
                return error_response(&QuorixError::IndexNotFound {
                    index: effective_target,
                    index_uuid: Some("_na_".to_owned()),
                });
            }
            if has_pipeline {
                let engine = Arc::clone(&self.engine);
                let idx = effective_target.clone();
                let doc_id = effective_id.clone();
                let doc_routing = effective_routing.clone();
                let src = ctx.body.clone();
                let ov = override_pipeline.clone();
                let sec = ctx.security_context.clone();
                let work = tokio::task::spawn_blocking(move || {
                    engine.shard_run_ingest_pipeline(
                        &idx,
                        doc_id.as_deref(),
                        doc_routing.as_deref(),
                        &src,
                        ov.as_deref(),
                        Some(&sec),
                    )
                });
                let ran = match tokio::time::timeout_at(deadline, work).await {
                    Ok(joined) => joined,
                    Err(_) => {
                        return error_response(&QuorixError::Timeout {
                            reason: "ingest pipeline did not finish before the request deadline"
                                .to_owned(),
                        });
                    }
                };
                let out = match ran {
                    Ok(Ok(Some(out))) => out,
                    Ok(Ok(None)) => {
                        return error_response(&QuorixError::Internal {
                            reason: "expected ingest pipeline result".to_owned(),
                            caused_by: None,
                        });
                    }
                    Ok(Err(err)) => return error_response(&err),
                    Err(err) => {
                        return error_response(&QuorixError::Internal {
                            reason: format!("ingest pipeline task failed: {err}"),
                            caused_by: None,
                        });
                    }
                };
                if out.index != effective_target {
                    let state = self.core.state();
                    if let Err(denied) = placement::check_bulk_item_rights(
                        &state,
                        &ctx.security_context,
                        &out.index,
                        op,
                    ) {
                        return error_response(&denied);
                    }
                    drop(state);
                }
                if out.dropped {
                    return dropped_write_response(&out.index, out.id.as_deref().unwrap_or(""));
                }
                if require_alias && self.core.state().alias(&out.index).is_none() {
                    return error_response(&QuorixError::IndexNotFound {
                        index: out.index,
                        index_uuid: Some("_na_".to_owned()),
                    });
                }
                let out_needs_create = {
                    let state = self.core.state();
                    !require_alias
                        && write_index_ref(&state, &out.index).is_none()
                        && !(op == "index"
                            && resolve_template(&state, &out.index)
                                .is_some_and(|t| t.data_stream.is_some()))
                };
                if out_needs_create
                    && let Some(response) = self.ensure_index(&ctx, &out.index, deadline).await
                {
                    return response;
                }
                effective_target = out.index;
                effective_id = out.id;
                effective_routing = out.routing;
                request.body = out.source.into();
                plain.body = Default::default();
                request
                    .headers
                    .retain(|(k, _)| !k.eq_ignore_ascii_case("content-length"));
                request
                    .headers
                    .push((repeat::PIPELINE_DONE_HEADER.to_owned(), "1".to_owned()));
                if effective_id.is_some() && request.method.eq_ignore_ascii_case("POST") {
                    request.method = "PUT".to_owned();
                }
                request.path = rewrite_doc_path(
                    &request.path,
                    &effective_target,
                    effective_id.as_deref(),
                    effective_routing.as_deref(),
                    op == "create",
                    true,
                );
                rewrote = true;
                pipeline_ran = true;
            }
        }

        let has_id = effective_id.is_some();
        let mut repeats = match op {
            "update" => has_id && update_repeats,
            _ => has_id,
        };
        let mut new_id: Option<String> = None;
        let can_gen_id = !has_id
            && matches!(op, "index" | "create")
            && if pipeline_ran {
                repeat::query_takes_id_after_pipeline(query)
            } else {
                repeat::query_takes_id(query)
            };
        if can_gen_id {
            let id = self.ids.next_id().to_string();
            let base_path = if rewrote { &request.path } else { &plain.path };
            if let Some(path) = repeat::path_with_id(base_path, &id, true, None) {
                request.method = "PUT".to_owned();
                request.path = path;
                request
                    .headers
                    .push((repeat::GENERATED_ID_HEADER.to_owned(), "1".to_owned()));
                effective_id = Some(id.clone());
                new_id = Some(id);
                repeats = true;
            }
        }

        let id_for_routing = effective_id.as_deref().unwrap_or("");
        let mut unclear: Option<Unclear> = None;
        let mut found = false;
        let write_cond = WriteCondition::from_query(op, query);
        loop {
            let state = self.core.state();
            let meta_opt = write_index_ref(&state, &effective_target)
                .and_then(Result::ok)
                .and_then(|name| state.index_by_name(name));
            let unit = if let Some(meta) = meta_opt {
                let check = if matches!(op, "index" | "create") {
                    repeat::check_split_write_routing(
                        meta,
                        id_for_routing,
                        effective_routing.as_deref(),
                    )
                } else {
                    repeat::check_split_read_routing(
                        meta,
                        id_for_routing,
                        effective_routing.as_deref(),
                    )
                };
                if let Err(err) = check {
                    return error_response(&err);
                }
                meta.unit_of(id_for_routing, effective_routing.as_deref())
            } else {
                0
            };
            let (node, key) =
                match write_target_unit(&state, &effective_target, unit, |n| is_present(&state, n))
                {
                    UnitWriteTarget::Primary {
                        node, uuid, unit, ..
                    } => (node, Some(ShardKey::new(uuid, unit))),
                    UnitWriteTarget::Unassigned { unit, .. } => {
                        if !self.wait_change(deadline).await {
                            return write_time_up_shard(
                                &effective_target,
                                Some(unit),
                                unclear.as_ref(),
                            );
                        }
                        continue;
                    }
                    UnitWriteTarget::Missing | UnitWriteTarget::Ambiguous => {
                        (self.me().clone(), None)
                    }
                };
            if let Some(first) = &unclear
                && !first.same_target(key)
            {
                // The name leads to another index or shard unit now; the document may be in the old one.
                return error_response(&call_error(&first.err));
            }
            if node == *self.me() {
                self.core.wait_primaries_applied(deadline).await;
            }
            let mut call = request.clone();
            call.timeout = Self::call_timeout(deadline);
            match call_node_http(&self.core, &node, call).await {
                Ok(answer) if is_not_run(&answer) => {
                    if !self.wait_change(deadline).await {
                        return to_response(answer, None);
                    }
                }
                Ok(mut answer) => {
                    if let Some(first) = &unclear {
                        if let Some(id) = &new_id {
                            if answer.status == 409 && !found {
                                let stream = stream_index(&state, &effective_target);
                                let probe_index = stream.as_deref().unwrap_or(&effective_target);
                                match self
                                    .probe_generated_doc(
                                        &plain,
                                        &node,
                                        probe_index,
                                        id,
                                        effective_routing.as_deref(),
                                        &request.body,
                                        deadline,
                                    )
                                    .await
                                {
                                    GeneratedProbe::FoundUnmodified {
                                        seq_no,
                                        primary_term,
                                    } => {
                                        found = true;
                                        let base_path = rewrite_doc_path(
                                            &plain.path,
                                            stream.as_deref().unwrap_or(&effective_target),
                                            None,
                                            effective_routing.as_deref(),
                                            false,
                                            pipeline_ran,
                                        );
                                        if let Some(path) = repeat::path_with_id(
                                            &base_path,
                                            id,
                                            false,
                                            stream.as_deref(),
                                        ) {
                                            request.path = repeat::path_with_if_seq_no(
                                                &path,
                                                seq_no,
                                                primary_term,
                                            );
                                            continue;
                                        }
                                    }
                                    GeneratedProbe::Unclear => {
                                        return write_time_up_shard(
                                            &effective_target,
                                            key.map(|k| k.shard),
                                            Some(first),
                                        );
                                    }
                                }
                            }
                            if found && answer.status == 409 {
                                return write_time_up_shard(
                                    &effective_target,
                                    key.map(|k| k.shard),
                                    Some(first),
                                );
                            }
                            if found && answer.status == 200 {
                                answer.status = 201;
                                let text = String::from_utf8_lossy(&answer.body);
                                answer.body = repeat::as_created(&text).into_bytes().into();
                            }
                        } else if let Some(reason) =
                            unclear_conflict_reason(op, &write_cond, answer.status, first)
                        {
                            return error_response(&QuorixError::UnavailableShards {
                                index: effective_target,
                                index_uuid: None,
                                shard: key.map(|k| quorix_common::ShardId::new(k.shard)),
                                reason,
                            });
                        }
                    }
                    return to_response(answer, None);
                }
                Err(err) if repeat::is_unclear(&err) && repeats => {
                    let first = unclear.get_or_insert(Unclear { target: key, err });
                    if !self.wait_change(deadline).await {
                        return write_time_up_shard(
                            &effective_target,
                            key.map(|k| k.shard),
                            Some(first),
                        );
                    }
                }
                Err(err) if !err.may_have_executed => {
                    if !self.wait_change(deadline).await {
                        return write_time_up_shard(
                            &effective_target,
                            key.map(|k| k.shard),
                            unclear.as_ref(),
                        );
                    }
                }
                Err(err) => return error_response(&call_error(&err)),
            }
        }
    }

    /// Creates a missing index at the cluster manager before a write to it is routed.
    /// Returns an answer only when the creation was refused.
    async fn ensure_index(
        &self,
        ctx: &HttpRequestContext,
        name: &str,
        deadline: Instant,
    ) -> Option<Response<FullBytesBody>> {
        let base = node_request(ctx, Self::call_timeout(deadline));
        self.ensure_index_with_base(&base, name, deadline).await
    }

    pub(super) async fn ensure_index_with_base(
        &self,
        base: &NodeHttpRequest,
        name: &str,
        deadline: Instant,
    ) -> Option<Response<FullBytesBody>> {
        let state = self.core.state();
        if write_index(&state, name).is_some()
            || name.is_empty()
            || name.starts_with(['_', '-', '+'])
        {
            return None;
        }
        if name.contains(['*', ',', '/', ' ', '?', '#', ':']) {
            return None;
        }
        // Leave refused auto-creation to the local engine so it returns index_not_found_exception
        // without aborting unrelated bulk items.
        if self
            .engine
            .check_auto_create_in_state(&state, name)
            .is_err()
        {
            return None;
        }
        self.create_index_at_leader(base, &state, name, deadline)
            .await
    }

    async fn create_index_at_leader(
        &self,
        base: &NodeHttpRequest,
        state: &ClusterState,
        name: &str,
        deadline: Instant,
    ) -> Option<Response<FullBytesBody>> {
        let data_stream = resolve_template(state, name).is_some_and(|t| t.data_stream.is_some());
        let carried_query = timeout_query(&base.path);
        let ack_limit =
            match ack_timeout_checked(carried_query.as_deref(), self.core.settings.manager_timeout)
            {
                Ok(limit) => limit,
                Err(err) => return Some(error_response(&err)),
            };
        let call_deadline = add_deadline(deadline, ack_limit);
        let mut path = if data_stream {
            format!("/_data_stream/{}", percent_encode(name))
        } else {
            format!("/{}", percent_encode(name))
        };
        if let Some(q) = &carried_query {
            path.push('?');
            path.push_str(q);
        }
        let mut request = base.clone();
        request.timeout = Self::call_timeout(call_deadline);
        request.method = "PUT".to_owned();
        request.path = path;
        request.body = Default::default();
        request.headers.retain(|(k, _)| {
            !matches!(
                k.to_ascii_lowercase().as_str(),
                "content-type" | "content-length"
            )
        });
        let core = Arc::clone(&self.core);
        let outcome = self
            .dispatch_with_call_deadline(&request, deadline, call_deadline, false, move |_, _| {
                match core.leader_id() {
                    Some(leader) => Choice::Node(leader),
                    None => Choice::Wait,
                }
            })
            .await;
        let answer = match outcome {
            Outcome::Local => match call_node_http(&self.core, self.me(), request).await {
                Ok(answer) => answer,
                Err(err) => return Some(error_response(&call_error(&err))),
            },
            Outcome::Remote(_, answer) => answer,
            Outcome::Failed(response) => return Some(response),
        };
        let body_text = String::from_utf8_lossy(&answer.body);
        let (exists, is_alias) = classify_ensure_index_error(answer.status, &body_text);
        if !(200..300).contains(&answer.status) && !exists {
            return Some(to_response(answer, None));
        }
        // The write is routed by this node's state; wait until it shows the index.
        while write_index(&self.core.state(), name).is_none() {
            if !self.wait_change(deadline).await {
                if is_alias {
                    return Some(to_response(answer, None));
                }
                break;
            }
        }
        None
    }

    async fn read(
        &self,
        mut ctx: HttpRequestContext,
        indices: Option<String>,
        cursor: Option<IdKind>,
    ) -> Response<FullBytesBody> {
        let group = ctx.matched.route.operation_group;
        if quorix_http::remote_clusters::has_remote_target(indices.as_deref())
            && matches!(group, "search" | "count" | "field_caps" | "create_pit")
        {
            return self.read_with_remotes(ctx, indices).await;
        }
        if group == "create_pit"
            && let Some(response) = self.create_pit_across(&ctx, indices.as_deref()).await
        {
            return response;
        }
        if ((group == "search" && cursor == Some(IdKind::Scroll))
            || group == "asynchronous_search.search")
            && let Some(response) = self.read_split(&mut ctx, indices.as_deref()).await
        {
            return response;
        }
        if cursor.is_none()
            && self.core.has_cluster()
            && matches!(group, "delete_by_query" | "update_by_query" | "reindex")
            && !(group == "reindex" && reindex_has_remote(&ctx.body))
        {
            let kind = match group {
                "delete_by_query" => quorix_http::by_query::Kind::Delete,
                "update_by_query" => quorix_http::by_query::Kind::Update,
                _ => quorix_http::by_query::Kind::Reindex,
            };
            // Always run clustered by-query through the cluster backend so bulk writes and
            // refreshes follow the current primary even if the local copy is a replica or moves.
            return self.by_query_across(&mut ctx, kind).await;
        }
        let mut read_indices = indices;
        if cursor.is_none()
            && matches!(group, "search_template" | "msearch_template" | "rank_eval")
            && self.core.has_cluster()
        {
            if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
                return error_response(&denied);
            }
            read_indices = ctx.matched.param("index").map(str::to_owned);
        }
        if cursor.is_none()
            && let Some(response) = self.read_split(&mut ctx, read_indices.as_deref()).await
        {
            return response;
        }
        let indices = read_indices;
        let expr = match indices {
            Some(expr) => Some(expr),
            None if group == "reindex" => match reindex_sources(&ctx.body) {
                Some(expr) => Some(expr),
                None => return self.run_local(ctx, cursor).await,
            },
            None if matches!(group, "sql.query" | "ppl.query") => {
                let state = self.core.state();
                match sql_ppl_target_indices(&state, group, &ctx.body) {
                    Some(expr) => Some(expr),
                    None => return self.run_local(ctx, cursor).await,
                }
            }
            None if BODY_TARGETED.contains(&group) => match body_indices(group, &ctx.body) {
                Some(expr) => Some(expr),
                None => return self.run_local(ctx, cursor).await,
            },
            None => None,
        };
        let (selected_shards, preference) =
            match parse_preference_checked(ctx.query.extra.get("preference").map(String::as_str)) {
                Ok(parsed) => parsed,
                Err(err) => return error_response(&err),
            };
        if is_doc_read_group(group)
            && let Some(target) = expr.as_deref()
        {
            if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
                return error_response(&denied);
            }
            if let Some(response) = self
                .route_split_doc_read(&ctx, group, target, selected_shards.as_ref(), &preference)
                .await
            {
                return match response {
                    Ok(outcome) => self.finish(ctx, outcome, cursor).await,
                    Err(resp) => resp,
                };
            }
            if let Some(shards) = &selected_shards {
                let (id, routing) = extract_doc_read_key(group, &ctx);
                let state = self.core.state();
                if let Some(meta) = state.index_by_name(target).or_else(|| {
                    write_index_ref(&state, target)
                        .and_then(Result::ok)
                        .and_then(|name| state.index_by_name(name))
                }) && !shards.contains(&meta.shard_math().doc_shard(&id, routing.as_deref()))
                {
                    let (status, value) = steps::error_body(
                        503,
                        "no_shard_available_action_exception",
                        "no node holds an in-sync copy",
                    );
                    return split::json_response(status, &value);
                }
            }
        }
        let deadline = Instant::now() + READ_WAIT;
        let request = node_request(&ctx, Self::call_timeout(deadline));
        let me = self.me().clone();
        let core = Arc::clone(&self.core);
        let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
        let only_local_fresh = if preference == SearchPreference::OnlyLocal {
            Some(super::write_gate::wait_local_fresh(&core, lease, deadline).await)
        } else {
            None
        };
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let outcome = self
            .dispatch(&request, deadline, true, move |state, tried| {
                let copies = copies_of(state, expr.as_deref());
                if copies.is_empty() {
                    return Choice::Node(me.clone());
                }
                let local_fresh = only_local_fresh
                    .unwrap_or_else(|| core.is_caught_up() && check_lease(&core, lease).is_ok());
                if preference == SearchPreference::Default {
                    let unit_copies = if placement::any_split(state, &copies) {
                        copies_for_all_units(state, &copies)
                    } else {
                        copies
                    };
                    // A node that has not caught up with the cluster yet, or that was cut off from
                    // it, may hold an old copy that its old state still calls in sync; others go
                    // first.
                    let mut skip = tried.to_vec();
                    if !local_fresh {
                        skip.push(me.clone());
                    }
                    let node = read_node(
                        &me,
                        &unit_copies,
                        &state.data_order,
                        rotate,
                        |n| is_present(state, n),
                        &skip,
                    );
                    return match node {
                        Some(node) => Choice::Node(node),
                        None if !tried.is_empty() => Choice::NoMore,
                        // No node holds every named index: this node's engine decides what to do.
                        None => Choice::Node(me.clone()),
                    };
                }
                let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
                let selected_map: BTreeMap<String, BTreeSet<u32>> = match &selected_shards {
                    Some(shards) if !is_doc_read_group(group) => order
                        .iter()
                        .map(|name| (name.clone(), shards.clone()))
                        .collect(),
                    _ => BTreeMap::new(),
                };
                let (targets, _) = unit_targets_for(state, &order, &selected_map);
                let manager = core.leader_id();
                match pick_read_node(
                    state,
                    &me,
                    manager.as_ref(),
                    &targets,
                    rotate,
                    &preference,
                    local_fresh,
                    |n| is_present(state, n),
                    tried,
                ) {
                    ReadChoice::One(node) => Choice::Node(node),
                    ReadChoice::Failed(status, kind, reason) => {
                        let (_, value) = steps::error_body(status, kind, &reason);
                        Choice::Failed(split::json_response(status, &value))
                    }
                    ReadChoice::Spread if is_doc_read_group(group) => {
                        let (_, value) = steps::error_body(
                            503,
                            "no_shard_available_action_exception",
                            "no node holds an in-sync copy",
                        );
                        Choice::Failed(split::json_response(503, &value))
                    }
                    ReadChoice::Spread => Choice::Node(me.clone()),
                }
            })
            .await;
        self.finish(ctx, outcome, cursor).await
    }

    async fn route_split_doc_read(
        &self,
        ctx: &HttpRequestContext,
        group: &str,
        target: &str,
        selected_shards: Option<&BTreeSet<u32>>,
        preference: &SearchPreference,
    ) -> Option<Result<Outcome, Response<FullBytesBody>>> {
        let (index_name, unit, logical_shard) = {
            let state = self.core.state();
            let meta = state.index_by_name(target).or_else(|| {
                write_index_ref(&state, target)
                    .and_then(Result::ok)
                    .and_then(|name| state.index_by_name(name))
            })?;
            if !meta.is_split() {
                return None;
            }
            let (id, routing) = extract_doc_read_key(group, ctx);
            if let Err(err) = repeat::check_split_read_routing(meta, &id, routing.as_deref()) {
                return Some(Err(error_response(&err)));
            }
            (
                meta.name.clone(),
                meta.unit_of(&id, routing.as_deref()),
                meta.shard_math().doc_shard(&id, routing.as_deref()),
            )
        };
        if selected_shards.is_some_and(|s| !s.contains(&logical_shard)) {
            let (status, value) = steps::error_body(
                503,
                "no_shard_available_action_exception",
                "no node holds an in-sync copy",
            );
            return Some(Err(split::json_response(status, &value)));
        }
        let deadline = Instant::now() + READ_WAIT;
        let request = node_request(ctx, Self::call_timeout(deadline));
        let me = self.me().clone();
        let core = Arc::clone(&self.core);
        let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
        let only_local_fresh = if *preference == SearchPreference::OnlyLocal {
            Some(super::write_gate::wait_local_fresh(&core, lease, deadline).await)
        } else {
            None
        };
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let preference = preference.clone();
        let outcome = self
            .dispatch(&request, deadline, true, move |state, tried| {
                let Some(meta) = state.index_by_name(&index_name) else {
                    return Choice::Node(me.clone());
                };
                let local_fresh = only_local_fresh
                    .unwrap_or_else(|| core.is_caught_up() && check_lease(&core, lease).is_ok());
                let unit_alloc = placement::unit_copies_of(meta, unit);
                let unplaced = meta.unit_allocation(unit).is_some_and(|a| {
                    a.primary.is_none() && a.in_sync.is_empty() && a.recovering.is_empty()
                });
                let target = UnitTarget {
                    index: meta.name.clone(),
                    shard: unit,
                    split: true,
                    primary: unit_alloc.primary,
                    in_sync: unit_alloc.in_sync,
                    unplaced,
                };
                let manager = core.leader_id();
                match pick_read_node(
                    state,
                    &me,
                    manager.as_ref(),
                    std::slice::from_ref(&target),
                    rotate,
                    &preference,
                    local_fresh,
                    |n| is_present(state, n),
                    tried,
                ) {
                    ReadChoice::One(node) => Choice::Node(node),
                    ReadChoice::Failed(status, kind, reason) => {
                        let (_, value) = steps::error_body(status, kind, &reason);
                        Choice::Failed(split::json_response(status, &value))
                    }
                    ReadChoice::Spread if preference == SearchPreference::Default => {
                        if !tried.is_empty() {
                            Choice::NoMore
                        } else {
                            Choice::Node(me.clone())
                        }
                    }
                    ReadChoice::Spread => {
                        let (_, value) = steps::error_body(
                            503,
                            "no_shard_available_action_exception",
                            "no node holds an in-sync copy",
                        );
                        Choice::Failed(split::json_response(503, &value))
                    }
                }
            })
            .await;
        Some(Ok(outcome))
    }

    async fn fan_out(
        &self,
        ctx: HttpRequestContext,
        indices: Option<String>,
    ) -> Response<FullBytesBody> {
        let group = ctx.matched.route.operation_group;
        let state = self.core.state();
        let is_broadcast = matches!(
            group,
            "indices.refresh"
                | "indices.flush"
                | "indices.forcemerge"
                | "indices.clear_cache"
                | "knn.warmup"
                | "knn.clear_cache"
        );
        let all: Vec<NodeId> = state.nodes.keys().cloned().collect();
        if is_broadcast {
            let primary_only = group == "indices.forcemerge"
                && query_value(ctx.uri.query(), "primary_only") == Some("true");
            let plan =
                broadcast_plan_for_state(&state, indices.as_deref(), &all, primary_only, |n| {
                    is_present(&state, n)
                });
            return self.fan_out_broadcast(ctx, plan).await;
        }
        let plan =
            report_plan_for_state(&state, indices.as_deref(), &all, |n| is_present(&state, n));
        let holders = &plan.holders;
        let me = self.me().clone();
        if holders.iter().all(|n| *n == me) {
            return self.run_local(ctx, None).await;
        }
        let request = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut calls = JoinSet::new();
        let loopback_local = group == "indices.stats";
        for node in holders.iter().filter(|n| loopback_local || **n != me) {
            let core = Arc::clone(&self.core);
            let node = node.clone();
            let request = request.clone();
            calls.spawn(async move { (node.clone(), call_node_http(&core, &node, request).await) });
        }
        let mut answers: Vec<NodeHttpResponse> = Vec::new();
        let mut failed_nodes: Vec<(NodeId, String, String)> = Vec::new();
        let mut local_answer: Option<Response<FullBytesBody>> = None;
        if !loopback_local && holders.contains(&me) {
            local_answer = Some(self.inner.handle(ctx).await);
        }
        let mut last_error: Option<NodeCallError> = None;
        while let Some(joined) = calls.join_next().await {
            match joined {
                Ok((node, Ok(answer))) => {
                    if matches!(answer.status, 400 | 403 | 404) && !has_shards_field(&answer.body) {
                        return to_response(answer, None);
                    }
                    if answer.status >= 500 && !has_shards_field(&answer.body) {
                        let text = String::from_utf8_lossy(&answer.body);
                        let (error_type, reason) = error_of(&text);
                        failed_nodes.push((node, error_type, reason));
                        continue;
                    }
                    answers.push(answer);
                }
                Ok((node, Err(err))) => {
                    let converted = call_error(&err);
                    failed_nodes.push((
                        node,
                        converted.error_type().to_owned(),
                        converted.formatted_reason().into_owned(),
                    ));
                    last_error = Some(err);
                }
                Err(err) => {
                    failed_nodes.push((
                        me.clone(),
                        "internal_exception".to_owned(),
                        format!("fan-out task failed: {err}"),
                    ));
                }
            }
        }
        let mut bodies: Vec<Vec<u8>> = Vec::new();
        let mut template: Option<Response<FullBytesBody>> = None;
        if let Some(local) = local_answer {
            let status = local.status().as_u16();
            let (parts, body) = local.into_parts();
            let bytes = body.into_bytes().to_vec();
            if matches!(status, 400 | 403 | 404) && !has_shards_field(&bytes) {
                return Response::from_parts(parts, FullBytesBody::new(bytes));
            }
            if status >= 500 && !has_shards_field(&bytes) {
                let text = String::from_utf8_lossy(&bytes);
                let (error_type, reason) = error_of(&text);
                failed_nodes.push((me.clone(), error_type, reason));
            } else {
                bodies.push(bytes);
                template = Some(Response::from_parts(parts, FullBytesBody::empty()));
            }
        }
        let mut first_status = template.as_ref().map(|t| t.status().as_u16());
        for answer in &answers {
            bodies.push(answer.body.to_vec());
            first_status.get_or_insert(answer.status);
        }
        if bodies.is_empty() {
            return match last_error {
                Some(err) => error_response(&call_error(&err)),
                None => Self::unavailable("no node answered"),
            };
        }
        let refs: Vec<&[u8]> = bodies.iter().map(Vec::as_slice).collect();
        match fanout::merge_shards_with_failures(&refs, &plan, &failed_nodes) {
            Some(merged) => match template {
                Some(t) => {
                    let (mut parts, _) = t.into_parts();
                    parts.headers.remove("content-length");
                    Response::from_parts(parts, FullBytesBody::new(merged))
                }
                None => {
                    let status = first_status.unwrap_or(200);
                    let first = answers.into_iter().next();
                    match first {
                        Some(a) => to_response(
                            NodeHttpResponse {
                                status,
                                headers: a.headers,
                                body: merged.into(),
                            },
                            None,
                        ),
                        None => Self::unavailable("no node answered"),
                    }
                }
            },
            // Not an answer with shard counts: the first answer stands.
            None => match (template, answers.into_iter().next()) {
                (Some(t), _) => {
                    let (parts, _) = t.into_parts();
                    Response::from_parts(parts, FullBytesBody::new(bodies.swap_remove(0)))
                }
                (None, Some(a)) => to_response(a, None),
                (None, None) => Self::unavailable("no node answered"),
            },
        }
    }

    async fn fan_out_broadcast(
        &self,
        ctx: HttpRequestContext,
        plan: placement::BroadcastPlan,
    ) -> Response<FullBytesBody> {
        let me = self.me().clone();
        let run_local = plan.holders.is_empty() || plan.holders.contains(&me);
        let request = (!plan.holders.iter().all(|n| *n == me))
            .then(|| node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT)));
        let mut calls = JoinSet::new();
        if let Some(request) = request {
            for node in plan.holders.iter().filter(|n| **n != me) {
                let core = Arc::clone(&self.core);
                let node = node.clone();
                let request = request.clone();
                calls.spawn(
                    async move { (node.clone(), call_node_http(&core, &node, request).await) },
                );
            }
        }
        let mut outcomes: Vec<(NodeId, fanout::BroadcastNodeOutcome)> = Vec::new();
        let mut raw_responses: Vec<Option<Response<FullBytesBody>>> = Vec::new();
        if run_local {
            let local = self.inner.handle(ctx).await;
            let status = local.status().as_u16();
            let (parts, body) = local.into_parts();
            let bytes = body.into_bytes().to_vec();
            raw_responses.push(Some(Response::from_parts(
                parts,
                FullBytesBody::new(bytes.clone()),
            )));
            outcomes.push((
                me,
                fanout::BroadcastNodeOutcome::Http {
                    status,
                    body: bytes,
                },
            ));
        }
        while let Some(joined) = calls.join_next().await {
            match joined {
                Ok((node, Ok(answer))) => {
                    let status = answer.status;
                    let bytes = answer.body.to_vec();
                    raw_responses.push(Some(to_response(answer, None)));
                    outcomes.push((
                        node,
                        fanout::BroadcastNodeOutcome::Http {
                            status,
                            body: bytes,
                        },
                    ));
                }
                Ok((node, Err(err))) => {
                    let converted = call_error(&err);
                    raw_responses.push(None);
                    outcomes.push((
                        node,
                        fanout::BroadcastNodeOutcome::CallError {
                            status: converted.status_code(),
                            error_type: converted.error_type().to_owned(),
                            reason: converted.formatted_reason().into_owned(),
                        },
                    ));
                }
                Err(_) => {}
            }
        }
        match fanout::merge_broadcast_responses(&plan, &outcomes) {
            fanout::BroadcastMerge::Shards { status, body } => Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(FullBytesBody::new(body))
                .unwrap_or_else(|_| Self::unavailable("failed to build broadcast response")),
            fanout::BroadcastMerge::PassThrough(idx) => raw_responses
                .get_mut(idx)
                .and_then(Option::take)
                .unwrap_or_else(|| Self::unavailable("no node answered")),
        }
    }

    async fn task(&self, ctx: HttpRequestContext) -> Response<FullBytesBody> {
        let id = ctx.matched.param("task_id").map(str::to_owned);
        let target = id
            .as_deref()
            .and_then(task_node)
            .and_then(|n| NodeId::new(n).ok())
            .filter(|n| n != self.me() && self.core.state().node(n).is_some());
        let Some(node) = target else {
            return self.run_local(ctx, None).await;
        };
        let request = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        match call_node_http(&self.core, &node, request).await {
            Ok(answer) => to_response(answer, None),
            Err(err) => error_response(&call_error(&err)),
        }
    }

    async fn cursor(&self, ctx: HttpRequestContext, kind: IdKind) -> Response<FullBytesBody> {
        let path_id = ctx
            .matched
            .param("scroll_id")
            .or_else(|| ctx.matched.param("id"))
            .map(str::to_owned);
        // `scroll_id` may also be a parameter of the URL.
        let query_id = (kind == IdKind::Scroll && path_id.is_none())
            .then(|| ctx.query.extra.get("scroll_id").cloned())
            .flatten();
        let body_text = std::str::from_utf8(&ctx.body).ok().map(str::to_owned);
        let mut ids: Vec<String> = Vec::new();
        if let Some(url) = path_id.as_ref().or(query_id.as_ref()) {
            ids.extend(url.split(',').filter(|s| !s.is_empty()).map(str::to_owned));
        }
        if let Some(text) = &body_text {
            ids.extend(request_ids(text, kind));
        }
        if let Some(response) = self.cursor_across(&ctx, kind, &ids).await {
            return response;
        }
        // Ids by node; an id without prefix or with a node that is not here belongs to this node.
        let mut by_node: BTreeMap<NodeId, Vec<String>> = BTreeMap::new();
        {
            let state = self.core.state();
            for id in &ids {
                let owner = split(id)
                    .and_then(|(node, rest)| NodeId::new(node).ok().map(|n| (n, rest)))
                    .filter(|(n, _)| *n == *self.me() || state.node(n).is_some());
                match owner {
                    Some((node, rest)) => by_node.entry(node).or_default().push(rest.to_owned()),
                    None => by_node
                        .entry(self.me().clone())
                        .or_default()
                        .push(id.clone()),
                }
            }
        }
        let only_here = by_node.keys().all(|n| n == self.me());
        let none_prefixed = ids.iter().all(|id| split(id).is_none());
        if by_node.is_empty() || (only_here && none_prefixed) {
            return self.run_local(ctx, Some(kind)).await;
        }
        let deadline = Instant::now() + READ_WAIT;
        let base = node_request(&ctx, Self::call_timeout(deadline));
        let mut calls: Vec<(NodeId, NodeHttpRequest)> = Vec::new();
        for (node, stripped) in &by_node {
            let mut request = base.clone();
            if let Some(path) = &path_id {
                request.path = replace_path_id(&request.path, path, &stripped.join(","));
            }
            if query_id.is_some() {
                request.path = replace_parameter(&request.path, "scroll_id", &stripped.join(","));
            }
            if let Some(text) = &body_text {
                if by_node.len() == 1 {
                    if let (Some(new), _) = strip_request(text, kind) {
                        request.body = new.into_bytes().into();
                    }
                } else if path_id.is_none() {
                    request.body = ids_body(kind, stripped).into_bytes().into();
                }
            }
            calls.push((node.clone(), request));
        }
        let mut set = JoinSet::new();
        for (node, request) in calls {
            let core = Arc::clone(&self.core);
            set.spawn(async move {
                let result = call_node_http(&core, &node, request).await;
                (node, result)
            });
        }
        let mut answers: Vec<(NodeId, NodeHttpResponse)> = Vec::new();
        let mut failure: Option<NodeCallError> = None;
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((node, Ok(answer))) => answers.push((node, answer)),
                Ok((_, Err(err))) => failure = Some(err),
                Err(_) => {}
            }
        }
        if answers.len() == 1 && failure.is_none() {
            let (node, answer) = answers.swap_remove(0);
            return to_response(answer, Some((kind, &node)));
        }
        if answers.is_empty() {
            return match failure {
                Some(err) => error_response(&call_error(&err)),
                None => Self::unavailable("no node answered"),
            };
        }
        match merge_cursor_answers(
            kind,
            &answers.iter().map(|(_, a)| a).collect::<Vec<_>>(),
            failure.is_some(),
        ) {
            Some(answer) => to_response(answer, None),
            None => {
                let (node, answer) = answers.swap_remove(0);
                to_response(answer, Some((kind, &node)))
            }
        }
    }

    async fn bulk(&self, mut ctx: HttpRequestContext) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let query = ctx.uri.query().map(str::to_owned);
        let deadline = Self::deadline(query.as_deref(), &["timeout"], WRITE_TIMEOUT);
        let body = ctx.body.clone();
        let Ok(text) = std::str::from_utf8(&body) else {
            return self.run_local(ctx, None).await;
        };
        if !body.trim_ascii().is_empty() && !text.ends_with('\n') {
            return self.run_local(ctx, None).await;
        }
        let path_index = ctx.matched.param("index").map(str::to_owned);
        let Some(actions) = bulk::parse_actions(text, path_index.as_deref()) else {
            return self.run_local(ctx, None).await;
        };
        if actions.is_empty() {
            return self.run_local(ctx, None).await;
        }
        if let Err(err) = bulk::validate_split_bulk_request(text, &actions) {
            return error_response(&err);
        }
        let denied: Vec<Option<QuorixError>> = if ctx.security_context.access.is_some() {
            let state = self.core.state();
            actions
                .iter()
                .map(|a| {
                    let name = a.index.as_deref()?;
                    placement::check_bulk_item_rights(&state, &ctx.security_context, name, a.op)
                        .err()
                })
                .collect()
        } else {
            vec![None; actions.len()]
        };
        let url_require_alias =
            query_value(query.as_deref(), "require_alias").is_some_and(|v| v == "true");
        let query_pipeline = query_value(query.as_deref(), "pipeline");
        let mut creates: BTreeMap<&str, bool> = BTreeMap::new();
        let mut any_missing_with_pipeline = false;
        let mut pipe_cache: BTreeMap<(&str, Option<String>), bool> = BTreeMap::new();
        {
            let state = self.core.state();
            for (action, err) in actions.iter().zip(&denied) {
                if err.is_some() {
                    continue;
                }
                let Some(name) = action.index.as_deref() else {
                    continue;
                };
                let line = text.get(action.line.clone()).unwrap_or("");
                if matches!(action.op, "index" | "create") {
                    let is_missing = write_index_ref(&state, name).is_none();
                    let line_pipeline = bulk::action_meta_value(line, action.op, "pipeline");
                    let eff_pipeline = line_pipeline.as_deref().or(query_pipeline);
                    let has_pipe = if is_missing {
                        *pipe_cache
                            .entry((name, eff_pipeline.map(str::to_owned)))
                            .or_insert_with(|| {
                                let (init, fin) =
                                    self.engine.resolve_ingest_pipelines(name, eff_pipeline);
                                init.is_some() || fin.is_some()
                            })
                    } else {
                        false
                    };
                    if has_pipe {
                        any_missing_with_pipeline = true;
                        continue;
                    }
                    if action.op == "index"
                        && is_missing
                        && resolve_template(&state, name).is_some_and(|t| t.data_stream.is_some())
                    {
                        continue;
                    }
                    let req_alias = action.require_alias.unwrap_or(url_require_alias);
                    creates
                        .entry(name)
                        .and_modify(|v| *v &= req_alias)
                        .or_insert(req_alias);
                } else if bulk::action_is_external_delete(line, action.op) {
                    // External-version delete auto-creates a missing index regardless of require_alias.
                    creates.insert(name, false);
                }
            }
        }
        let mut create_failures: BTreeMap<String, (u16, String)> = BTreeMap::new();
        if !creates.is_empty() {
            let state = self.core.state();
            let base = node_request(&ctx, Self::call_timeout(deadline));
            let mut policy = None;
            for (name, req_alias) in creates {
                if req_alias
                    || write_index(&state, name).is_some()
                    || name.is_empty()
                    || name.starts_with(['_', '-', '+'])
                    || name.contains(['*', ',', '/', ' ', '?', '#', ':'])
                {
                    continue;
                }
                let auto_create =
                    policy.get_or_insert_with(|| self.engine.auto_create_policy(&state));
                if auto_create.as_ref().is_ok_and(|p| p.check(name).is_ok())
                    && let Some(response) = self
                        .create_index_at_leader(&base, &state, name, deadline)
                        .await
                {
                    let status = response.status().as_u16();
                    let body = response.into_body().into_bytes();
                    let err_json = error_json_of(&String::from_utf8_lossy(&body));
                    create_failures.insert(name.to_owned(), (status, err_json));
                }
            }
        }
        let any_split = {
            let state = self.core.state();
            actions.iter().any(|a| {
                a.index
                    .as_deref()
                    .is_some_and(|name| is_split_target(&state, name))
            })
        };
        if any_split || any_missing_with_pipeline || !create_failures.is_empty() {
            return self
                .bulk_split_sharded(
                    &ctx,
                    &body,
                    text,
                    &actions,
                    denied,
                    &create_failures,
                    deadline,
                )
                .await;
        }
        self.bulk_split(&ctx, text, &actions, deadline).await
    }

    fn bulk_target(&self, state: &ClusterState, action: &bulk::Action) -> BulkTarget {
        let Some(name) = action.index.as_deref() else {
            return BulkTarget::Node(self.me().clone(), None);
        };
        match write_target(state, name, |n| is_present(state, n)) {
            WriteTarget::Primary { node, index } => {
                let uuid = state.index_by_name(&index).map(|meta| meta.uuid);
                BulkTarget::Node(node, uuid)
            }
            WriteTarget::Unassigned { .. } => BulkTarget::Unassigned,
            // The engine of this node answers with the error item for the action.
            WriteTarget::Missing | WriteTarget::Ambiguous => {
                BulkTarget::Node(self.me().clone(), None)
            }
        }
    }

    /// Action lines with an id for the documents that have none and may get one here.
    fn lines_with_ids(
        &self,
        query: Option<&str>,
        text: &str,
        actions: &[bulk::Action],
    ) -> BTreeMap<usize, String> {
        let mut lines = BTreeMap::new();
        if !repeat::query_takes_id(query) {
            return lines;
        }
        let state = self.core.state();
        let mut taking: BTreeMap<&str, bool> = BTreeMap::new();
        for (p, action) in actions.iter().enumerate() {
            let Some(name) = action.index.as_deref() else {
                continue;
            };
            if action.id != bulk::ActionId::Free
                || !matches!(action.op, "index" | "create")
                || !*taking
                    .entry(name)
                    .or_insert_with(|| repeat::takes_ids(&state, name))
            {
                continue;
            }
            let id = self.ids.next_id().to_string();
            if let Some(line) = text
                .get(action.line.clone())
                .and_then(|line| bulk::line_with_id(line, &id))
            {
                lines.insert(p, line);
            }
        }
        lines
    }

    async fn bulk_split(
        &self,
        ctx: &HttpRequestContext,
        text: &str,
        actions: &[bulk::Action],
        deadline: Instant,
    ) -> Response<FullBytesBody> {
        let mut base = node_request(ctx, Self::call_timeout(deadline));
        base.body = Default::default();
        let answer = self
            .bulk_split_with_base(&base, ctx.uri.query(), text, actions, deadline)
            .await;
        to_response(answer, None)
    }

    pub(super) async fn bulk_split_with_base(
        &self,
        base: &NodeHttpRequest,
        query: Option<&str>,
        text: &str,
        actions: &[bulk::Action],
        deadline: Instant,
    ) -> NodeHttpResponse {
        if let Err(err) = bulk::validate_split_bulk_request(text, actions) {
            let (parts, body) = error_response(&err).into_parts();
            return NodeHttpResponse {
                status: parts.status.as_u16(),
                headers: vec![(
                    "content-type".to_owned(),
                    "application/json; charset=UTF-8".to_owned(),
                )],
                body: body.into_bytes(),
            };
        }
        let mut lines = self.lines_with_ids(query, text, actions);
        let mut pending: Vec<usize> = (0..actions.len()).collect();
        let mut items: Vec<Option<String>> = vec![None; actions.len()];
        // Actions whose first try broke off, and those whose document was found later.
        let mut unclear: BTreeMap<usize, Unclear> = BTreeMap::new();
        let mut found: BTreeSet<usize> = BTreeSet::new();
        let mut last_not_run: BTreeMap<usize, String> = BTreeMap::new();
        let mut took = 0u64;
        while !pending.is_empty() && Instant::now() < deadline {
            let state = self.core.state();
            let mut groups: BTreeMap<NodeId, Vec<(usize, Option<IndexUuid>)>> = BTreeMap::new();
            let mut waiting = false;
            for &p in &pending {
                match self.bulk_target(&state, &actions[p]) {
                    BulkTarget::Node(node, index) => match unclear.get(&p) {
                        // The name leads to another index or shard now; the document may be in the old one.
                        Some(first) if !first.same_target(index.map(ShardKey::whole)) => {
                            last_not_run.remove(&p);
                            items[p] = Some(call_failed(&actions[p], &first.err));
                        }
                        _ => groups.entry(node).or_default().push((p, index)),
                    },
                    BulkTarget::Unassigned => waiting = true,
                }
            }
            let mut set = JoinSet::new();
            for (node, sent) in groups {
                let mut request = base.clone();
                request.body = bulk::assemble(text, actions, sent.iter().map(|(p, _)| *p), &lines)
                    .into_bytes()
                    .into();
                request.timeout = Self::call_timeout(deadline);
                let is_local = node == *self.me();
                let core = Arc::clone(&self.core);
                set.spawn(async move {
                    if is_local {
                        core.wait_primaries_applied(deadline).await;
                    }
                    let result = call_node_http(&core, &node, request).await;
                    (node, sent, result)
                });
            }
            let mut retry = waiting;
            while let Some(joined) = set.join_next().await {
                let Ok((node, sent, result)) = joined else {
                    retry = true;
                    continue;
                };
                let positions: Vec<usize> = sent.iter().map(|(p, _)| *p).collect();
                match settle_group(actions, &positions, result) {
                    Settled::Done { answered, took: t } => {
                        took = took.max(t);
                        let mask = answered.iter().any(|item| maybe_not_run(item)).then(|| {
                            let keys: Vec<(Option<ShardKey>, Option<String>)> = sent
                                .iter()
                                .map(|(p, index)| {
                                    let line = lines.get(p).map_or_else(
                                        || text.get(actions[*p].line.clone()).unwrap_or(""),
                                        String::as_str,
                                    );
                                    (
                                        index.map(ShardKey::whole),
                                        bulk::line_meta_value(line, actions[*p].op, "_id"),
                                    )
                                })
                                .collect();
                            not_run_retry_mask(&positions, &keys, &answered, &unclear)
                        });
                        for (i, (p, mut item)) in
                            positions.iter().copied().zip(answered).enumerate()
                        {
                            if let Some(mask) = &mask {
                                if mask[i] {
                                    last_not_run.insert(p, item);
                                    retry = true;
                                    continue;
                                }
                                if !unclear.contains_key(&p) && maybe_not_run(&item) {
                                    last_not_run.remove(&p);
                                    items[p] = Some(item);
                                    continue;
                                }
                            }
                            if !last_not_run.is_empty() {
                                last_not_run.remove(&p);
                            }
                            if let Some(first) = unclear.get(&p) {
                                let action_line = lines.get(&p).map_or_else(
                                    || text.get(actions[p].line.clone()).unwrap_or(""),
                                    String::as_str,
                                );
                                if let Some(line) = lines.get(&p).cloned() {
                                    let status = bulk::item_status(&item);
                                    let stream = actions[p]
                                        .index
                                        .as_deref()
                                        .and_then(|name| stream_index(&state, name));
                                    if status == Some(409) && !found.contains(&p) {
                                        let probe_index = stream
                                            .as_deref()
                                            .or(actions[p].index.as_deref())
                                            .unwrap_or("");
                                        let doc_id =
                                            bulk::line_meta_value(&line, actions[p].op, "_id");
                                        let routing =
                                            bulk::line_meta_value(&line, actions[p].op, "routing");
                                        let routing = routing.or_else(|| {
                                            query_value(query, "routing").map(percent_decode)
                                        });
                                        let expected_source = text
                                            .get(actions[p].line.end..actions[p].range.end)
                                            .unwrap_or("")
                                            .as_bytes();
                                        if let Some(id) = doc_id {
                                            match self
                                                .probe_generated_doc(
                                                    base,
                                                    &node,
                                                    probe_index,
                                                    &id,
                                                    routing.as_deref(),
                                                    expected_source,
                                                    deadline,
                                                )
                                                .await
                                            {
                                                GeneratedProbe::FoundUnmodified {
                                                    seq_no,
                                                    primary_term,
                                                } => {
                                                    if let Some(again) =
                                                        bulk::line_as_index_conditional(
                                                            &line,
                                                            stream.as_deref(),
                                                            seq_no,
                                                            primary_term,
                                                        )
                                                    {
                                                        found.insert(p);
                                                        lines.insert(p, again);
                                                        retry = true;
                                                        continue;
                                                    }
                                                }
                                                GeneratedProbe::Unclear => {
                                                    items[p] = Some(bulk::failed_item(
                                                        &actions[p],
                                                        503,
                                                        "unavailable_shards_exception",
                                                        &time_up_reason(Some(first)),
                                                    ));
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if status == Some(409) && found.contains(&p) {
                                        items[p] = Some(bulk::failed_item(
                                            &actions[p],
                                            503,
                                            "unavailable_shards_exception",
                                            &time_up_reason(Some(first)),
                                        ));
                                        continue;
                                    }
                                    if status == Some(200) {
                                        item = repeat::as_created(&item);
                                    }
                                    if actions[p].op == "create" {
                                        item = item.replacen("\"index\"", "\"create\"", 1);
                                    } else {
                                        item = item.replacen("\"create\"", "\"index\"", 1);
                                    }
                                } else {
                                    let cond =
                                        WriteCondition::from_bulk(actions[p].op, action_line);
                                    if let Some(reason) = unclear_conflict_reason(
                                        actions[p].op,
                                        &cond,
                                        bulk::item_status(&item).unwrap_or(200),
                                        first,
                                    ) {
                                        items[p] = Some(bulk::failed_item(
                                            &actions[p],
                                            503,
                                            "unavailable_shards_exception",
                                            &reason,
                                        ));
                                        continue;
                                    }
                                }
                            }
                            items[p] = Some(item);
                        }
                    }
                    Settled::Failed(list) => {
                        for (p, item) in positions.iter().zip(list) {
                            if !last_not_run.is_empty() {
                                last_not_run.remove(p);
                            }
                            items[*p] = Some(item);
                        }
                    }
                    Settled::Unclear(err) => {
                        let eff_ids: Vec<Option<String>> = actions
                            .iter()
                            .enumerate()
                            .map(|(p, action)| {
                                let line = lines.get(&p).map_or_else(
                                    || text.get(action.line.clone()).unwrap_or(""),
                                    String::as_str,
                                );
                                bulk::line_meta_value(line, action.op, "_id")
                            })
                            .collect();
                        let sent_keys: Vec<(usize, Option<ShardKey>)> = sent
                            .iter()
                            .map(|(p, index)| (*p, index.map(ShardKey::whole)))
                            .collect();
                        let mask = bulk::unclear_retry_mask(
                            actions,
                            &eff_ids,
                            &BTreeSet::new(),
                            &sent_keys,
                        );
                        for ((p, target_key), should_retry) in sent_keys.into_iter().zip(mask) {
                            last_not_run.remove(&p);
                            if should_retry {
                                retry = true;
                                if !found.contains(&p)
                                    && actions[p].op == "index"
                                    && let Some(line) =
                                        lines.get(&p).and_then(|l| bulk::line_as_create(l))
                                {
                                    lines.insert(p, line);
                                }
                                unclear.entry(p).or_insert_with(|| Unclear {
                                    target: target_key,
                                    err: err.clone(),
                                });
                            } else {
                                items[p] = Some(call_failed(&actions[p], &err));
                            }
                        }
                    }
                    Settled::Retry => retry = true,
                }
            }
            pending.retain(|p| items[*p].is_none());
            if retry && !pending.is_empty() && !self.wait_change(deadline).await {
                break;
            }
            if !retry && !pending.is_empty() {
                break;
            }
        }
        for p in pending {
            items[p] = Some(timeout_item(
                &actions[p],
                unclear.get(&p),
                last_not_run.remove(&p),
            ));
        }
        let list: Vec<String> = items.into_iter().flatten().collect();
        let body = bulk::merge(took, &list);
        NodeHttpResponse {
            status: 200,
            headers: vec![(
                "content-type".to_owned(),
                "application/json; charset=UTF-8".to_owned(),
            )],
            body: body.into_bytes().into(),
        }
    }

    /// Bulk path used when at least one action targets a split index: runs ingest pipelines once
    /// before routing, generates auto ids with a mark before routing, splits into `(unit, primary)`
    /// groups with bounded concurrency, keeps same-document items ordered, isolates group errors,
    /// and merges answers back in request order.
    #[allow(clippy::too_many_arguments)]
    async fn bulk_split_sharded(
        &self,
        ctx: &HttpRequestContext,
        raw_body: &quorix_http::Bytes,
        text: &str,
        actions: &[bulk::Action],
        denied: Vec<Option<QuorixError>>,
        create_failures: &BTreeMap<String, (u16, String)>,
        deadline: Instant,
    ) -> Response<FullBytesBody> {
        let mut base = node_request(ctx, Self::call_timeout(deadline));
        base.body = Default::default();
        let answer = self
            .bulk_split_sharded_with_base(
                &base,
                ctx.uri.query(),
                &ctx.security_context,
                raw_body,
                text,
                actions,
                denied,
                create_failures,
                deadline,
            )
            .await;
        to_response(answer, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn bulk_split_sharded_with_base(
        &self,
        base: &NodeHttpRequest,
        query: Option<&str>,
        sec: &quorix_common::SecurityContext,
        raw_body: &quorix_http::Bytes,
        text: &str,
        actions: &[bulk::Action],
        denied: Vec<Option<QuorixError>>,
        create_failures: &BTreeMap<String, (u16, String)>,
        deadline: Instant,
    ) -> NodeHttpResponse {
        if let Err(err) = bulk::validate_split_bulk_request(text, actions) {
            let (parts, body) = error_response(&err).into_parts();
            return NodeHttpResponse {
                status: parts.status.as_u16(),
                headers: vec![(
                    "content-type".to_owned(),
                    "application/json; charset=UTF-8".to_owned(),
                )],
                body: body.into_bytes(),
            };
        }
        let query_pipeline = query_value(query, "pipeline").map(str::to_owned);
        let query_routing = query_value(query, "routing").map(percent_decode);
        let query_require_alias = query_value(query, "require_alias") == Some("true");
        let query_takes_id = repeat::query_takes_id(query);
        let query_takes_id_after_pipeline = repeat::query_takes_id_after_pipeline(query);
        let mut base = base.clone();
        base.body = Default::default();
        let mut lines: BTreeMap<usize, String> = BTreeMap::new();
        let mut sources: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut eff_index: Vec<Option<String>> = actions.iter().map(|a| a.index.clone()).collect();
        let mut eff_id: Vec<Option<String>> = vec![None; actions.len()];
        let mut eff_routing: Vec<Option<String>> = vec![None; actions.len()];
        let mut generated_positions: BTreeSet<usize> = BTreeSet::new();
        let mut pipeline_ran_positions: BTreeSet<usize> = BTreeSet::new();
        let mut items: Vec<Option<String>> = actions
            .iter()
            .zip(denied)
            .map(|(action, err)| {
                err.map(|err| {
                    bulk::failed_item(
                        action,
                        err.status_code(),
                        err.error_type(),
                        &err.to_string(),
                    )
                })
            })
            .collect();
        let mut pipeline_jobs: Vec<PipelineJob> = Vec::new();

        {
            let state = self.core.state();
            for (p, action) in actions.iter().enumerate() {
                if items[p].is_some() {
                    continue;
                }
                let line = text.get(action.line.clone()).unwrap_or("");
                eff_id[p] = bulk::action_meta_value(line, action.op, "_id");
                eff_routing[p] = bulk::action_meta_value(line, action.op, "routing")
                    .or_else(|| query_routing.clone());
                if let Some(target) = eff_index[p].as_deref()
                    && let Some((status, err_json)) = create_failures.get(target)
                    && (matches!(action.op, "index" | "create")
                        || bulk::action_is_external_delete(line, action.op))
                {
                    items[p] = Some(bulk::failed_item_raw(
                        action,
                        eff_id[p].as_deref(),
                        *status,
                        err_json,
                    ));
                    continue;
                }
                if !matches!(action.op, "index" | "create") {
                    continue;
                }
                let Some(target) = eff_index[p].as_deref() else {
                    continue;
                };
                let is_split = is_split_target(&state, target);
                let is_missing = write_index_ref(&state, target).is_none();
                if !is_split && !is_missing {
                    continue;
                }
                let line_pipeline = bulk::action_meta_value(line, action.op, "pipeline");
                let override_pipeline = line_pipeline.or_else(|| query_pipeline.clone());
                let pipeline_target = write_index_ref(&state, target)
                    .and_then(Result::ok)
                    .unwrap_or(target);
                let (init, fin) = self
                    .engine
                    .resolve_ingest_pipelines(pipeline_target, override_pipeline.as_deref());
                let has_semantic = state
                    .index_by_name(pipeline_target)
                    .is_some_and(|meta| quorix_index::mapping_has_semantic_fields(&meta.mapping));
                if init.is_some() || fin.is_some() || has_semantic {
                    pipeline_jobs.push((
                        p,
                        target.to_owned(),
                        eff_id[p].clone(),
                        eff_routing[p].clone(),
                        action.line.end..action.range.end,
                        override_pipeline,
                    ));
                }
            }
        }

        if !pipeline_jobs.is_empty() {
            let job_positions: Vec<usize> = pipeline_jobs.iter().map(|(p, ..)| *p).collect();
            let engine = Arc::clone(&self.engine);
            let pipeline_body = raw_body.clone();
            let pipeline_sec = sec.clone();
            let work = tokio::task::spawn_blocking(move || {
                let jobs: Vec<quorix_http::engine::RoutedPipelineJob<'_>> = pipeline_jobs
                    .iter()
                    .map(|(_, idx, id, routing, range, ov)| {
                        let raw_slice = pipeline_body.get(range.clone()).unwrap_or(&[]);
                        let mut end = raw_slice.len();
                        while end > 0 && matches!(raw_slice[end - 1], b'\r' | b'\n') {
                            end -= 1;
                        }
                        quorix_http::engine::RoutedPipelineJob {
                            index: idx.as_str(),
                            id: id.as_deref(),
                            routing: routing.as_deref(),
                            source: &raw_slice[..end],
                            override_pipeline: ov.as_deref(),
                        }
                    })
                    .collect();
                let batch_results = engine.run_ingest_pipeline_batch(&jobs, Some(&pipeline_sec));
                pipeline_jobs
                    .into_iter()
                    .zip(batch_results)
                    .map(|((p, idx, ..), res)| (p, idx, res))
                    .collect::<Vec<_>>()
            });
            let ran = match tokio::time::timeout_at(deadline, work).await {
                Ok(joined) => Ok(joined),
                Err(_) => Err("ingest pipeline did not finish before the request deadline"),
            };
            match ran {
                Err(reason) => {
                    for p in job_positions {
                        if items[p].is_none() {
                            items[p] = Some(bulk::failed_item(
                                &actions[p],
                                408,
                                "timeout_exception",
                                reason,
                            ));
                        }
                    }
                }
                Ok(Ok(results)) => {
                    for (p, orig_idx, res) in results {
                        match res {
                            Ok(Some(out)) => {
                                if out.index != orig_idx {
                                    let state = self.core.state();
                                    if let Err(err) = placement::check_bulk_item_rights(
                                        &state,
                                        sec,
                                        &out.index,
                                        actions[p].op,
                                    ) {
                                        items[p] = Some(bulk::failed_item(
                                            &actions[p],
                                            err.status_code(),
                                            err.error_type(),
                                            &err.to_string(),
                                        ));
                                        continue;
                                    }
                                    drop(state);
                                }
                                if out.dropped {
                                    items[p] = Some(bulk::dropped_item(
                                        &actions[p],
                                        &out.index,
                                        out.id.as_deref().unwrap_or(""),
                                    ));
                                    continue;
                                }
                                let line = text.get(actions[p].line.clone()).unwrap_or("");
                                let item_req_alias =
                                    bulk::action_bool_value(line, actions[p].op, "require_alias")
                                        .unwrap_or(query_require_alias);
                                if item_req_alias
                                    && out.index != orig_idx
                                    && self.core.state().alias(&out.index).is_none()
                                {
                                    let reason = format!(
                                        "no such index [{}] and [require_alias] request flag is [true] and [{}] is not an alias",
                                        out.index, out.index
                                    );
                                    items[p] = Some(bulk::failed_item(
                                        &actions[p],
                                        404,
                                        "index_not_found_exception",
                                        &reason,
                                    ));
                                    continue;
                                }
                                let out_needs_create = {
                                    let state = self.core.state();
                                    !item_req_alias
                                        && write_index_ref(&state, &out.index).is_none()
                                        && !(actions[p].op == "index"
                                            && resolve_template(&state, &out.index)
                                                .is_some_and(|t| t.data_stream.is_some()))
                                };
                                if out_needs_create
                                    && let Some(err_resp) = self
                                        .ensure_index_with_base(&base, &out.index, deadline)
                                        .await
                                {
                                    let status = err_resp.status().as_u16();
                                    let body = err_resp.into_body().into_bytes();
                                    let err_json = error_json_of(&String::from_utf8_lossy(&body));
                                    items[p] = Some(bulk::failed_item_raw(
                                        &actions[p],
                                        out.id.as_deref(),
                                        status,
                                        &err_json,
                                    ));
                                    continue;
                                }
                                eff_index[p] = Some(out.index);
                                eff_id[p] = out.id;
                                eff_routing[p] = out.routing;
                                sources.insert(p, out.source);
                                pipeline_ran_positions.insert(p);
                            }
                            Ok(None) => {}
                            Err(err) => {
                                items[p] = Some(bulk::failed_item(
                                    &actions[p],
                                    err.status_code(),
                                    err.error_type(),
                                    &err.to_string(),
                                ));
                            }
                        }
                    }
                }
                Ok(Err(err)) => {
                    let reason = format!("ingest pipeline task failed: {err}");
                    for p in job_positions {
                        if items[p].is_none() {
                            items[p] = Some(bulk::failed_item(
                                &actions[p],
                                500,
                                "internal_server_error",
                                &reason,
                            ));
                        }
                    }
                }
            }
        }

        // Generate auto ids before routing for split-index actions without one, and rewrite lines
        // modified by either ingest pipelines or auto-id generation.
        {
            let state = self.core.state();
            for (p, action) in actions.iter().enumerate() {
                if items[p].is_some() {
                    continue;
                }
                let line = text.get(action.line.clone()).unwrap_or("");
                let pipeline_ran = pipeline_ran_positions.contains(&p);
                let is_split = eff_index[p]
                    .as_deref()
                    .is_some_and(|name| is_split_target(&state, name));
                let mut generated = false;
                if is_split
                    && matches!(action.op, "index" | "create")
                    && eff_id[p].is_none()
                    && (if pipeline_ran {
                        query_takes_id_after_pipeline
                    } else {
                        query_takes_id
                    })
                    && bulk::split_line_takes_id(line, pipeline_ran)
                {
                    let id = self.ids.next_id().to_string();
                    eff_id[p] = Some(id);
                    generated_positions.insert(p);
                    generated = true;
                }
                if (pipeline_ran || generated)
                    && let Some(rewritten) = bulk::rewrite_action_line(
                        line,
                        action.op,
                        pipeline_ran.then_some(eff_index[p].as_deref()).flatten(),
                        eff_id[p].as_deref(),
                        if pipeline_ran {
                            eff_routing[p].as_deref()
                        } else {
                            None
                        },
                        pipeline_ran,
                    )
                {
                    lines.insert(p, rewritten);
                }
            }
        }

        let mut pending: Vec<usize> = (0..actions.len()).filter(|p| items[*p].is_none()).collect();
        let mut unclear: BTreeMap<usize, Unclear> = BTreeMap::new();
        let mut found: BTreeSet<usize> = BTreeSet::new();
        let mut last_not_run: BTreeMap<usize, String> = BTreeMap::new();
        let mut took = 0u64;
        while !pending.is_empty() && Instant::now() < deadline {
            let state = self.core.state();
            let mut routed: Vec<(usize, Option<ShardKey>, NodeId, bool)> =
                Vec::with_capacity(pending.len());
            let mut waiting = false;
            for &p in &pending {
                let Some(target) = eff_index[p].as_deref() else {
                    routed.push((
                        p,
                        None,
                        self.me().clone(),
                        pipeline_ran_positions.contains(&p),
                    ));
                    continue;
                };
                let meta_opt = write_index_ref(&state, target)
                    .and_then(Result::ok)
                    .and_then(|name| state.index_by_name(name));
                let (key, node) = if let Some(meta) = meta_opt.filter(|m| m.is_split()) {
                    let id = eff_id[p].as_deref().unwrap_or("");
                    let routing = eff_routing[p].as_deref();
                    let check = if matches!(actions[p].op, "index" | "create") {
                        repeat::check_split_write_routing(meta, id, routing)
                    } else {
                        repeat::check_split_read_routing(meta, id, routing)
                    };
                    if let Err(err) = check {
                        items[p] = Some(bulk::failed_item(
                            &actions[p],
                            err.status_code(),
                            err.error_type(),
                            &err.to_string(),
                        ));
                        continue;
                    }
                    let unit = meta.unit_of(id, routing);
                    match write_target_unit(&state, target, unit, |n| is_present(&state, n)) {
                        UnitWriteTarget::Primary {
                            uuid, unit, node, ..
                        } => (Some(ShardKey::new(uuid, unit)), node),
                        UnitWriteTarget::Unassigned { .. } => {
                            waiting = true;
                            continue;
                        }
                        UnitWriteTarget::Missing | UnitWriteTarget::Ambiguous => {
                            (None, self.me().clone())
                        }
                    }
                } else {
                    match write_target(&state, target, |n| is_present(&state, n)) {
                        WriteTarget::Primary { node, index } => {
                            let key = state
                                .index_by_name(&index)
                                .map(|meta| ShardKey::whole(meta.uuid));
                            (key, node)
                        }
                        WriteTarget::Unassigned { .. } => {
                            waiting = true;
                            continue;
                        }
                        WriteTarget::Missing | WriteTarget::Ambiguous => (None, self.me().clone()),
                    }
                };
                if let Some(first) = unclear.get(&p)
                    && !first.same_target(key)
                {
                    items[p] = Some(call_failed(&actions[p], &first.err));
                    continue;
                }
                routed.push((p, key, node, pipeline_ran_positions.contains(&p)));
            }

            let mut first_waves = Vec::new();
            let mut has_more_waves = false;
            for (queue_key, mut waves) in bulk::group_sharded_actions(&routed) {
                if waves.len() > 1 {
                    has_more_waves = true;
                }
                if !waves.is_empty() {
                    first_waves.push((queue_key, waves.swap_remove(0)));
                }
            }
            let mut groups = first_waves.into_iter();
            let mut set = JoinSet::new();
            let mut retry = waiting;

            let spawn_next = |set: &mut JoinSet<_>,
                              lines: &BTreeMap<usize, String>,
                              ((_, node), (pipeline_ran, sent)): (
                bulk::ShardedQueueKey,
                bulk::ShardedBatch,
            )| {
                let mut request = base.clone();
                if pipeline_ran {
                    request.path = strip_query_param(&request.path, "pipeline");
                    request
                        .headers
                        .push((repeat::PIPELINE_DONE_HEADER.to_owned(), "1".to_owned()));
                }
                let gen_indices: Vec<String> = sent
                    .iter()
                    .enumerate()
                    .filter(|(_, (p, _))| generated_positions.contains(p))
                    .map(|(i, _)| i.to_string())
                    .collect();
                if !gen_indices.is_empty() {
                    request.headers.push((
                        repeat::GENERATED_IDS_HEADER.to_owned(),
                        gen_indices.join(","),
                    ));
                }
                request.body = bulk::assemble_with_sources(
                    text,
                    actions,
                    sent.iter().map(|(p, _)| *p),
                    lines,
                    &sources,
                )
                .into();
                request.timeout = Self::call_timeout(deadline);
                let core = Arc::clone(&self.core);
                let is_local = node == core.node_id;
                set.spawn(async move {
                    if is_local {
                        core.wait_primaries_applied(deadline).await;
                    }
                    let result = call_node_http(&core, &node, request).await;
                    (node, sent, result)
                });
            };

            for _ in 0..MAX_BULK_SHARD_CONCURRENCY {
                if let Some(group) = groups.next() {
                    spawn_next(&mut set, &lines, group);
                } else {
                    break;
                }
            }

            let mut drop_done: Vec<usize> = Vec::new();
            while let Some(joined) = set.join_next().await {
                if let Some(next_group) = groups.next() {
                    spawn_next(&mut set, &lines, next_group);
                }
                let Ok((node, sent, result)) = joined else {
                    retry = true;
                    continue;
                };
                let positions: Vec<usize> = sent.iter().map(|(p, _)| *p).collect();
                match settle_group(actions, &positions, result) {
                    Settled::Done { answered, took: t } => {
                        took = took.max(t);
                        let mask = answered.iter().any(|item| maybe_not_run(item)).then(|| {
                            let keys: Vec<(Option<ShardKey>, Option<String>)> = sent
                                .iter()
                                .map(|(p, key)| (*key, eff_id[*p].clone()))
                                .collect();
                            not_run_retry_mask(&positions, &keys, &answered, &unclear)
                        });
                        for (i, (p, mut item)) in
                            positions.iter().copied().zip(answered).enumerate()
                        {
                            if let Some(mask) = &mask {
                                if mask[i] {
                                    last_not_run.insert(p, item);
                                    retry = true;
                                    continue;
                                }
                                if !unclear.contains_key(&p) && maybe_not_run(&item) {
                                    last_not_run.remove(&p);
                                    items[p] = Some(item);
                                    drop_done.push(p);
                                    continue;
                                }
                            }
                            if !last_not_run.is_empty() {
                                last_not_run.remove(&p);
                            }
                            if let Some(first) = unclear.get(&p) {
                                let action_line = lines.get(&p).map_or_else(
                                    || text.get(actions[p].line.clone()).unwrap_or(""),
                                    String::as_str,
                                );
                                if generated_positions.contains(&p)
                                    && let Some(line) = lines.get(&p).cloned()
                                {
                                    let status = bulk::item_status(&item);
                                    let stream = eff_index[p]
                                        .as_deref()
                                        .and_then(|name| stream_index(&state, name));
                                    if status == Some(409) && !found.contains(&p) {
                                        let probe_index = stream
                                            .as_deref()
                                            .or(eff_index[p].as_deref())
                                            .unwrap_or("");
                                        let routing = eff_routing[p]
                                            .clone()
                                            .or_else(|| query_routing.clone());
                                        let expected_source = sources
                                            .get(&p)
                                            .map(Vec::as_slice)
                                            .unwrap_or_else(|| {
                                                text.get(actions[p].line.end..actions[p].range.end)
                                                    .unwrap_or("")
                                                    .as_bytes()
                                            });
                                        if let Some(id) = eff_id[p].as_deref() {
                                            match self
                                                .probe_generated_doc(
                                                    &base,
                                                    &node,
                                                    probe_index,
                                                    id,
                                                    routing.as_deref(),
                                                    expected_source,
                                                    deadline,
                                                )
                                                .await
                                            {
                                                GeneratedProbe::FoundUnmodified {
                                                    seq_no,
                                                    primary_term,
                                                } => {
                                                    if let Some(again) =
                                                        bulk::line_as_index_conditional(
                                                            &line,
                                                            stream.as_deref(),
                                                            seq_no,
                                                            primary_term,
                                                        )
                                                    {
                                                        found.insert(p);
                                                        lines.insert(p, again);
                                                        retry = true;
                                                        continue;
                                                    }
                                                }
                                                GeneratedProbe::Unclear => {
                                                    items[p] = Some(bulk::failed_item(
                                                        &actions[p],
                                                        503,
                                                        "unavailable_shards_exception",
                                                        &time_up_reason(Some(first)),
                                                    ));
                                                    drop_done.push(p);
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if status == Some(409) && found.contains(&p) {
                                        items[p] = Some(bulk::failed_item(
                                            &actions[p],
                                            503,
                                            "unavailable_shards_exception",
                                            &time_up_reason(Some(first)),
                                        ));
                                        drop_done.push(p);
                                        continue;
                                    }
                                    if status == Some(200) {
                                        item = repeat::as_created(&item);
                                    }
                                    if actions[p].op == "create" {
                                        item = item.replacen("\"index\"", "\"create\"", 1);
                                    } else {
                                        item = item.replacen("\"create\"", "\"index\"", 1);
                                    }
                                } else {
                                    let cond =
                                        WriteCondition::from_bulk(actions[p].op, action_line);
                                    if let Some(reason) = unclear_conflict_reason(
                                        actions[p].op,
                                        &cond,
                                        bulk::item_status(&item).unwrap_or(200),
                                        first,
                                    ) {
                                        items[p] = Some(bulk::failed_item(
                                            &actions[p],
                                            503,
                                            "unavailable_shards_exception",
                                            &reason,
                                        ));
                                        drop_done.push(p);
                                        continue;
                                    }
                                }
                            }
                            items[p] = Some(item);
                            drop_done.push(p);
                        }
                    }
                    Settled::Failed(list) => {
                        for (p, item) in positions.iter().zip(list) {
                            last_not_run.remove(p);
                            items[*p] = Some(item);
                            drop_done.push(*p);
                        }
                    }
                    Settled::Unclear(err) => {
                        let mask = bulk::unclear_retry_mask(
                            actions,
                            &eff_id,
                            &pipeline_ran_positions,
                            &sent,
                        );
                        for ((p, target_key), should_retry) in sent.into_iter().zip(mask) {
                            last_not_run.remove(&p);
                            if should_retry {
                                retry = true;
                                if !found.contains(&p)
                                    && generated_positions.contains(&p)
                                    && actions[p].op == "index"
                                    && let Some(line) =
                                        lines.get(&p).and_then(|l| bulk::line_as_create(l))
                                {
                                    lines.insert(p, line);
                                }
                                unclear.entry(p).or_insert_with(|| Unclear {
                                    target: target_key,
                                    err: err.clone(),
                                });
                            } else {
                                items[p] = Some(call_failed(&actions[p], &err));
                                drop_done.push(p);
                            }
                        }
                    }
                    Settled::Retry => retry = true,
                }
            }
            for p in drop_done {
                sources.remove(&p);
                lines.remove(&p);
            }
            pending.retain(|p| items[*p].is_none());
            if retry && !pending.is_empty() && !self.wait_change(deadline).await {
                break;
            }
            if !has_more_waves && !retry && !pending.is_empty() {
                break;
            }
        }
        for p in pending {
            items[p] = Some(timeout_item(
                &actions[p],
                unclear.get(&p),
                last_not_run.remove(&p),
            ));
        }
        let list: Vec<String> = items.into_iter().flatten().collect();
        let body = bulk::merge(took, &list);
        NodeHttpResponse {
            status: 200,
            headers: vec![(
                "content-type".to_owned(),
                "application/json; charset=UTF-8".to_owned(),
            )],
            body: body.into_bytes().into(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn probe_generated_doc(
        &self,
        base: &NodeHttpRequest,
        node: &NodeId,
        index: &str,
        id: &str,
        routing: Option<&str>,
        expected_source: &[u8],
        deadline: Instant,
    ) -> GeneratedProbe {
        let mut req = base.clone();
        req.method = "GET".to_owned();
        req.path = match routing {
            Some(r) => format!(
                "/{}/_doc/{}?realtime=true&routing={}",
                percent_encode(index),
                percent_encode(id),
                percent_encode(r)
            ),
            None => format!(
                "/{}/_doc/{}?realtime=true",
                percent_encode(index),
                percent_encode(id)
            ),
        };
        req.body = Default::default();
        req.headers.retain(|(k, _)| {
            let lower = k.to_ascii_lowercase();
            !matches!(lower.as_str(), "content-type" | "content-length")
                && lower != repeat::GENERATED_ID_HEADER
                && lower != repeat::GENERATED_IDS_HEADER
                && lower != repeat::PIPELINE_DONE_HEADER
        });
        req.timeout = Self::call_timeout(deadline);
        let Ok(answer) = call_node_http(&self.core, node, req).await else {
            return GeneratedProbe::Unclear;
        };
        if answer.status != 200 {
            return GeneratedProbe::Unclear;
        }
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&answer.body) else {
            return GeneratedProbe::Unclear;
        };
        let (Some(seq_no), Some(primary_term), Some(version), Some(found_source)) = (
            v.get("_seq_no").and_then(serde_json::Value::as_i64),
            v.get("_primary_term").and_then(serde_json::Value::as_u64),
            v.get("_version").and_then(serde_json::Value::as_u64),
            v.get("_source"),
        ) else {
            return GeneratedProbe::Unclear;
        };
        let Ok(sent_source) = serde_json::from_slice::<serde_json::Value>(expected_source) else {
            return GeneratedProbe::Unclear;
        };
        if version == 1 && found_source == &sent_source {
            GeneratedProbe::FoundUnmodified {
                seq_no,
                primary_term,
            }
        } else {
            GeneratedProbe::Unclear
        }
    }
}

fn has_shards_field(body: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.as_object().map(|m| m.contains_key("_shards")))
        .unwrap_or(false)
}

enum BulkTarget {
    /// The node, and the index the action goes to when it exists.
    Node(NodeId, Option<IndexUuid>),
    Unassigned,
}

/// The first try of a write that broke off: nobody knows whether it was executed.
struct Unclear {
    /// The index and shard unit it went to. A repeat may only go to the same one.
    target: Option<ShardKey>,
    err: NodeCallError,
}

impl Unclear {
    fn same_target(&self, current: Option<ShardKey>) -> bool {
        self.target == current
    }
}

struct WriteCondition {
    has_if_seq_no: bool,
    is_create: bool,
    is_external_version: bool,
}

impl WriteCondition {
    fn from_query(op: &str, query: Option<&str>) -> Self {
        Self {
            has_if_seq_no: query_value(query, "if_seq_no").is_some(),
            is_create: op == "create" || query_value(query, "op_type") == Some("create"),
            is_external_version: matches!(
                query_value(query, "version_type"),
                Some("external" | "external_gt" | "external_gte")
            ),
        }
    }

    fn from_bulk(op: &str, line: &str) -> Self {
        Self {
            has_if_seq_no: bulk::has_if_seq_no(line),
            is_create: op == "create"
                || bulk::action_meta_value(line, op, "op_type").as_deref() == Some("create"),
            is_external_version: matches!(
                bulk::action_meta_value(line, op, "version_type").as_deref(),
                Some("external" | "external_gt" | "external_gte")
            ),
        }
    }
}

enum GeneratedProbe {
    FoundUnmodified { seq_no: i64, primary_term: u64 },
    Unclear,
}

fn unclear_conflict_reason(
    op: &str,
    cond: &WriteCondition,
    status: u16,
    first: &Unclear,
) -> Option<String> {
    if (status == 409 && (cond.has_if_seq_no || cond.is_create || cond.is_external_version))
        || (op == "delete" && status == 404 && cond.has_if_seq_no)
    {
        return Some(format!(
            "{}; write may have been executed",
            first.err.reason
        ));
    }
    None
}

fn maybe_not_run(item: &str) -> bool {
    (item.contains(NO_LEADER_ERROR_TYPE) || item.contains(NOT_PRIMARY_ERROR_TYPE))
        && item_is_not_run(item)
}

fn not_run_retry_mask(
    positions: &[usize],
    keys: &[(Option<ShardKey>, Option<String>)],
    answered: &[String],
    unclear: &BTreeMap<usize, Unclear>,
) -> Vec<bool> {
    let mut mask = vec![false; positions.len()];
    let mut blocked_docs: BTreeSet<(Option<ShardKey>, &str)> = BTreeSet::new();
    let mut blocked_unknown_shard: BTreeSet<Option<ShardKey>> = BTreeSet::new();
    let mut any_later_ran_shard: BTreeSet<Option<ShardKey>> = BTreeSet::new();
    for i in (0..positions.len()).rev() {
        let p = positions[i];
        let (key, ref doc_id) = keys[i];
        if !unclear.contains_key(&p) && item_is_not_run(&answered[i]) {
            let blocked = match doc_id.as_deref() {
                Some(id) => {
                    blocked_docs.contains(&(key, id)) || blocked_unknown_shard.contains(&key)
                }
                None => any_later_ran_shard.contains(&key),
            };
            if !blocked {
                mask[i] = true;
            }
        } else {
            any_later_ran_shard.insert(key);
            match doc_id.as_deref() {
                Some(id) => {
                    blocked_docs.insert((key, id));
                }
                None => {
                    blocked_unknown_shard.insert(key);
                }
            }
        }
    }
    mask
}

fn timeout_item(
    action: &bulk::Action,
    unclear: Option<&Unclear>,
    last_not_run: Option<String>,
) -> String {
    if unclear.is_some() {
        return bulk::failed_item(
            action,
            503,
            "unavailable_shards_exception",
            &time_up_reason(unclear),
        );
    }
    last_not_run.unwrap_or_else(|| {
        bulk::failed_item(
            action,
            503,
            "unavailable_shards_exception",
            &time_up_reason(None),
        )
    })
}

fn time_up_reason(unclear: Option<&Unclear>) -> String {
    match unclear {
        Some(first) => format!(
            "the primary shard is not available; an earlier try broke off and may have been executed: {}",
            first.err.reason
        ),
        None => "the primary shard is not available".to_owned(),
    }
}

fn write_time_up(target: &str, unclear: Option<&Unclear>) -> Response<FullBytesBody> {
    write_time_up_shard(target, None, unclear)
}

fn write_time_up_shard(
    target: &str,
    shard: Option<u32>,
    unclear: Option<&Unclear>,
) -> Response<FullBytesBody> {
    error_response(&QuorixError::UnavailableShards {
        index: target.to_owned(),
        index_uuid: None,
        shard: shard.map(quorix_common::ShardId::new),
        reason: time_up_reason(unclear),
    })
}

fn dropped_write_response(index: &str, id: &str) -> Response<FullBytesBody> {
    let body = serde_json::json!({
        "_index": index,
        "_id": id,
        "_version": 0,
        "result": "noop",
        "_shards": {"total": 1, "successful": 1, "failed": 0},
        "_seq_no": -1,
        "_primary_term": 0
    });
    to_response(
        NodeHttpResponse {
            status: 200,
            headers: vec![(
                "content-type".to_owned(),
                "application/json; charset=UTF-8".to_owned(),
            )],
            body: serde_json::to_vec(&body).unwrap_or_default().into(),
        },
        None,
    )
}

fn is_doc_read_group(group: &str) -> bool {
    matches!(
        group,
        "get" | "exists" | "get_source" | "exists_source" | "explain" | "termvectors"
    )
}

fn extract_doc_read_key(group: &str, ctx: &HttpRequestContext) -> (String, Option<String>) {
    let mut id = ctx.matched.param("id").map(str::to_owned);
    let mut routing = query_value(ctx.uri.query(), "routing").map(percent_decode);
    if group == "termvectors"
        && (id.is_none() || routing.is_none())
        && let Ok(value) = serde_json::from_slice::<serde_json::Value>(&ctx.body)
    {
        if id.is_none() {
            id = value
                .get("_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
        }
        if routing.is_none() {
            routing = value
                .get("routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
        }
    }
    (id.unwrap_or_default(), routing)
}

fn rewrite_doc_path(
    path_and_query: &str,
    index: &str,
    id: Option<&str>,
    routing: Option<&str>,
    create: bool,
    strip_pipeline: bool,
) -> String {
    let query = path_and_query.split_once('?').map_or("", |(_, q)| q);
    let mut out = format!("/{}", percent_encode(index));
    match id {
        Some(id) => {
            out.push_str(if create { "/_create/" } else { "/_doc/" });
            out.push_str(&percent_encode(id));
        }
        None => out.push_str("/_doc"),
    }
    let mut sep = '?';
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        let key = pair.split('=').next().unwrap_or("");
        if key == "routing" || (strip_pipeline && key == "pipeline") {
            continue;
        }
        out.push(sep);
        out.push_str(pair);
        sep = '&';
    }
    if let Some(routing) = routing {
        out.push(sep);
        out.push_str("routing=");
        out.push_str(&percent_encode(routing));
    }
    out
}

fn strip_query_param(path_and_query: &str, name: &str) -> String {
    let Some((path, query)) = path_and_query.split_once('?') else {
        return path_and_query.to_owned();
    };
    let mut out = path.to_owned();
    let mut sep = '?';
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        if pair.split('=').next() == Some(name) {
            continue;
        }
        out.push(sep);
        out.push_str(pair);
        sep = '&';
    }
    out
}

fn call_failed(action: &bulk::Action, err: &NodeCallError) -> String {
    bulk::failed_item(action, err.status.max(500), &err.error_type, &err.reason)
}

/// The index that a write to the data stream `name` reaches, `None` for any other name.
fn stream_index(state: &ClusterState, name: &str) -> Option<String> {
    state.data_stream(name)?;
    write_index(state, name)?.ok()
}

enum Settled {
    Done {
        answered: Vec<String>,
        took: u64,
    },
    Failed(Vec<String>),
    Retry,
    /// The connection broke: the actions may have been executed.
    Unclear(NodeCallError),
}

fn settle_group(
    actions: &[bulk::Action],
    positions: &[usize],
    result: Result<NodeHttpResponse, NodeCallError>,
) -> Settled {
    let failed = |status: u16, kind: &str, reason: &str| {
        Settled::Failed(
            positions
                .iter()
                .filter_map(|p| actions.get(*p))
                .map(|a| bulk::failed_item(a, status, kind, reason))
                .collect(),
        )
    };
    match result {
        Ok(answer) if is_not_run(&answer) => Settled::Retry,
        Ok(answer) => {
            let text = String::from_utf8_lossy(&answer.body);
            if let Some(parsed) = bulk::parse_answer(&text)
                && parsed.items.len() == positions.len()
            {
                return Settled::Done {
                    answered: parsed.items.iter().map(|s| (*s).to_owned()).collect(),
                    took: parsed.took,
                };
            }
            let (kind, reason) = error_of(&text);
            failed(answer.status.max(400), &kind, &reason)
        }
        Err(err) if !err.may_have_executed => Settled::Retry,
        Err(err) if repeat::is_unclear(&err) => Settled::Unclear(err),
        Err(err) => failed(err.status.max(500), &err.error_type, &err.reason),
    }
}

/// Type and reason of an OpenSearch error body.
fn error_of(text: &str) -> (String, String) {
    let (mut kind, mut reason) = (None, None);
    json_scan::scan_strings(text, |found| match found.path.as_slice() {
        ["error", "type"] if kind.is_none() => kind = Some(found.value.to_owned()),
        ["error", "reason"] if reason.is_none() => reason = Some(found.value.to_owned()),
        _ => {}
    });
    (
        kind.unwrap_or_else(|| "forwarded_request_failed_exception".to_owned()),
        reason.unwrap_or_else(|| "the node did not answer the request".to_owned()),
    )
}

/// Raw JSON string for a bulk item `"error"` object extracted from an error response body.
fn error_json_of(text: &str) -> String {
    if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(text)
        && let Some(err) = value
            .get_mut("error")
            .and_then(serde_json::Value::as_object_mut)
    {
        err.remove("root_cause");
        if let Ok(json) = serde_json::to_string(err) {
            return json;
        }
    }
    let (kind, reason) = error_of(text);
    serde_json::json!({ "type": kind, "reason": reason }).to_string()
}

fn is_present(state: &ClusterState, node: &NodeId) -> bool {
    state.node(node).is_some_and(|n| n.present)
}

fn is_not_run(answer: &NodeHttpResponse) -> bool {
    if answer.status != 503 {
        return false;
    }
    let text = String::from_utf8_lossy(&answer.body);
    let (kind, _) = error_of(&text);
    kind == NO_LEADER_ERROR_TYPE || kind == NOT_PRIMARY_ERROR_TYPE
}

/// `true` when an individual `_bulk` item failed with 503 before anything ran on the shard.
fn item_is_not_run(item: &str) -> bool {
    if bulk::item_status(item) != Some(503) {
        return false;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(item) else {
        return false;
    };
    let Some(kind) = value
        .as_object()
        .and_then(|map| map.values().next())
        .and_then(|entry| entry.pointer("/error/type"))
        .and_then(serde_json::Value::as_str)
    else {
        return false;
    };
    kind == NO_LEADER_ERROR_TYPE || kind == NOT_PRIMARY_ERROR_TYPE
}

/// Requests whose target indices are in the body, which is not read here.
const BODY_TARGETED: [&str; 6] = [
    "msearch",
    "msearch_template",
    "mget",
    "mtermvectors",
    "sql.query",
    "ppl.query",
];

/// The indices that the body of a multi-document or multi-search request names, `None` when it
/// names none or is not readable.
fn body_indices(group: &str, body: &[u8]) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    let mut add = |value: &serde_json::Value| match value {
        serde_json::Value::String(name) => names.push(name.clone()),
        serde_json::Value::Array(list) => {
            names.extend(list.iter().filter_map(|v| v.as_str().map(str::to_owned)));
        }
        _ => {}
    };
    match group {
        "mget" | "mtermvectors" => {
            let doc: serde_json::Value = serde_json::from_slice(body).ok()?;
            for item in doc.get("docs")?.as_array()? {
                add(item.get("_index")?);
            }
        }
        "msearch" | "msearch_template" => {
            let text = std::str::from_utf8(body).ok()?;
            for header in text.lines().step_by(2) {
                if header.trim().is_empty() {
                    continue;
                }
                let header: serde_json::Value = serde_json::from_str(header).ok()?;
                add(header.get("index")?);
            }
        }
        "sql.query" => {
            let doc: serde_json::Value = serde_json::from_slice(body).ok()?;
            let raw = doc.get("query")?.as_str()?;
            let query =
                if let Some(params) = doc.get("parameters").and_then(serde_json::Value::as_array) {
                    quorix_plugins::quorix_sql_ppl::substitute_sql_parameters(raw, params).ok()?
                } else {
                    raw.to_owned()
                };
            let plan = quorix_plugins::quorix_sql_ppl::parse_and_lower(&query).ok()?;
            names = quorix_plugins::quorix_sql_ppl::collect_sql_tables(&plan);
        }
        "ppl.query" => {
            let doc: serde_json::Value = serde_json::from_slice(body).ok()?;
            let query = doc.get("query")?.as_str()?;
            let plan = quorix_plugins::quorix_sql_ppl::parse_and_lower_ppl(query).ok()?;
            names = quorix_plugins::quorix_sql_ppl::collect_ppl_tables(&plan);
        }
        _ => return None,
    }
    names.sort();
    names.dedup();
    (!names.is_empty()).then(|| names.join(","))
}

/// Resolves concrete index names referenced by a `sql.query` or `ppl.query` body (including
/// parameterized SQL, date math, aliases, data streams, wildcards, and exclusions) so a single
/// node holding every shard unit receives the forwarded statement.
fn sql_ppl_target_indices(state: &ClusterState, group: &str, body: &[u8]) -> Option<String> {
    let doc: serde_json::Value = serde_json::from_slice(body).ok()?;
    let raw_query = doc.get("query")?.as_str()?;
    let table_exprs = match group {
        "sql.query" => {
            let query = if let Some(params) =
                doc.get("parameters").and_then(serde_json::Value::as_array)
            {
                quorix_plugins::quorix_sql_ppl::substitute_sql_parameters(raw_query, params).ok()?
            } else {
                raw_query.to_owned()
            };
            let plan = quorix_plugins::quorix_sql_ppl::parse_and_lower(&query).ok()?;
            if matches!(
                plan,
                quorix_plugins::quorix_sql_ppl::LogicalPlan::ShowTables { .. }
                    | quorix_plugins::quorix_sql_ppl::LogicalPlan::DescribeTables { pattern: None }
            ) {
                return None;
            }
            if matches!(
                &plan,
                quorix_plugins::quorix_sql_ppl::LogicalPlan::DescribeTables {
                    pattern: Some(pat),
                    ..
                } if pat.contains('%')
            ) {
                return None;
            }
            quorix_plugins::quorix_sql_ppl::collect_sql_tables(&plan)
        }
        "ppl.query" => {
            let plan = quorix_plugins::quorix_sql_ppl::parse_and_lower_ppl(raw_query).ok()?;
            quorix_plugins::quorix_sql_ppl::collect_ppl_tables(&plan)
        }
        _ => return None,
    };
    let mut resolved_indices: Vec<String> = Vec::new();
    for expr in table_exprs {
        let expanded = quorix_http::resolve_index_date_math(&expr).ok()?;
        let resolved = quorix_index::resolve_targets(
            state,
            Some(&expanded),
            quorix_index::TargetOptions {
                ignore_unavailable: true,
                allow_no_indices: true,
            },
        )
        .ok()?;
        resolved_indices.extend(resolved.indices);
    }
    resolved_indices.sort();
    resolved_indices.dedup();
    (!resolved_indices.is_empty()).then(|| resolved_indices.join(","))
}

fn reindex_sources(body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?;
    let mut names: Vec<String> = Vec::new();
    json_scan::scan_strings(text, |found| {
        if matches!(
            found.path.as_slice(),
            ["source", "index"] | ["source", "index", "[]"]
        ) {
            names.push(found.value.to_owned());
        }
    });
    (!names.is_empty()).then(|| names.join(","))
}

fn reindex_has_remote(body: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .is_some_and(|v| v.get("source").and_then(|s| s.get("remote")).is_some())
}

/// A cursor id in the body of a request that the table sends to a node by its target.
fn body_cursor(group: &str, ctx: &HttpRequestContext) -> Option<IdKind> {
    let kind = match group {
        "search" => IdKind::Pit,
        "sql.query" | "ppl.query" => IdKind::Sql,
        _ => return None,
    };
    let text = std::str::from_utf8(&ctx.body).ok()?;
    request_ids(text, kind)
        .iter()
        .any(|id| split(id).is_some())
        .then_some(kind)
}

fn ids_body(kind: IdKind, ids: &[String]) -> String {
    let key = match kind {
        IdKind::Pit => "pit_id",
        _ => "scroll_id",
    };
    let list: Vec<String> = ids
        .iter()
        .map(|id| format!("\"{}\"", id.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    format!("{{\"{key}\":[{}]}}", list.join(","))
}

/// Merges the answers of nodes that each closed some of the cursors of a request.
fn merge_cursor_answers(
    kind: IdKind,
    answers: &[&NodeHttpResponse],
    some_failed: bool,
) -> Option<NodeHttpResponse> {
    use serde_json::{Value, json};
    let first = answers.first()?;
    let parsed: Vec<Value> = answers
        .iter()
        .filter_map(|a| serde_json::from_slice(&a.body).ok())
        .collect();
    let body = match kind {
        IdKind::Scroll => {
            let freed: u64 = parsed.iter().filter_map(|v| v["num_freed"].as_u64()).sum();
            let all = !some_failed
                && parsed
                    .iter()
                    .all(|v| v["succeeded"].as_bool().unwrap_or(false));
            json!({"succeeded": all, "num_freed": freed})
        }
        IdKind::Pit => {
            let pits: Vec<Value> = parsed
                .iter()
                .filter_map(|v| v["pits"].as_array().cloned())
                .flatten()
                .collect();
            json!({"pits": pits})
        }
        _ => return None,
    };
    let status = answers
        .iter()
        .map(|a| a.status)
        .find(|s| !(200..300).contains(s))
        .unwrap_or(200);
    Some(NodeHttpResponse {
        status,
        headers: first.headers.clone(),
        body: serde_json::to_vec(&body).ok()?.into(),
    })
}

/// Frees, while the node runs, the search contexts whose fetch step never came.
fn sweep_search_steps(engine: &Arc<quorix_http::SingleNodeEngine>) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let engine = Arc::downgrade(engine);
    runtime.spawn(async move {
        loop {
            tokio::time::sleep(SWEEP_INTERVAL).await;
            let Some(engine) = engine.upgrade() else {
                break;
            };
            engine.sweep_search_steps();
        }
    });
}

impl HttpHandler for ForwardingHandler {
    fn bind_http_security(&self, state: Arc<quorix_http::security_gate::HttpSecurityState>) {
        quorix_http::security_gate::set_http_security_state(&self.engine, Arc::clone(&state));
        self.inner.bind_http_security(state);
    }

    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        Box::pin(self.route(ctx))
    }
}

fn classify_ensure_index_error(status: u16, body: &str) -> (bool, bool) {
    if status != 400 {
        return (false, false);
    }
    let is_alias = body.contains("already exists as alias");
    let exists = body.contains("resource_already_exists") || is_alias;
    (exists, is_alias)
}

const ACK_GROUPS: &[&str] = &[
    "indices.create",
    "indices.delete",
    "indices.put_mapping",
    "indices.put_settings",
    "indices.close",
    "indices.open",
    "indices.split",
    "indices.shrink",
    "indices.clone",
    "indices.convert_shards",
    "indices.update_aliases",
    "indices.put_alias",
    "indices.delete_alias",
    "indices.put_index_template",
    "indices.delete_index_template",
    "indices.put_template",
    "indices.delete_template",
    "indices.create_data_stream",
    "indices.delete_data_stream",
    "indices.rollover",
    "cluster.put_settings",
    "cluster.put_component_template",
    "cluster.delete_component_template",
    "cluster.reroute",
    "cluster.post_voting_config_exclusions",
    "cluster.delete_voting_config_exclusions",
    "cluster.put_decommission_awareness",
    "cluster.delete_decommission_awareness",
    "cluster.put_weighted_routing",
    "cluster.delete_weighted_routing",
    "ingest.put_pipeline",
    "ingest.delete_pipeline",
    "search_pipeline.put",
    "search_pipeline.delete",
    "put_script",
    "delete_script",
    "snapshot.create_repository",
    "snapshot.delete_repository",
    "snapshot.delete",
    "snapshot.clone",
    "replication.create_replication_rule",
    "replication.delete_replication_rule",
    "replication.start",
    "replication.pause",
    "replication.resume",
    "replication.stop",
    "replication.update_settings",
    "wlm.create_query_group",
    "wlm.update_query_group",
    "wlm.delete_query_group",
    "sql.settings",
    "ppl.settings",
];

fn is_security_ack_group(group: &str, method: &str) -> bool {
    !matches!(method, "GET" | "HEAD")
        && group.starts_with("security.")
        && !matches!(
            group,
            "security.cache"
                | "security.validate"
                | "security.authtoken"
                | "security.generate_obo_token"
                | "security.who_am_i"
                | "security.who_am_i_protected"
                | "security.reload_http_certificates"
                | "security.reload_transport_certificates"
                | "security.health"
                | "security.post_dashboards_info"
                | "security.tenant_info"
                | "security.authinfo"
                | "security.config_upgrade_check"
        )
}

fn should_wait_ack(group: &str, method: &str) -> bool {
    !matches!(method, "GET" | "HEAD")
        && (ACK_GROUPS.contains(&group) || is_security_ack_group(group, method))
}

fn add_deadline(base: Instant, extra: Duration) -> Instant {
    base.checked_add(extra)
        .unwrap_or_else(|| base + Duration::from_secs(86_400))
}

fn timeout_query(path_and_query: &str) -> Option<String> {
    let (_, query) = path_and_query.split_once('?')?;
    let kept: Vec<&str> = query
        .split('&')
        .filter(|pair| {
            let key = pair.split_once('=').map_or(*pair, |(k, _)| k);
            matches!(
                key,
                "timeout" | "cluster_manager_timeout" | "master_timeout"
            )
        })
        .collect();
    (!kept.is_empty()).then(|| kept.join("&"))
}

fn ack_timeout_checked(
    query: Option<&str>,
    default: Duration,
) -> quorix_common::QuorixResult<Duration> {
    match query_value(query, "timeout") {
        Some(raw) if !raw.is_empty() => {
            let decoded = percent_decode(raw);
            // OpenSearch treats negative values (such as `-1`) as zero remaining ack wait in
            // `ClusterManagerService.AckCountDownListener.onCommit`.
            Ok(quorix_http::search_dsl::parse_timeout(&decoded)?.unwrap_or(Duration::ZERO))
        }
        _ => Ok(default),
    }
}

fn is_acknowledged_true(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|v| v.get("acknowledged").and_then(serde_json::Value::as_bool))
        == Some(true)
}

fn set_acknowledged_false(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut val: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let obj = val.as_object_mut()?;
    if obj.get("acknowledged").and_then(serde_json::Value::as_bool) != Some(true) {
        return None;
    }
    obj.insert("acknowledged".to_owned(), serde_json::Value::Bool(false));
    if obj
        .get("shards_acknowledged")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        obj.insert(
            "shards_acknowledged".to_owned(),
            serde_json::Value::Bool(false),
        );
    }
    serde_json::to_vec(&val).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ack_groups_have_no_duplicates_and_cover_acknowledged_settings() {
        let mut seen = std::collections::BTreeSet::new();
        for group in ACK_GROUPS {
            assert!(seen.insert(*group), "duplicate ACK_GROUPS entry: {group}");
        }
        for (group, method) in [
            ("sql.settings", "PUT"),
            ("ppl.settings", "PUT"),
            ("indices.rollover", "POST"),
            ("replication.create_replication_rule", "PUT"),
            ("wlm.create_query_group", "POST"),
        ] {
            assert!(
                should_wait_ack(group, method),
                "{method} {group} must wait for ack"
            );
        }
        assert!(is_acknowledged_true(br#"{"acknowledged":true}"#));
        assert!(!is_acknowledged_true(br#"{"acknowledged":false}"#));
        assert!(!is_acknowledged_true(br#"{}"#));
    }

    #[test]
    fn the_indices_of_a_multi_request_come_from_its_body() {
        let mget = br#"{"docs":[{"_index":"b","_id":"1"},{"_index":"a","_id":"2"},{"_index":"b","_id":"3"}]}"#;
        assert_eq!(body_indices("mget", mget).as_deref(), Some("a,b"));
        let msearch = b"{\"index\":\"s1\"}\n{\"query\":{}}\n{\"index\":[\"s2\",\"s3\"]}\n{}\n";
        assert_eq!(
            body_indices("msearch", msearch).as_deref(),
            Some("s1,s2,s3")
        );
        // A request without an index in every part leaves the choice to the engine.
        assert_eq!(body_indices("mget", br#"{"docs":[{"_id":"1"}]}"#), None);
        assert_eq!(body_indices("mget", br#"{"ids":["1"]}"#), None);
        assert_eq!(body_indices("sql.query", b"{}"), None);
        assert_eq!(
            body_indices(
                "sql.query",
                br#"{"query":"SELECT a.id FROM t_b a JOIN t_a b ON a.id = b.id"}"#
            )
            .as_deref(),
            Some("t_a,t_b")
        );
        assert_eq!(
            body_indices("ppl.query", br#"{"query":"source=orders | stats count()"}"#).as_deref(),
            Some("orders")
        );
    }

    #[test]
    fn reindex_sources_come_from_the_body() {
        let one = br#"{"source":{"index":"a"},"dest":{"index":"b"}}"#;
        assert_eq!(reindex_sources(one).as_deref(), Some("a"));
        let many = br#"{"source":{"index":["a","b"]},"dest":{"index":"c"}}"#;
        assert_eq!(reindex_sources(many).as_deref(), Some("a,b"));
        assert_eq!(reindex_sources(b"{}"), None);
    }

    #[test]
    fn answers_that_found_no_leader_are_retried_and_others_are_not() {
        let answer = |status, body: &str| NodeHttpResponse {
            status,
            headers: Vec::new(),
            body: body.to_owned().into_bytes().into(),
        };
        assert!(is_not_run(&answer(
            503,
            r#"{"error":{"type":"cluster_manager_not_discovered_exception"}}"#
        )));
        assert!(is_not_run(&answer(
            503,
            r#"{"error":{"type":"illegal_index_shard_state_exception","reason":"x"}}"#
        )));
        // The words of the reason do not matter, only the type does.
        assert!(!is_not_run(&answer(
            503,
            r#"{"error":{"type":"timeout_exception","reason":"no leader, not the cluster manager"}}"#
        )));
        assert!(!is_not_run(&answer(503, "no leader")));
        assert!(!is_not_run(&answer(
            500,
            r#"{"error":{"type":"cluster_manager_not_discovered_exception"}}"#
        )));
    }

    #[test]
    fn a_failed_group_gives_one_item_per_action() {
        let actions = bulk::parse_actions(
            "{\"index\":{\"_index\":\"a\"}}\n{}\n{\"delete\":{\"_index\":\"a\",\"_id\":\"1\"}}\n",
            None,
        )
        .expect("actions");
        let err = NodeCallError::new(400, "illegal_argument_exception", "too large", true);
        match settle_group(&actions, &[0, 1], Err(err)) {
            Settled::Failed(list) => assert_eq!(list.len(), 2),
            _ => panic!("expected failed items"),
        }
        let disconnected = NodeCallError::new(500, "node_disconnected_exception", "gone", true);
        assert!(matches!(
            settle_group(&actions, &[0, 1], Err(disconnected)),
            Settled::Unclear(_)
        ));
        let unreachable = NodeCallError::new(503, "node_not_connected_exception", "down", false);
        assert!(matches!(
            settle_group(&actions, &[0], Err(unreachable)),
            Settled::Retry
        ));
    }

    #[test]
    fn scroll_answers_merge_to_one() {
        let one = NodeHttpResponse {
            status: 200,
            headers: Vec::new(),
            body: br#"{"succeeded":true,"num_freed":2}"#.to_vec().into(),
        };
        let two = NodeHttpResponse {
            status: 200,
            headers: Vec::new(),
            body: br#"{"succeeded":true,"num_freed":3}"#.to_vec().into(),
        };
        let merged = merge_cursor_answers(IdKind::Scroll, &[&one, &two], false).expect("merged");
        let value: serde_json::Value = serde_json::from_slice(&merged.body).expect("json");
        assert_eq!(value["num_freed"], 5);
        assert_eq!(value["succeeded"], true);
    }

    #[test]
    fn unclear_repeat_requires_same_index_and_shard_unit() {
        let u1 = IndexUuid::from_bytes([1; 16]);
        let u2 = IndexUuid::from_bytes([2; 16]);
        let first = Unclear {
            target: Some(ShardKey::new(u1, 0)),
            err: NodeCallError::cut("gone"),
        };
        assert!(first.same_target(Some(ShardKey::new(u1, 0))));
        assert!(!first.same_target(Some(ShardKey::new(u1, 1))));
        assert!(!first.same_target(Some(ShardKey::new(u2, 0))));
        assert!(!first.same_target(None));
    }

    #[test]
    fn doc_read_group_matches_single_document_reads_only() {
        for group in [
            "get",
            "exists",
            "get_source",
            "exists_source",
            "explain",
            "termvectors",
        ] {
            assert!(is_doc_read_group(group), "{group}");
        }
        for group in ["search", "mget", "scroll", "index", "bulk"] {
            assert!(!is_doc_read_group(group), "{group}");
        }
    }

    #[test]
    fn ensure_index_treats_alias_and_existing_400_as_waitable() {
        assert_eq!(
            classify_ensure_index_error(
                400,
                r#"{"error":{"type":"invalid_index_name_exception","reason":"Invalid index name [ar1], already exists as alias"}}"#
            ),
            (true, true)
        );
        assert_eq!(
            classify_ensure_index_error(
                400,
                r#"{"error":{"type":"resource_already_exists_exception","reason":"index [x] already exists"}}"#
            ),
            (true, false)
        );
        assert_eq!(
            classify_ensure_index_error(403, "already exists as alias"),
            (false, false)
        );
    }

    #[test]
    fn not_run_retry_mask_preserves_order_for_same_document() {
        let k0 = Some(ShardKey::whole(IndexUuid::from_bytes([1; 16])));
        let k1 = Some(ShardKey::whole(IndexUuid::from_bytes([2; 16])));
        let not_run = r#"{"index":{"_index":"a","_id":"1","status":503,"error":{"type":"cluster_manager_not_discovered_exception","reason":"no leader"}}}"#.to_owned();
        let ok = r#"{"index":{"_index":"a","_id":"1","status":201,"result":"created"}}"#.to_owned();
        let keys = [
            (k0, Some("1".to_owned())),
            (k0, Some("1".to_owned())),
            (k1, Some("2".to_owned())),
            (k0, Some("1".to_owned())),
        ];
        // Item 0 (not_run) precedes executed item 1 on the same doc: item 0 must NOT retry.
        // Item 2 (other index, not_run) and item 3 (after item 1, not_run) may retry.
        let mask = not_run_retry_mask(
            &[0, 1, 2, 3],
            &keys,
            &[
                not_run.clone(),
                ok.clone(),
                not_run.clone(),
                not_run.clone(),
            ],
            &BTreeMap::new(),
        );
        assert_eq!(mask, vec![false, false, true, true]);

        // Both not_run on the same doc: both may retry in order.
        let both_not_run = not_run_retry_mask(
            &[0, 1],
            &[(k0, Some("1".to_owned())), (k0, Some("1".to_owned()))],
            &[not_run.clone(), not_run.clone()],
            &BTreeMap::new(),
        );
        assert_eq!(both_not_run, vec![true, true]);

        // Earlier not_run before an already-unclear item on the same doc must NOT retry.
        let mut unclear = BTreeMap::new();
        unclear.insert(
            1,
            Unclear {
                target: k0,
                err: NodeCallError::cut("lost"),
            },
        );
        let before_unclear = not_run_retry_mask(
            &[0, 1],
            &[(k0, Some("1".to_owned())), (k0, Some("1".to_owned()))],
            &[not_run, ok],
            &unclear,
        );
        assert_eq!(before_unclear, vec![false, false]);
    }

    #[test]
    fn timeout_item_prefers_unclear_over_last_not_run() {
        let actions = bulk::parse_actions(
            "{\"index\":{\"_index\":\"a\",\"_id\":\"1\"}}\n{\"x\":1}\n",
            None,
        )
        .expect("actions");
        let first = Unclear {
            target: Some(ShardKey::whole(IndexUuid::from_bytes([1; 16]))),
            err: NodeCallError::cut("answer lost"),
        };
        let stale_not_run = r#"{"index":{"_index":"a","_id":"1","status":503,"error":{"type":"cluster_manager_not_discovered_exception","reason":"not run"}}}"#.to_owned();
        let item = timeout_item(&actions[0], Some(&first), Some(stale_not_run));
        assert!(
            item.contains("may have been executed"),
            "unclear must win over stale not_run: {item}"
        );
    }
}
