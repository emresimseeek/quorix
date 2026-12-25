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
mod repeat;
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
    NOT_PRIMARY_ERROR_TYPE, NodeId, OsRng, QuorixError, SystemClock,
};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::remote_search::{PEER_HEADER, STEP_HEADER};
use quorix_http::{FullBytesBody, HttpHandler, HttpRequestContext, Response, error_response};
use quorix_index::{FlakeIdGenerator, resolve_template};
use quorix_transport::NodeCallError;
use tokio::task::JoinSet;
use tokio::time::Instant;

use self::cursor_ids::{IdKind, request_ids, split, strip_request, task_node};
use self::http_parts::{
    node_request, parse_duration, percent_encode, prefix_local, query_value, replace_parameter,
    replace_path_id, to_response,
};
use self::placement::{
    WriteTarget, broadcast_plan_for_state, copies_of, copy_holders, read_node, write_index,
    write_target,
};
use self::table::{Plan, RequestView, answer_cursor, decide};
use super::core::ClusterCore;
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
/// What the choice of a node came to.
enum Choice {
    Node(NodeId),
    Wait,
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
            return self.inner.handle(ctx).await;
        }
        // Only a node may ask for a step of a search.
        ctx.headers.remove(STEP_HEADER);
        ctx.headers.remove(PEER_HEADER);
        let group = ctx.matched.route.operation_group;
        if group == "info" {
            return self.info(ctx).await;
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
            Plan::Leader => self.to_leader(ctx, query.as_deref()).await,
            Plan::Primary { target } => self.to_primary(ctx, &target).await,
            Plan::Bulk => self.bulk(ctx).await,
            Plan::FanOut { indices } => self.fan_out(ctx, indices).await,
            Plan::Read { indices, .. } => self.read(ctx, indices, answers).await,
            Plan::Cursor { kind } => self.cursor(ctx, kind).await,
            Plan::Task => self.task(ctx).await,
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
        mut choose: impl FnMut(&ClusterState, &[NodeId]) -> Choice,
    ) -> Outcome {
        let mut tried: Vec<NodeId> = Vec::new();
        loop {
            let state = self.core.state();
            let node = match choose(&state, &tried) {
                Choice::Node(node) => node,
                Choice::Wait => {
                    tried.clear();
                    if !self.wait_change(deadline).await {
                        return Outcome::Failed(Self::unavailable(
                            "no node can run the request now; the cluster has no node for it",
                        ));
                    }
                    continue;
                }
            };
            if node == *self.me() {
                if !read {
                    self.core.wait_primaries_applied(deadline).await;
                }
                return Outcome::Local;
            }
            let mut call = request.clone();
            call.timeout = Self::call_timeout(deadline);
            match call_node_http(&self.core, &node, call).await {
                Ok(answer) if is_not_run(&answer) => {
                    if !self.wait_change(deadline).await {
                        return Outcome::Remote(node, answer);
                    }
                }
                Ok(answer) => return Outcome::Remote(node, answer),
                Err(err) if read => {
                    tried.push(node);
                    if Instant::now() >= deadline {
                        return Outcome::Failed(error_response(&call_error(&err)));
                    }
                }
                Err(err) if !err.may_have_executed => {
                    if !self.wait_change(deadline).await {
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
        let deadline = Self::deadline(
            query,
            &["cluster_manager_timeout", "master_timeout"],
            self.core.settings.manager_timeout,
        );
        let request = node_request(&ctx, Self::call_timeout(deadline));
        let core = Arc::clone(&self.core);
        let outcome = self
            .dispatch(&request, deadline, false, move |_, _| {
                match core.leader_id() {
                    Some(leader) => Choice::Node(leader),
                    None => Choice::Wait,
                }
            })
            .await;
        self.finish(ctx, outcome, None).await
    }

    async fn to_primary(&self, ctx: HttpRequestContext, target: &str) -> Response<FullBytesBody> {
        let query = ctx.uri.query().map(str::to_owned);
        let deadline = Self::deadline(query.as_deref(), &["timeout"], WRITE_TIMEOUT);
        let require_alias =
            query_value(query.as_deref(), "require_alias").is_some_and(|v| v == "true");
        if matches!(ctx.matched.route.operation_group, "index" | "create")
            && !require_alias
            && let Some(response) = self.ensure_index(&ctx, target, deadline).await
        {
            return response;
        }
        let plain = node_request(&ctx, Self::call_timeout(deadline));
        let mut request = plain.clone();
        let has_id = ctx.matched.param("id").is_some();
        let mut repeats = match ctx.matched.route.operation_group {
            "update" => has_id && repeat::update_repeats(&ctx.body),
            _ => has_id,
        };
        let mut new_id: Option<String> = None;
        if !has_id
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
        loop {
            let state = self.core.state();
            let (node, index) = match write_target(&state, target, |n| is_present(&state, n)) {
                WriteTarget::Primary { node, index } => {
                    let uuid = state.index_by_name(&index).map(|meta| meta.uuid);
                    (node, uuid)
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
                && first.index != index
            {
                // The name leads to another index now; the document may be in the old one.
                return error_response(&call_error(&first.err));
            }
            if node == *self.me() && unclear.is_none() {
                self.core.wait_primaries_applied(deadline).await;
                return self.run_local(ctx, None).await;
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
                    if unclear.is_some()
                        && let Some(id) = &new_id
                    {
                        if answer.status == 409 && !found {
                            // The first try had arrived. Writing the document again makes sure
                            // that every copy has it before the client hears so.
                            found = true;
                            let stream = stream_index(&state, target);
                            if let Some(path) =
                                repeat::path_with_id(&plain.path, id, false, stream.as_deref())
                            {
                                request.path = path;
                                continue;
                            }
                        }
                        if found && answer.status == 200 {
                            answer.status = 201;
                            let text = String::from_utf8_lossy(&answer.body);
                            answer.body = repeat::as_created(&text).into_bytes().into();
                        }
                    }
                    return to_response(answer, None);
                }
                Err(err) if repeat::is_unclear(&err) && repeats => {
                    let first = unclear.get_or_insert(Unclear { index, err });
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
        if name.contains(['*', ',', '/', ' ', '?', '#']) {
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
        let path = if data_stream {
            format!("/_data_stream/{}", percent_encode(name))
        } else {
            format!("/{}", percent_encode(name))
        };
        let mut request = base.clone();
        request.timeout = Self::call_timeout(deadline);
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
            .dispatch(&request, deadline, false, move |_, _| {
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
        let exists = answer.status == 400
            && String::from_utf8_lossy(&answer.body).contains("resource_already_exists");
        if !(200..300).contains(&answer.status) && !exists {
            return Some(to_response(answer, None));
        }
        // The write is routed by this node's state; wait until it shows the index.
        while write_index(&self.core.state(), name).is_none() {
            if !self.wait_change(deadline).await {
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
        if quorix_http::remote_clusters::has_remote_target(indices.as_deref()) {
            if group == "create_pit" {
                return self.run_local(ctx, None).await;
            }
            if matches!(group, "search" | "count" | "field_caps") {
                return self.read_with_remotes(ctx, indices).await;
            }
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
            let source_expr = match kind {
                quorix_http::by_query::Kind::Reindex => reindex_sources(&ctx.body),
                _ => indices.clone(),
            };
            let dest_name = (kind == quorix_http::by_query::Kind::Reindex)
                .then(|| reindex_dest(&ctx.body))
                .flatten();
            let needs_cluster = {
                let state = self.core.state();
                let copies = copies_of(&state, source_expr.as_deref());
                if copies.is_empty() {
                    false
                } else {
                    let src_node = read_node(
                        self.me(),
                        &copies,
                        &state.data_order,
                        0,
                        |n| is_present(&state, n),
                        &[],
                    );
                    match (src_node, dest_name.as_deref()) {
                        (None, _) => true,
                        (Some(src), Some(dest)) => !matches!(
                            write_target(&state, dest, |n| is_present(&state, n)),
                            WriteTarget::Primary { node, .. } if node == src
                        ),
                        (Some(_), None) => false,
                    }
                }
            };
            if needs_cluster {
                return self.by_query_across(&mut ctx, kind).await;
            }
        }
        if cursor.is_none()
            && let Some(response) = self.read_split(&mut ctx, indices.as_deref()).await
        {
            return response;
        }
        let expr = match indices {
            Some(expr) => Some(expr),
            None if group == "reindex" => match reindex_sources(&ctx.body) {
                Some(expr) => Some(expr),
                None => return self.run_local(ctx, cursor).await,
            },
            None if BODY_TARGETED.contains(&group) => match body_indices(group, &ctx.body) {
                Some(expr) => Some(expr),
                None => return self.run_local(ctx, cursor).await,
            },
            None => None,
        };
        let deadline = Instant::now() + READ_WAIT;
        let request = node_request(&ctx, Self::call_timeout(deadline));
        let me = self.me().clone();
        let core = Arc::clone(&self.core);
        let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let outcome = self
            .dispatch(&request, deadline, true, move |state, tried| {
                let copies = copies_of(state, expr.as_deref());
                if copies.is_empty() {
                    return Choice::Node(me.clone());
                }
                // A node that has not caught up with the cluster yet, or that was cut off from
                // it, may hold an old copy that its old state still calls in sync; others go
                // first.
                let mut skip = tried.to_vec();
                if !core.is_caught_up() || check_lease(&core, lease).is_err() {
                    skip.push(me.clone());
                }
                let node = read_node(
                    &me,
                    &copies,
                    &state.data_order,
                    rotate,
                    |n| is_present(state, n),
                    &skip,
                );
                // No node holds every named index: this node's engine decides what to do.
                Choice::Node(node.unwrap_or_else(|| me.clone()))
            })
            .await;
        self.finish(ctx, outcome, cursor).await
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
            "indices.refresh" | "indices.flush" | "indices.forcemerge" | "indices.clear_cache"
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
        let copies = copies_of(&state, indices.as_deref());
        let holders = copy_holders(&copies, &all, |n| is_present(&state, n));
        let me = self.me().clone();
        if holders.iter().all(|n| *n == me) {
            return self.run_local(ctx, None).await;
        }
        let request = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut calls = JoinSet::new();
        for node in holders.iter().filter(|n| **n != me) {
            let core = Arc::clone(&self.core);
            let node = node.clone();
            let request = request.clone();
            calls.spawn(async move { call_node_http(&core, &node, request).await });
        }
        let mut answers: Vec<NodeHttpResponse> = Vec::new();
        let mut local_answer: Option<Response<FullBytesBody>> = None;
        if holders.contains(&me) {
            local_answer = Some(self.inner.handle(ctx).await);
        }
        let mut last_error: Option<NodeCallError> = None;
        while let Some(joined) = calls.join_next().await {
            match joined {
                Ok(Ok(answer)) => answers.push(answer),
                Ok(Err(err)) => last_error = Some(err),
                Err(_) => {}
            }
        }
        let mut bodies: Vec<Vec<u8>> = Vec::new();
        let mut template: Option<Response<FullBytesBody>> = None;
        if let Some(local) = local_answer {
            let (parts, body) = local.into_parts();
            bodies.push(body.into_bytes().to_vec());
            template = Some(Response::from_parts(parts, FullBytesBody::empty()));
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
        match fanout::merge_shards(&refs) {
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

    async fn bulk(&self, ctx: HttpRequestContext) -> Response<FullBytesBody> {
        let query = ctx.uri.query().map(str::to_owned);
        let deadline = Self::deadline(query.as_deref(), &["timeout"], WRITE_TIMEOUT);
        let body = ctx.body.clone();
        let Ok(text) = std::str::from_utf8(&body) else {
            return self.run_local(ctx, None).await;
        };
        let path_index = ctx.matched.param("index").map(str::to_owned);
        let Some(actions) = bulk::parse_actions(text, path_index.as_deref()) else {
            return self.run_local(ctx, None).await;
        };
        if actions.is_empty() {
            return self.run_local(ctx, None).await;
        }
        let url_require_alias =
            query_value(query.as_deref(), "require_alias").is_some_and(|v| v == "true");
        let mut creates: BTreeMap<&str, bool> = BTreeMap::new();
        for action in &actions {
            if matches!(action.op, "index" | "create")
                && let Some(name) = action.index.as_deref()
            {
                let req_alias = action.require_alias.unwrap_or(url_require_alias);
                creates
                    .entry(name)
                    .and_modify(|v| *v |= req_alias)
                    .or_insert(req_alias);
            }
        }
        if !creates.is_empty() {
            let state = self.core.state();
            let base = node_request(&ctx, Self::call_timeout(deadline));
            let mut policy = None;
            for (name, req_alias) in creates {
                if req_alias
                    || write_index(&state, name).is_some()
                    || name.is_empty()
                    || name.starts_with(['_', '-', '+'])
                    || name.contains(['*', ',', '/', ' ', '?', '#'])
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
                    return response;
                }
            }
        }
        {
            let state = self.core.state();
            let all_here = actions.iter().all(
                |a| matches!(self.bulk_target(&state, a), BulkTarget::Node(n, _) if n == *self.me()),
            );
            if all_here {
                self.core.wait_primaries_applied(deadline).await;
                return self.run_local(ctx, None).await;
            }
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
        let base = node_request(ctx, Self::call_timeout(deadline));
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
        let mut lines = self.lines_with_ids(query, text, actions);
        let mut pending: Vec<usize> = (0..actions.len()).collect();
        let mut items: Vec<Option<String>> = vec![None; actions.len()];
        // Actions whose first try broke off, and those whose document was found later.
        let mut unclear: BTreeMap<usize, Unclear> = BTreeMap::new();
        let mut found: BTreeSet<usize> = BTreeSet::new();
        let mut took = 0u64;
        while !pending.is_empty() && Instant::now() < deadline {
            let state = self.core.state();
            let mut groups: BTreeMap<NodeId, Vec<(usize, Option<IndexUuid>)>> = BTreeMap::new();
            let mut waiting = false;
            for &p in &pending {
                match self.bulk_target(&state, &actions[p]) {
                    BulkTarget::Node(node, index) => match unclear.get(&p) {
                        // The name leads to another index now; the document may be in the old one.
                        Some(first) if first.index != index => {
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
                let core = Arc::clone(&self.core);
                set.spawn(async move {
                    let result = call_node_http(&core, &node, request).await;
                    (sent, result)
                });
            }
            let mut retry = waiting;
            while let Some(joined) = set.join_next().await {
                let Ok((sent, result)) = joined else {
                    retry = true;
                    continue;
                };
                let positions: Vec<usize> = sent.iter().map(|(p, _)| *p).collect();
                match settle_group(actions, &positions, result) {
                    Settled::Done { answered, took: t } => {
                        took = took.max(t);
                        for (p, mut item) in positions.iter().copied().zip(answered) {
                            if let Some(first) = unclear.get(&p) {
                                let status = bulk::item_status(&item);
                                let action_line = lines.get(&p).map_or_else(
                                    || text.get(actions[p].line.clone()).unwrap_or(""),
                                    String::as_str,
                                );
                                if let Some(sent_seq) = bulk::if_seq_no_of(action_line)
                                    && (status == Some(409)
                                        || (actions[p].op == "delete" && status == Some(404)))
                                    && bulk::conflict_may_be_own_write(sent_seq, &item)
                                {
                                    items[p] = Some(bulk::failed_item(
                                        &actions[p],
                                        503,
                                        "unavailable_shards_exception",
                                        &format!(
                                            "{}; write may have been executed",
                                            first.err.reason
                                        ),
                                    ));
                                    continue;
                                }
                                if let Some(line) = lines.get(&p) {
                                    let stream = actions[p]
                                        .index
                                        .as_deref()
                                        .and_then(|name| stream_index(&state, name));
                                    if status == Some(409)
                                        && !found.contains(&p)
                                        && let Some(again) =
                                            bulk::line_as_index(line, stream.as_deref())
                                    {
                                        // The first try had arrived. Writing the document again makes
                                        // sure that every copy has it before the client hears so.
                                        found.insert(p);
                                        lines.insert(p, again);
                                        retry = true;
                                        continue;
                                    }
                                    if status == Some(200) {
                                        item = repeat::as_created(&item);
                                    }
                                    if found.contains(&p) {
                                        item = item.replacen("\"index\"", "\"create\"", 1);
                                    }
                                }
                            }
                            items[p] = Some(item);
                        }
                    }
                    Settled::Failed(list) => {
                        for (p, item) in positions.iter().zip(list) {
                            items[*p] = Some(item);
                        }
                    }
                    Settled::Unclear(err) => {
                        for (p, index) in sent {
                            let action = &actions[p];
                            let has_id =
                                action.id == bulk::ActionId::Given || lines.contains_key(&p);
                            if action.repeats && has_id {
                                retry = true;
                                unclear.entry(p).or_insert_with(|| Unclear {
                                    index,
                                    err: err.clone(),
                                });
                            } else {
                                items[p] = Some(call_failed(action, &err));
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
        }
        for p in pending {
            items[p] = Some(bulk::failed_item(
                &actions[p],
                503,
                "unavailable_shards_exception",
                &time_up_reason(unclear.get(&p)),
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
}

enum BulkTarget {
    /// The node, and the index the action goes to when it exists.
    Node(NodeId, Option<IndexUuid>),
    Unassigned,
}

/// The first try of a write that broke off: nobody knows whether it was executed.
struct Unclear {
    /// The index it went to. A repeat may only go to the same one.
    index: Option<IndexUuid>,
    err: NodeCallError,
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
    error_response(&QuorixError::UnavailableShards {
        index: target.to_owned(),
        index_uuid: None,
        shard: None,
        reason: time_up_reason(unclear),
    })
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

/// Requests whose target indices are in the body, which is not read here.
const BODY_TARGETED: [&str; 5] = [
    "msearch",
    "msearch_template",
    "mget",
    "mtermvectors",
    "sql.query",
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
        _ => return None,
    }
    names.sort();
    names.dedup();
    (!names.is_empty()).then(|| names.join(","))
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

fn reindex_dest(body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?;
    let mut dest: Option<String> = None;
    json_scan::scan_strings(text, |found| {
        if dest.is_none() && found.path.as_slice() == ["dest", "index"] {
            dest = Some(found.value.to_owned());
        }
    });
    dest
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
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        Box::pin(self.route(ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
