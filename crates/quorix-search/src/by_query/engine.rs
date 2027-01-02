//! Execution engine for `_reindex`, `_update_by_query`, and `_delete_by_query`.
//!
//! Orchestrates slice planning, deterministic partitioning, token-bucket throttling with live
//! `_rethrottle`, conflict handling (`abort` vs `proceed`), remote scroll pagination, fail-closed
//! `&SecurityContext` propagation, and `TaskRegistry` background execution/cancellation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use quorix_common::{BoxFuture, CancellationToken, QuorixError, QuorixResult, SecurityContext};

use crate::by_query::dto::{
    ACTION_DELETE_BY_QUERY, ACTION_REINDEX, ACTION_UPDATE_BY_QUERY, ByQueryExecutionResult,
    ByQueryFailure, ByQueryResponse, ByQueryScanBatch, ByQuerySourceDoc, ByQueryWriteOp,
    ByQueryWriteOutcome, ConflictsPolicy, DEFAULT_SCROLL_KEEP_ALIVE, DEFAULT_SCROLL_SIZE,
    DeleteByQueryRequest, OpType, ReindexRequest, SliceExecutionSummary, SliceRef,
    TaskSubmittedResponse, UpdateByQueryRequest,
};
use crate::by_query::remote::{HttpRemoteReindexClient, RemoteReindexClient, RemoteWhitelist};
use crate::by_query::slice::{DEFAULT_MAX_AUTO_SLICES, plan_slices, resolve_slice_count};
use crate::by_query::throttle::{RethrottleRegistry, RethrottleResponse, ThrottleHandle};
use crate::tasks::{TaskGuard, TaskRegistry, TaskSpec, TaskStatus};

/// Backend storage/index contract for `_reindex`, `_update_by_query`, and `_delete_by_query`.
///
/// All methods accept `&SecurityContext` so implementations MUST enforce fail-closed
/// authorization, DLS, FLS, and tenant isolation at the backend boundary.
pub trait ByQueryIndexBackend: Send + Sync {
    /// Returns the source shard count used to resolve `slices: "auto"`.
    fn source_shard_count<'a>(
        &'a self,
        indices: &'a [String],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<usize>>;

    /// Scans a single batch of matching documents from `indices`.
    #[allow(clippy::too_many_arguments)]
    fn scan_batch<'a>(
        &'a self,
        indices: &'a [String],
        query_json: Option<&'a str>,
        routing: Option<&'a str>,
        slice: Option<SliceRef>,
        cursor: Option<&'a str>,
        batch_size: usize,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryScanBatch>>;

    /// Applies a single write operation (`Index`, `Create`, `Update`, or `Delete`).
    fn apply_write<'a>(
        &'a self,
        op: ByQueryWriteOp,
        doc: ByQuerySourceDoc,
        routing: Option<&'a str>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryWriteOutcome>>;

    /// Optional refresh hook invoked when `request.refresh == true`.
    fn refresh_index<'a>(
        &'a self,
        _index: &'a str,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// Optional per-document transform hook (e.g. for Painless script transforms).
pub type DocTransformFn =
    Arc<dyn Fn(&mut ByQuerySourceDoc) -> QuorixResult<bool> + Send + Sync + 'static>;

/// Coordinator service executing `_reindex`, `_update_by_query`, and `_delete_by_query`.
#[derive(Clone)]
pub struct ByQueryService {
    backend: Arc<dyn ByQueryIndexBackend>,
    remote_client: Arc<dyn RemoteReindexClient>,
    task_registry: Arc<TaskRegistry>,
    rethrottle_registry: Arc<RethrottleRegistry>,
    whitelist: RemoteWhitelist,
    max_auto_slices: usize,
    doc_transform: Option<DocTransformFn>,
}

impl std::fmt::Debug for ByQueryService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ByQueryService")
            .field("max_auto_slices", &self.max_auto_slices)
            .field("has_doc_transform", &self.doc_transform.is_some())
            .finish()
    }
}

impl ByQueryService {
    /// Creates a new service with a built-in HTTP/1.1 remote client enforcing `whitelist`.
    #[must_use]
    pub fn new(
        backend: Arc<dyn ByQueryIndexBackend>,
        task_registry: Arc<TaskRegistry>,
        whitelist: RemoteWhitelist,
    ) -> Self {
        let remote_client = Arc::new(HttpRemoteReindexClient::new(whitelist.clone()));
        Self {
            backend,
            remote_client,
            task_registry,
            rethrottle_registry: Arc::new(RethrottleRegistry::new()),
            whitelist,
            max_auto_slices: DEFAULT_MAX_AUTO_SLICES,
            doc_transform: None,
        }
    }

    /// Overrides the remote reindex client implementation.
    #[must_use]
    pub fn with_remote_client(mut self, client: Arc<dyn RemoteReindexClient>) -> Self {
        self.remote_client = client;
        self
    }

    /// Overrides the shared [`RethrottleRegistry`].
    #[must_use]
    pub fn with_rethrottle_registry(mut self, registry: Arc<RethrottleRegistry>) -> Self {
        self.rethrottle_registry = registry;
        self
    }

    /// Caps the number of slices chosen by `slices: "auto"`.
    #[must_use]
    pub fn with_max_auto_slices(mut self, max_auto_slices: usize) -> Self {
        self.max_auto_slices = max_auto_slices.max(1);
        self
    }

    /// Installs an optional document transform callback returning `Ok(false)` to mark a noop.
    #[must_use]
    pub fn with_doc_transform(mut self, transform: DocTransformFn) -> Self {
        self.doc_transform = Some(transform);
        self
    }

    /// Returns the underlying [`TaskRegistry`].
    #[must_use]
    pub fn task_registry(&self) -> &Arc<TaskRegistry> {
        &self.task_registry
    }

    /// Returns the underlying [`RethrottleRegistry`].
    #[must_use]
    pub fn rethrottle_registry(&self) -> &Arc<RethrottleRegistry> {
        &self.rethrottle_registry
    }

    /// Live-updates `requests_per_second` for an active task (`_rethrottle`).
    pub fn rethrottle(
        &self,
        task_id: &str,
        new_rps: f64,
        sec: &SecurityContext,
    ) -> QuorixResult<RethrottleResponse> {
        self.rethrottle_registry
            .rethrottle(task_id, new_rps, &self.task_registry, sec)
    }

    /// Executes `POST /_reindex` (local index-to-index or remote HTTP/1.1 source).
    pub async fn reindex(
        &self,
        req: ReindexRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<ByQueryExecutionResult> {
        if req.dest.index.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "reindex dest.index must not be empty".to_owned(),
            });
        }

        // Validate remote whitelist upfront (fail fast before spawning background task).
        if let Some(ref remote) = req.source.remote {
            self.whitelist.validate(&remote.host)?;
        }

        let source_shards = if req.source.remote.is_some() {
            1
        } else {
            self.backend
                .source_shard_count(&req.source.index, sec)
                .await?
        };
        let slice_count = resolve_slice_count(req.slices, source_shards, self.max_auto_slices)?;
        let batch_size = req
            .size
            .or(req.source.size)
            .unwrap_or(DEFAULT_SCROLL_SIZE)
            .max(1);
        let write_op = match req.dest.op_type {
            OpType::Index => ByQueryWriteOp::Index,
            OpType::Create => ByQueryWriteOp::Create,
        };

        let mut target_indices = req.source.index.clone();
        target_indices.push(req.dest.index.clone());
        let description = format!(
            "reindex from {} to [{}]",
            req.source.index.join(","),
            req.dest.index
        );
        let rps = req.requests_per_second.unwrap_or(-1.0);
        let throttle = ThrottleHandle::new(rps);

        let guard = self.register_task(ACTION_REINDEX, description, target_indices, &throttle, sec);
        let task_id = guard.task_id().to_owned();

        let plan = ExecutionPlan {
            op: write_op,
            source_indices: req.source.index,
            dest_index: Some(req.dest.index),
            query_json: req.source.query_json,
            routing: req.dest.routing.or(req.routing).or(req.source.routing),
            remote: req.source.remote,
            scroll_keep_alive: req
                .scroll
                .unwrap_or_else(|| DEFAULT_SCROLL_KEEP_ALIVE.to_owned()),
            conflicts: req.conflicts,
            max_docs: req.max_docs,
            batch_size,
            slice_count,
            explicit_slice: req.source.slice,
            refresh: req.refresh,
            script_source: req.script_source,
            script_lang: req.script_lang,
            sec: sec.clone(),
            throttle,
        };

        if !req.wait_for_completion {
            let service = self.clone();
            tokio::spawn(async move {
                let tid = guard.task_id().to_owned();
                let _ = service.execute_plan(plan, Some(&guard)).await;
                service.rethrottle_registry.unregister(&tid);
                drop(guard);
            });
            return Ok(ByQueryExecutionResult::Task(TaskSubmittedResponse {
                task: task_id,
            }));
        }

        let res = self.execute_plan(plan, Some(&guard)).await;
        self.rethrottle_registry.unregister(&task_id);
        drop(guard);
        res.map(ByQueryExecutionResult::Completed)
    }

    /// Executes `POST /{index}/_update_by_query`.
    pub async fn update_by_query(
        &self,
        req: UpdateByQueryRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<ByQueryExecutionResult> {
        if req.indices.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "update_by_query requires at least one target index".to_owned(),
            });
        }

        let source_shards = self.backend.source_shard_count(&req.indices, sec).await?;
        let slice_count = resolve_slice_count(req.slices, source_shards, self.max_auto_slices)?;
        let batch_size = req.size.unwrap_or(DEFAULT_SCROLL_SIZE).max(1);
        let description = format!("update-by-query [{}]", req.indices.join(","));
        let throttle = ThrottleHandle::new(req.requests_per_second.unwrap_or(-1.0));

        let guard = self.register_task(
            ACTION_UPDATE_BY_QUERY,
            description,
            req.indices.clone(),
            &throttle,
            sec,
        );
        let task_id = guard.task_id().to_owned();

        let plan = ExecutionPlan {
            op: ByQueryWriteOp::Update,
            source_indices: req.indices,
            dest_index: None,
            query_json: req.query_json,
            routing: req.routing,
            remote: None,
            scroll_keep_alive: DEFAULT_SCROLL_KEEP_ALIVE.to_owned(),
            conflicts: req.conflicts,
            max_docs: req.max_docs,
            batch_size,
            slice_count,
            explicit_slice: None,
            refresh: req.refresh,
            script_source: req.script_source,
            script_lang: req.script_lang,
            sec: sec.clone(),
            throttle,
        };

        if !req.wait_for_completion {
            let service = self.clone();
            tokio::spawn(async move {
                let tid = guard.task_id().to_owned();
                let _ = service.execute_plan(plan, Some(&guard)).await;
                service.rethrottle_registry.unregister(&tid);
                drop(guard);
            });
            return Ok(ByQueryExecutionResult::Task(TaskSubmittedResponse {
                task: task_id,
            }));
        }

        let res = self.execute_plan(plan, Some(&guard)).await;
        self.rethrottle_registry.unregister(&task_id);
        drop(guard);
        res.map(ByQueryExecutionResult::Completed)
    }

    /// Executes `POST /{index}/_delete_by_query`.
    pub async fn delete_by_query(
        &self,
        req: DeleteByQueryRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<ByQueryExecutionResult> {
        if req.indices.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "delete_by_query requires at least one target index".to_owned(),
            });
        }

        let source_shards = self.backend.source_shard_count(&req.indices, sec).await?;
        let slice_count = resolve_slice_count(req.slices, source_shards, self.max_auto_slices)?;
        let batch_size = req.size.unwrap_or(DEFAULT_SCROLL_SIZE).max(1);
        let description = format!("delete-by-query [{}]", req.indices.join(","));
        let throttle = ThrottleHandle::new(req.requests_per_second.unwrap_or(-1.0));

        let guard = self.register_task(
            ACTION_DELETE_BY_QUERY,
            description,
            req.indices.clone(),
            &throttle,
            sec,
        );
        let task_id = guard.task_id().to_owned();

        let plan = ExecutionPlan {
            op: ByQueryWriteOp::Delete,
            source_indices: req.indices,
            dest_index: None,
            query_json: req.query_json,
            routing: req.routing,
            remote: None,
            scroll_keep_alive: DEFAULT_SCROLL_KEEP_ALIVE.to_owned(),
            conflicts: req.conflicts,
            max_docs: req.max_docs,
            batch_size,
            slice_count,
            explicit_slice: None,
            refresh: req.refresh,
            script_source: None,
            script_lang: None,
            sec: sec.clone(),
            throttle,
        };

        if !req.wait_for_completion {
            let service = self.clone();
            tokio::spawn(async move {
                let tid = guard.task_id().to_owned();
                let _ = service.execute_plan(plan, Some(&guard)).await;
                service.rethrottle_registry.unregister(&tid);
                drop(guard);
            });
            return Ok(ByQueryExecutionResult::Task(TaskSubmittedResponse {
                task: task_id,
            }));
        }

        let res = self.execute_plan(plan, Some(&guard)).await;
        self.rethrottle_registry.unregister(&task_id);
        drop(guard);
        res.map(ByQueryExecutionResult::Completed)
    }

    fn register_task(
        &self,
        action: &str,
        description: String,
        target_indices: Vec<String>,
        throttle: &ThrottleHandle,
        sec: &SecurityContext,
    ) -> TaskGuard {
        let initial_status = TaskStatus {
            requests_per_second: throttle.requests_per_second() as f32,
            ..TaskStatus::default()
        };
        let spec = TaskSpec::new(action)
            .with_description(description)
            .with_target_indices(target_indices)
            .with_status(initial_status);
        let guard = self.task_registry.register(spec, sec);
        self.rethrottle_registry
            .register(guard.task_id(), throttle.clone());
        guard
    }

    async fn execute_plan(
        &self,
        plan: ExecutionPlan,
        task_guard: Option<&TaskGuard>,
    ) -> QuorixResult<ByQueryResponse> {
        let started = Instant::now();
        let cancel = task_guard.map_or_else(CancellationToken::new, |g| g.token().clone());
        let shared = Arc::new(SharedExecutionState {
            docs_claimed: AtomicU64::new(0),
            aborted: AtomicBool::new(false),
            max_docs: plan.max_docs,
            cancel,
            throttle: plan.throttle.clone(),
        });

        let slices = if let Some(explicit) = plan.explicit_slice {
            if !explicit.is_valid() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid slice id={} max={}", explicit.id, explicit.max),
                });
            }
            vec![explicit]
        } else {
            plan_slices(plan.slice_count)
        };

        let multi_slice = slices.len() > 1;
        let mut resp = ByQueryResponse::default();

        if multi_slice {
            let mut handles = Vec::with_capacity(slices.len());
            for slice_ref in slices {
                let svc = self.clone();
                let slice_plan = plan.clone();
                let shared_ref = Arc::clone(&shared);
                handles.push(tokio::spawn(async move {
                    svc.run_single_slice(&slice_plan, Some(slice_ref), &shared_ref, None)
                        .await
                }));
            }

            let mut slice_summaries = Vec::with_capacity(handles.len());
            for handle in handles {
                let slice_out = handle.await.map_err(|err| QuorixError::Internal {
                    reason: format!("slice worker task panicked or cancelled: {err}"),
                    caused_by: None,
                })??;
                resp.total += slice_out.summary.total;
                resp.updated += slice_out.summary.updated;
                resp.created += slice_out.summary.created;
                resp.deleted += slice_out.summary.deleted;
                resp.batches += slice_out.summary.batches;
                resp.version_conflicts += slice_out.summary.version_conflicts;
                resp.noops += slice_out.summary.noops;
                resp.failures.extend(slice_out.failures);
                slice_summaries.push(slice_out.summary);
            }
            slice_summaries.sort_by_key(|s| s.slice_id);
            resp.slices = slice_summaries;
        } else {
            let single_slice = if plan.explicit_slice.is_some() {
                plan.explicit_slice
            } else {
                None
            };
            let out = self
                .run_single_slice(&plan, single_slice, &shared, task_guard)
                .await?;
            resp.total = out.summary.total;
            resp.updated = out.summary.updated;
            resp.created = out.summary.created;
            resp.deleted = out.summary.deleted;
            resp.batches = out.summary.batches;
            resp.version_conflicts = out.summary.version_conflicts;
            resp.noops = out.summary.noops;
            resp.failures = out.failures;
        }

        if plan.refresh && !shared.cancel.is_cancelled() && !shared.aborted.load(Ordering::Acquire)
        {
            if let Some(ref dest) = plan.dest_index {
                self.backend.refresh_index(dest, &plan.sec).await?;
            } else {
                for idx in &plan.source_indices {
                    self.backend.refresh_index(idx, &plan.sec).await?;
                }
            }
        }

        resp.took = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        resp.throttled_millis = plan.throttle.throttled_millis();
        resp.requests_per_second = plan.throttle.requests_per_second() as f32;
        resp.throttled_until_millis = plan.throttle.throttled_until_millis();

        if let Some(guard) = task_guard {
            guard.update_status(resp.to_task_status());
        }

        Ok(resp)
    }

    async fn run_single_slice(
        &self,
        plan: &ExecutionPlan,
        slice: Option<SliceRef>,
        shared: &SharedExecutionState,
        task_guard: Option<&TaskGuard>,
    ) -> QuorixResult<SliceOutcome> {
        let mut summary = SliceExecutionSummary {
            slice_id: slice.map_or(0, |s| s.id),
            max: slice.map_or(1, |s| s.max),
            requests_per_second: shared.throttle.requests_per_second() as f32,
            ..SliceExecutionSummary::default()
        };
        let mut failures = Vec::new();
        let mut cursor: Option<String> = None;
        let mut remote_scroll_id: Option<String> = None;

        let mut mutator = if let Some(ref src) = plan.script_source {
            let lang = plan
                .script_lang
                .clone()
                .unwrap_or_else(|| quorix_query::DEFAULT_SCRIPT_LANG.to_owned());
            let spec = quorix_query::ScriptSpec {
                source: src.clone(),
                lang,
                params: std::collections::BTreeMap::new(),
            };
            let mut m = quorix_query::CompiledSourceMutator::compile_update(&spec)?;
            m.set_cancel(Some(&shared.cancel));
            Some(m)
        } else {
            None
        };

        let loop_res: QuorixResult<()> = async {
            loop {
                if shared.cancel.is_cancelled() {
                    return Err(QuorixError::TaskCancelled {
                        reason: "by-query task cancelled".to_owned(),
                    });
                }
                if shared.aborted.load(Ordering::Acquire) {
                    break;
                }
                if let Some(limit) = shared.max_docs
                    && shared.docs_claimed.load(Ordering::Acquire) >= limit
                {
                    break;
                }

                let (docs, next_cursor) = if let Some(ref remote) = plan.remote {
                    let page = match remote_scroll_id.as_deref() {
                        None => {
                            let p = self
                                .remote_client
                                .open_scroll(
                                    remote,
                                    &plan.source_indices,
                                    plan.query_json.as_deref(),
                                    plan.batch_size,
                                    slice,
                                    &plan.scroll_keep_alive,
                                )
                                .await?;
                            remote_scroll_id = p.scroll_id.clone();
                            p
                        }
                        Some(sid) => {
                            let p = self
                                .remote_client
                                .next_scroll(remote, sid, &plan.scroll_keep_alive)
                                .await?;
                            if let Some(new_sid) = p.scroll_id.clone() {
                                remote_scroll_id = Some(new_sid);
                            }
                            p
                        }
                    };
                    let next = if page.hits.is_empty() {
                        None
                    } else {
                        page.scroll_id
                    };
                    (page.hits, next)
                } else {
                    let batch = self
                        .backend
                        .scan_batch(
                            &plan.source_indices,
                            plan.query_json.as_deref(),
                            plan.routing.as_deref(),
                            slice,
                            cursor.as_deref(),
                            plan.batch_size,
                            &plan.sec,
                        )
                        .await?;
                    (batch.docs, batch.next_cursor)
                };

                if docs.is_empty() {
                    break;
                }

                summary.batches += 1;

                for mut doc in docs {
                    if shared.cancel.is_cancelled() {
                        return Err(QuorixError::TaskCancelled {
                            reason: "by-query task cancelled".to_owned(),
                        });
                    }
                    if shared.aborted.load(Ordering::Acquire) {
                        break;
                    }
                    if !shared.try_claim_doc() {
                        break;
                    }

                    // Rate-limit each processed document (supports live `_rethrottle` wakeup).
                    shared.throttle.acquire_batch(1, &shared.cancel).await?;

                    summary.total += 1;

                    if let Some(ref dest) = plan.dest_index {
                        doc.index = dest.clone();
                    }

                    if let Some(ref transform) = self.doc_transform
                        && !transform(&mut doc)?
                    {
                        summary.noops += 1;
                        continue;
                    }

                    let mut effective_op = plan.op;
                    if let Some(ref mut m) = mutator {
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                        let mutation = m.apply(&quorix_query::SourceMutationInput {
                            source_json: doc.source_json.as_bytes(),
                            id: &doc.id,
                            index: &doc.index,
                            now_millis,
                        })?;
                        match mutation.op {
                            quorix_query::CtxOp::Noop => {
                                summary.noops += 1;
                                continue;
                            }
                            quorix_query::CtxOp::Delete => {
                                effective_op = ByQueryWriteOp::Delete;
                            }
                            quorix_query::CtxOp::Index | quorix_query::CtxOp::Create => {
                                if let Some(updated) = mutation.updated_source {
                                    doc.source_json = String::from_utf8(updated).map_err(|e| {
                                        QuorixError::Internal {
                                            reason: format!(
                                                "mutated ctx._source is not valid UTF-8: {e}"
                                            ),
                                            caused_by: None,
                                        }
                                    })?;
                                } else if effective_op == ByQueryWriteOp::Update {
                                    summary.noops += 1;
                                    continue;
                                }
                            }
                        }
                    }

                    let doc_index = doc.index.clone();
                    let doc_id = doc.id.clone();

                    let outcome = self
                        .backend
                        .apply_write(effective_op, doc, plan.routing.as_deref(), &plan.sec)
                        .await?;

                    match outcome {
                        ByQueryWriteOutcome::Created => summary.created += 1,
                        ByQueryWriteOutcome::Updated => summary.updated += 1,
                        ByQueryWriteOutcome::Deleted => summary.deleted += 1,
                        ByQueryWriteOutcome::Noop => summary.noops += 1,
                        ByQueryWriteOutcome::VersionConflict { reason } => {
                            summary.version_conflicts += 1;
                            if plan.conflicts == ConflictsPolicy::Abort {
                                failures.push(ByQueryFailure::version_conflict(
                                    doc_index, doc_id, reason,
                                ));
                                shared.aborted.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }

                    if let Some(guard) = task_guard {
                        guard.update_status(TaskStatus {
                            total: summary.total,
                            updated: summary.updated,
                            created: summary.created,
                            deleted: summary.deleted,
                            batches: summary.batches,
                            version_conflicts: summary.version_conflicts,
                            noops: summary.noops,
                            throttled_millis: shared.throttle.throttled_millis(),
                            requests_per_second: shared.throttle.requests_per_second() as f32,
                            throttled_until_millis: shared.throttle.throttled_until_millis(),
                            ..TaskStatus::default()
                        });
                    }
                }

                cursor = next_cursor;
                if cursor.is_none() || shared.aborted.load(Ordering::Acquire) {
                    break;
                }
            }
            Ok(())
        }
        .await;

        // Always clear remote scroll context on completion, conflict abort, or cancellation.
        if let (Some(remote), Some(sid)) = (&plan.remote, remote_scroll_id.as_deref()) {
            let _ = self.remote_client.clear_scroll(remote, sid).await;
        }

        loop_res?;

        summary.throttled_millis = shared.throttle.throttled_millis();
        summary.requests_per_second = shared.throttle.requests_per_second() as f32;
        summary.throttled_until_millis = shared.throttle.throttled_until_millis();

        Ok(SliceOutcome { summary, failures })
    }
}

#[derive(Clone)]
struct ExecutionPlan {
    op: ByQueryWriteOp,
    source_indices: Vec<String>,
    dest_index: Option<String>,
    query_json: Option<String>,
    routing: Option<String>,
    remote: Option<crate::by_query::dto::RemoteSourceConfig>,
    scroll_keep_alive: String,
    conflicts: ConflictsPolicy,
    max_docs: Option<u64>,
    batch_size: usize,
    slice_count: usize,
    explicit_slice: Option<SliceRef>,
    refresh: bool,
    script_source: Option<String>,
    script_lang: Option<String>,
    sec: SecurityContext,
    throttle: ThrottleHandle,
}

struct SharedExecutionState {
    docs_claimed: AtomicU64,
    aborted: AtomicBool,
    max_docs: Option<u64>,
    cancel: CancellationToken,
    throttle: ThrottleHandle,
}

impl SharedExecutionState {
    fn try_claim_doc(&self) -> bool {
        let Some(limit) = self.max_docs else {
            self.docs_claimed.fetch_add(1, Ordering::AcqRel);
            return true;
        };
        let mut cur = self.docs_claimed.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return false;
            }
            match self.docs_claimed.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }
}

struct SliceOutcome {
    summary: SliceExecutionSummary,
    failures: Vec<ByQueryFailure>,
}
