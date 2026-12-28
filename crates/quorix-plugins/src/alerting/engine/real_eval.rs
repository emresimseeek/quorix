//! Evaluation of monitors written in the format of OpenSearch, the schedule bookkeeping that a
//! node needs to run them when they are due, and the documents of alerts and runs.

use super::{
    ActionExecutionResult, AggOutcome, Alert, AlertState, AlertingEngine, AlertingRunError,
    AlertingSnapshot, AlertingState, CommitTarget, Evaluation, Finding, MonitorRunReport,
    SearchRequest, TriggerFire, TriggerOutcome, alert_target_matches,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::alerting::json::JsonValue;
use crate::alerting::monitor::{
    Monitor, MonitorType, Trigger, TriggerCondition, build_context, evaluate_condition, lookup_path,
};
use crate::alerting::real::{
    DocQuery, MonitorInput, Schedule, TriggerKind, eval_selector, generated_id,
};

/// Alerts and findings kept in memory and in the durable state; the oldest finished ones go first.
pub const MAX_ALERTS: usize = 5_000;
/// Findings kept in memory and in the durable state.
pub const MAX_FINDINGS: usize = 5_000;
/// Buckets of one aggregation that a bucket-level trigger looks at in one run.
pub const MAX_BUCKETS: usize = 1_000;

/// Script and template engine that runs the conditions and the messages of real monitors.
pub trait AlertingScriptHooks: Send + Sync {
    /// Runs a trigger condition. `ctx` is the object `{"ctx": ...}`; `params` holds the values of
    /// the `buckets_path` of a bucket-level trigger.
    ///
    /// # Errors
    ///
    /// Returns the reason when the script cannot be compiled or run.
    fn condition(
        &self,
        source: &str,
        ctx: &JsonValue,
        params: Option<&JsonValue>,
    ) -> Result<bool, String>;

    /// Renders a Mustache template of an action with `ctx`.
    ///
    /// # Errors
    ///
    /// Returns the reason when the template is invalid.
    fn render(&self, template: &str, ctx: &JsonValue) -> Result<String, String>;
}

/// What the engine remembers about the last runs of one monitor or workflow.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunInfo {
    /// Slot of the last scheduled run.
    pub last_slot_ms: Option<u64>,
    /// Time of the last finished run.
    pub last_run_ms: u64,
    /// Reason the last run failed.
    pub last_error: Option<String>,
    /// Highest sequence number per index that a document-level monitor has covered.
    pub checkpoints: BTreeMap<String, u64>,
}

/// A monitor or workflow that the node has to run on a schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleEntry {
    /// Identifier of the monitor or workflow.
    pub id: String,
    /// Whether the entry is a workflow.
    pub workflow: bool,
    /// When it runs.
    pub schedule: Schedule,
    /// Moment it was enabled; periods count from it.
    pub anchor_ms: u64,
    /// Slot of the last scheduled run.
    pub last_slot_ms: Option<u64>,
}

/// The content of a bucket-level alert: the path of the buckets, their keys and the bucket.
pub(super) fn agg_content(trigger: &Trigger, bucket: Option<&JsonValue>) -> JsonValue {
    let mut content = JsonValue::object();
    content.insert(
        "parent_bucket_path",
        JsonValue::string(
            trigger
                .bucket
                .as_ref()
                .map_or("", |spec| spec.parent_bucket_path.as_str()),
        ),
    );
    let keys: Vec<JsonValue> = match bucket.and_then(|b| b.get("key")) {
        Some(JsonValue::Object(map)) => map
            .values()
            .map(|value| JsonValue::string(scalar_text(value)))
            .collect(),
        Some(other) => vec![JsonValue::string(scalar_text(other))],
        None => Vec::new(),
    };
    content.insert("bucket_keys", JsonValue::Array(keys));
    if let Some(bucket) = bucket {
        content.insert("bucket", bucket.clone());
    }
    content
}

fn scalar_text(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        other => other.to_json_string(),
    }
}

fn ctx_root(ctx: &JsonValue) -> &JsonValue {
    ctx
}

impl AlertingEngine {
    /// Installs the script and template engine used for monitors in the format of OpenSearch.
    pub fn set_script_hooks(&self, hooks: Arc<dyn AlertingScriptHooks>) {
        *self
            .hooks
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hooks);
    }

    pub(super) fn hooks(&self) -> Option<Arc<dyn AlertingScriptHooks>> {
        self.hooks
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Whether any monitor or workflow exists.
    #[must_use]
    pub fn has_jobs(&self) -> bool {
        let state = self.lock_state();
        !state.monitors.is_empty() || !state.workflows.is_empty()
    }

    /// Enabled monitors and workflows with their schedule. A monitor that a workflow runs is not
    /// scheduled on its own.
    #[must_use]
    pub fn schedule_entries(&self) -> Vec<ScheduleEntry> {
        let state = self.lock_state();
        let delegates: BTreeSet<&String> = state
            .workflows
            .values()
            .filter(|workflow| workflow.enabled)
            .flat_map(|workflow| workflow.monitor_ids.iter())
            .collect();
        let mut entries = Vec::new();
        for monitor in state.monitors.values() {
            if !monitor.enabled
                || delegates.contains(&monitor.id)
                || monitor.monitor_type == MonitorType::Composite
            {
                continue;
            }
            entries.push(ScheduleEntry {
                id: monitor.id.clone(),
                workflow: false,
                schedule: monitor.schedule.clone(),
                anchor_ms: monitor
                    .real
                    .as_ref()
                    .map_or(monitor.last_updated_time_ms, |real| real.enabled_time_ms),
                last_slot_ms: state.runs.get(&monitor.id).and_then(|run| run.last_slot_ms),
            });
        }
        for workflow in state.workflows.values() {
            if !workflow.enabled {
                continue;
            }
            entries.push(ScheduleEntry {
                id: workflow.id.clone(),
                workflow: true,
                schedule: workflow.schedule.clone(),
                anchor_ms: if workflow.enabled_time_ms > 0 {
                    workflow.enabled_time_ms
                } else {
                    workflow.last_updated_time_ms
                },
                last_slot_ms: state
                    .runs
                    .get(&workflow.id)
                    .and_then(|run| run.last_slot_ms),
            });
        }
        entries
    }

    /// Three-phase execution shared by scheduled runs and manual `_execute`:
    /// (a) evaluate outside the gate,
    /// (b) build one immutable plan (alerts with final random IDs, messages, throttles) under
    ///     `read_under_gate` without exporting or persisting,
    /// (c) send webhooks outside the gate,
    /// (d) apply that exact plan once under `commit`, merging only concurrent acks/deletes,
    ///     outcomes, slot, and history pruning.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_three_phase(
        &self,
        snap: &AlertingSnapshot,
        target: &CommitTarget<'_>,
        triggers: &[Trigger],
        eval: Evaluation,
        slot_ms: u64,
        now: u64,
        require_enabled: bool,
        check_slot: bool,
        commit: &dyn crate::router::CommitGate,
    ) -> Result<MonitorRunReport, AlertingRunError> {
        let can_commit = |state: &AlertingState| {
            state.matches_snapshot(snap, require_enabled)
                && !(check_slot
                    && state
                        .runs
                        .get(target.runs_key)
                        .and_then(|r| r.last_slot_ms)
                        .is_some_and(|last| slot_ms <= last))
        };
        let mut plan = None;
        commit
            .read_under_gate(Box::new(|| {
                let state = self.lock_state();
                if !can_commit(&state) {
                    return;
                }
                let baseline_alerts: Vec<Alert> = state
                    .alerts
                    .iter()
                    .filter(|a| alert_target_matches(a, target))
                    .cloned()
                    .collect();
                let target_ids: BTreeSet<&str> =
                    baseline_alerts.iter().map(|a| a.id.as_str()).collect();
                let baseline_run = state.runs.get(target.runs_key).cloned();
                let mut temp = AlertingState {
                    alerts: baseline_alerts.clone(),
                    action_last_notification: state
                        .action_last_notification
                        .iter()
                        .filter(|((aid, _), _)| target_ids.contains(aid.as_str()))
                        .map(|(k, v)| (k.clone(), *v))
                        .collect(),
                    ..AlertingState::default()
                };
                if let Some(ref r) = baseline_run {
                    temp.runs.insert(target.runs_key.to_owned(), r.clone());
                }
                let (report, jobs) =
                    self.apply_evaluation_locked(&mut temp, target, triggers, eval, slot_ms, now);
                plan = Some((baseline_alerts, baseline_run, temp, report, jobs));
            }))
            .map_err(|err| AlertingRunError::Unavailable(err.to_string()))?;
        let Some((baseline_alerts, baseline_run, mut temp, mut report, jobs)) = plan else {
            return Err(AlertingRunError::Conflict(format!(
                "alerting target [{}] changed or slot already served",
                target.id
            )));
        };
        let planned_run = temp.runs.remove(target.runs_key);
        let outcomes = if jobs.is_empty() {
            Vec::new()
        } else {
            self.deliver_notifications(jobs, now, &mut report)
        };
        let saved = commit
            .commit(Box::new(|| {
                let mut state = self.lock_state();
                if !can_commit(&state) || state.runs.get(target.runs_key) != baseline_run.as_ref() {
                    return false;
                }
                // Every present alert must exist in baseline and be compatible (acks/deletes only).
                let base_by_id: BTreeMap<&str, &Alert> =
                    baseline_alerts.iter().map(|a| (a.id.as_str(), a)).collect();
                let cur_target: Vec<&Alert> = state
                    .alerts
                    .iter()
                    .filter(|a| alert_target_matches(a, target))
                    .collect();
                if !cur_target.iter().all(|cur| {
                    base_by_id
                        .get(cur.id.as_str())
                        .is_some_and(|base| alert_compatible(cur, base))
                }) {
                    return false;
                }
                // Missing baseline alerts are allowed only when completed/deleted (pruned at MAX_ALERTS).
                let cur_ids: BTreeSet<&str> = cur_target.iter().map(|a| a.id.as_str()).collect();
                if baseline_alerts.iter().any(|base| {
                    !cur_ids.contains(base.id.as_str())
                        && !matches!(base.state, AlertState::Completed | AlertState::Deleted)
                }) {
                    return false;
                }
                // Preserve concurrent ack/delete metadata and do not resurrect pruned alerts.
                let mut by_id = BTreeMap::new();
                for mut alert in temp.alerts {
                    if base_by_id.contains_key(alert.id.as_str())
                        && !cur_ids.contains(alert.id.as_str())
                    {
                        continue;
                    }
                    if let Some(cur) = cur_target.iter().find(|c| {
                        c.id == alert.id
                            && matches!(c.state, AlertState::Acknowledged | AlertState::Deleted)
                    }) {
                        if cur.state == AlertState::Deleted || alert.state == AlertState::Active {
                            alert.state = cur.state;
                        }
                        alert.acknowledged_time = cur.acknowledged_time.or(alert.acknowledged_time);
                    }
                    by_id.insert(alert.id.clone(), alert);
                }
                // Update existing alerts in place so history order is preserved for pruning.
                state.alerts.retain_mut(|a| {
                    if !alert_target_matches(a, target) {
                        return true;
                    }
                    by_id.remove(&a.id).map(|u| *a = u).is_some()
                });
                state.alerts.extend(by_id.into_values());
                for finding in temp.findings {
                    if let Some(existing) = state.findings.iter_mut().find(|f| f.id == finding.id) {
                        *existing = finding;
                    } else {
                        state.findings.push(finding);
                    }
                }
                for (key, ts) in temp.action_last_notification {
                    if ts == now {
                        state.action_last_notification.insert(key, ts);
                    }
                }
                let run = state.runs.entry(target.runs_key.to_owned()).or_default();
                if let Some(planned) = planned_run {
                    run.last_run_ms = planned.last_run_ms;
                    run.last_error = planned.last_error;
                    if !planned.checkpoints.is_empty() {
                        run.checkpoints = planned.checkpoints;
                    }
                }
                if check_slot {
                    run.last_slot_ms = Some(slot_ms);
                }
                Self::apply_notification_outcomes_locked(&mut state, outcomes, Some(now));
                Self::prune_history_locked(&mut state);
                true
            }))
            .map_err(|err| AlertingRunError::Unavailable(err.to_string()))?;
        if saved {
            Ok(report)
        } else {
            Err(AlertingRunError::Conflict(format!(
                "alerting target [{}] changed during delivery",
                target.id
            )))
        }
    }

    pub(super) fn run_target(
        &self,
        id: &str,
        workflow: bool,
        slot_ms: u64,
        require_enabled: bool,
        check_slot: bool,
        commit: &dyn crate::router::CommitGate,
    ) -> Result<MonitorRunReport, AlertingRunError> {
        let now = self.clock.now_unix_ms();
        let snap = {
            let s = self.lock_state();
            let mut d = BTreeMap::new();
            if workflow {
                let wf = s
                    .workflows
                    .get(id)
                    .cloned()
                    .ok_or_else(|| AlertingRunError::NotFound(id.to_owned()))?;
                s.collect_delegates(&wf.monitor_ids, &mut d);
                AlertingSnapshot::Workflow(wf, d)
            } else {
                let m = s
                    .monitors
                    .get(id)
                    .cloned()
                    .ok_or_else(|| AlertingRunError::NotFound(id.to_owned()))?;
                if m.monitor_type == MonitorType::Composite {
                    s.collect_delegates(&m.delegate_monitor_ids, &mut d);
                }
                AlertingSnapshot::Monitor(m, d)
            }
        };
        let (enabled, eval) = match &snap {
            AlertingSnapshot::Workflow(wf, _) => (wf.enabled, self.evaluate_workflow(wf, now)),
            AlertingSnapshot::Monitor(m, _) => (m.enabled, self.evaluate_monitor(m, now, 0)),
        };
        if require_enabled && !enabled {
            return Err(AlertingRunError::Conflict(format!("[{id}] is disabled")));
        }
        let (name, monitor_type, workflow_id, creator, version, keep_unfired, real, triggers) =
            match &snap {
                AlertingSnapshot::Workflow(wf, _) => (
                    &wf.name,
                    MonitorType::Composite,
                    Some(wf.id.as_str()),
                    wf.creator.principal.username.as_str(),
                    wf.seq_no + 1,
                    false,
                    wf.real_body.is_some(),
                    wf.triggers.as_slice(),
                ),
                AlertingSnapshot::Monitor(m, _) => (
                    &m.name,
                    m.monitor_type,
                    None,
                    m.creator.principal.username.as_str(),
                    m.seq_no + 1,
                    m.real
                        .as_ref()
                        .is_some_and(|r| matches!(r.input, MonitorInput::DocLevel { .. })),
                    m.real.is_some(),
                    m.triggers.as_slice(),
                ),
            };
        let target = CommitTarget {
            id,
            name,
            monitor_type,
            workflow_id,
            workflow_name: workflow_id.map(|_| name.as_str()),
            creator_username: Some(creator),
            version,
            keep_unfired,
            real,
            runs_key: id,
        };
        self.run_three_phase(
            &snap,
            &target,
            triggers,
            eval,
            slot_ms,
            now,
            require_enabled,
            check_slot,
            commit,
        )
    }

    fn run_scheduled(
        &self,
        id: &str,
        workflow: bool,
        slot_ms: u64,
        commit: &dyn crate::router::CommitGate,
    ) -> Option<MonitorRunReport> {
        let lock = self.try_run_lock(id, workflow)?;
        let Ok(guard) = Arc::clone(&lock).try_lock_owned() else {
            self.release_run_lock(id, workflow, lock);
            return None;
        };
        let out = self
            .run_target(id, workflow, slot_ms, true, true, commit)
            .ok();
        drop(guard);
        self.release_run_lock(id, workflow, lock);
        out
    }

    /// Runs a monitor for a slot of its schedule under `commit`.
    #[must_use]
    pub fn run_scheduled_monitor_with_commit(
        &self,
        id: &str,
        slot_ms: u64,
        commit: &dyn crate::router::CommitGate,
    ) -> Option<MonitorRunReport> {
        self.run_scheduled(id, false, slot_ms, commit)
    }

    /// Runs a monitor for a slot of its schedule and remembers the slot.
    #[must_use]
    pub fn run_scheduled_monitor(&self, id: &str, slot_ms: u64) -> Option<MonitorRunReport> {
        self.run_scheduled(id, false, slot_ms, &crate::router::DirectCommit)
    }

    /// Runs a workflow for a slot of its schedule under `commit`.
    #[must_use]
    pub fn run_scheduled_workflow_with_commit(
        &self,
        id: &str,
        slot_ms: u64,
        commit: &dyn crate::router::CommitGate,
    ) -> Option<MonitorRunReport> {
        self.run_scheduled(id, true, slot_ms, commit)
    }

    /// Runs a workflow for a slot of its schedule and remembers the slot.
    #[must_use]
    pub fn run_scheduled_workflow(&self, id: &str, slot_ms: u64) -> Option<MonitorRunReport> {
        self.run_scheduled(id, true, slot_ms, &crate::router::DirectCommit)
    }

    pub(crate) fn execute_live_slot(
        &self,
        id: &str,
        workflow: bool,
        scheduled_slot_ms: Option<u64>,
        commit: &dyn crate::router::CommitGate,
    ) -> Result<
        Result<
            (crate::scheduler::SlotFenceGuard, MonitorRunReport),
            crate::scheduler::FenceRejected,
        >,
        AlertingRunError,
    > {
        let interval = {
            let s = self.lock_state();
            if workflow {
                s.workflows.get(id).map(|w| w.schedule_interval_ms)
            } else {
                s.monitors.get(id).map(|m| m.schedule_interval_ms)
            }
        }
        .ok_or_else(|| AlertingRunError::NotFound(id.to_owned()))?;
        let slot_ms = scheduled_slot_ms
            .unwrap_or_else(|| super::interval_slot(self.clock.now_unix_ms(), interval));
        match self
            .lock_store
            .try_acquire_slot(id, slot_ms, &self.node_id, self.bucket_epoch())
        {
            Ok(fence) => self
                .run_target(id, workflow, slot_ms, false, false, commit)
                .map(|report| Ok((fence, report))),
            Err(rejected) => Ok(Err(rejected)),
        }
    }

    /// Evaluates a monitor in the format of OpenSearch without any side effect and returns the
    /// document that `_execute` answers.
    #[must_use]
    pub fn dry_run_real_json(&self, id: &str) -> Option<JsonValue> {
        let monitor = self.get_monitor(id)?;
        Some(self.dry_run_monitor_json(&monitor))
    }

    /// Evaluates a monitor that is not stored, without any side effect, and returns the document
    /// that `_execute` answers: the OpenSearch form for a monitor of that form, the own form
    /// otherwise.
    #[must_use]
    pub fn dry_run_inline_json(&self, monitor: &Monitor) -> JsonValue {
        if monitor.real.is_some() {
            self.dry_run_monitor_json(monitor)
        } else {
            self.dry_run_monitor_definition(monitor).to_json()
        }
    }

    fn dry_run_monitor_json(&self, monitor: &Monitor) -> JsonValue {
        let now = self.clock.now_unix_ms();
        let eval = self.evaluate_monitor(monitor, now, 0);
        let report = MonitorRunReport {
            monitor_id: monitor.id.clone(),
            workflow_id: None,
            scheduled_slot_ms: now,
            executed: eval.error.is_none(),
            alerts_fired: 0,
            alerts_created: 0,
            alerts_completed: 0,
            alerts_error: 0,
            findings_recorded: 0,
            notifications_sent: 0,
            notifications_suppressed: 0,
            search_results: eval.search_results,
            error: eval.error,
            raw_results: eval.raw_results,
            outcomes: eval.outcomes,
            monitor_name: monitor.name.clone(),
            period_start_ms: eval.period_start_ms,
            period_end_ms: eval.period_end_ms,
            real: true,
            action_runs: Vec::new(),
        };
        report.to_real_json()
    }

    /// What the engine remembers about the runs of `id`.
    #[must_use]
    pub fn run_info(&self, id: &str) -> Option<RunInfo> {
        self.lock_state().runs.get(id).cloned()
    }

    fn run_condition(
        &self,
        source: &str,
        ctx: &JsonValue,
        params: Option<&JsonValue>,
    ) -> Result<bool, String> {
        match self.hooks() {
            Some(hooks) => hooks.condition(source, ctx_root(ctx), params),
            None => Ok(evaluate_condition(
                &TriggerCondition::PainlessExpression {
                    source: source.to_owned(),
                },
                ctx,
                0.0,
            )),
        }
    }

    /// Drops the oldest finished alerts and findings beyond the bounds.
    pub(super) fn prune_history_locked(state: &mut AlertingState) {
        if state.alerts.len() > MAX_ALERTS {
            let mut excess = state.alerts.len() - MAX_ALERTS;
            state.alerts.retain(|alert| {
                if excess > 0 && matches!(alert.state, AlertState::Completed | AlertState::Deleted)
                {
                    excess -= 1;
                    false
                } else {
                    true
                }
            });
            if state.alerts.len() > MAX_ALERTS {
                let excess = state.alerts.len() - MAX_ALERTS;
                state.alerts.drain(..excess);
            }
        }
        if state.findings.len() > MAX_FINDINGS {
            let excess = state.findings.len() - MAX_FINDINGS;
            state.findings.drain(..excess);
        }
        if state.action_last_notification.len() > state.alerts.len() {
            let known: BTreeSet<String> = state.alerts.iter().map(|a| a.id.clone()).collect();
            state
                .action_last_notification
                .retain(|(alert_id, _), _| known.contains(alert_id));
        }
    }

    /// Evaluates a monitor that was written in the format of OpenSearch.
    pub(super) fn evaluate_real(&self, monitor: &Monitor, now_ms: u64) -> Evaluation {
        let period_end_ms = now_ms;
        let period_start_ms = now_ms.saturating_sub(monitor.schedule_interval_ms);
        let mut eval = Evaluation {
            period_start_ms,
            period_end_ms,
            ..Evaluation::default()
        };
        let Some(real) = &monitor.real else {
            eval.error = Some("monitor has no input".to_owned());
            return eval;
        };
        if let MonitorInput::DocLevel { queries } = &real.input {
            return self.evaluate_doc_level(monitor, queries, eval);
        }
        let response = match &real.input {
            MonitorInput::ClusterMetrics { .. } => {
                self.backend.cluster_metrics(&real.input, &monitor.creator)
            }
            _ => self
                .render_period(&monitor.query, period_start_ms, period_end_ms)
                .and_then(|query| {
                    self.backend.search_raw(
                        &SearchRequest {
                            indices: monitor.indices.clone(),
                            query,
                            size: 0,
                            bucket_field: None,
                        },
                        &monitor.creator,
                    )
                }),
        };
        let response = match response {
            Ok(response) => response,
            Err(reason) => {
                eval.error = Some(reason);
                return eval;
            }
        };
        let results = vec![response];
        for trigger in &monitor.triggers {
            let base = build_context(
                &monitor.id,
                &monitor.name,
                monitor.monitor_type,
                Some(trigger),
                &results,
                period_start_ms,
                period_end_ms,
                None,
                None,
                None,
            );
            let mut outcome = TriggerOutcome {
                id: trigger.id.clone(),
                name: trigger.name.clone(),
                triggered: false,
                keys: Vec::new(),
                error: None,
                agg: None,
                document_level: false,
            };
            let source = match &trigger.condition {
                TriggerCondition::PainlessExpression { source } => source.as_str(),
                TriggerCondition::Threshold { .. } => "false",
            };
            match (trigger.kind, &trigger.bucket) {
                (TriggerKind::Bucket, Some(spec)) => {
                    let buckets = bucket_list(&results[0], &spec.parent_bucket_path);
                    let mut agg = AggOutcome {
                        parent_bucket_path: spec.parent_bucket_path.clone(),
                        ..AggOutcome::default()
                    };
                    for (position, bucket) in buckets.into_iter().take(MAX_BUCKETS).enumerate() {
                        let mut params = JsonValue::object();
                        for (name, path) in &spec.buckets_path {
                            params.insert(name, bucket_value(bucket, path));
                        }
                        let context = build_context(
                            &monitor.id,
                            &monitor.name,
                            monitor.monitor_type,
                            Some(trigger),
                            &[],
                            period_start_ms,
                            period_end_ms,
                            Some(bucket),
                            None,
                            None,
                        );
                        match self.run_condition(&spec.script, &context, Some(&params)) {
                            Ok(true) => {
                                let key = bucket_key(bucket);
                                outcome.keys.push(key.clone());
                                agg.indices.push(position);
                                agg.contents
                                    .push((key.clone(), agg_content(trigger, Some(bucket))));
                                eval.fires.push(TriggerFire {
                                    trigger: trigger.clone(),
                                    bucket_key: Some(key),
                                    finding_ids: Vec::new(),
                                    bucket: Some(bucket.clone()),
                                    document: None,
                                    related_doc_ids: Vec::new(),
                                });
                            }
                            Ok(false) => {}
                            Err(reason) => {
                                outcome.error = Some(reason);
                                break;
                            }
                        }
                    }
                    outcome.triggered = !outcome.keys.is_empty();
                    outcome.agg = Some(agg);
                }
                _ => match self.run_condition(source, &base, None) {
                    Ok(true) => {
                        outcome.triggered = true;
                        eval.fires.push(TriggerFire {
                            trigger: trigger.clone(),
                            bucket_key: None,
                            finding_ids: Vec::new(),
                            bucket: None,
                            document: None,
                            related_doc_ids: Vec::new(),
                        });
                    }
                    Ok(false) => {}
                    Err(reason) => outcome.error = Some(reason),
                },
            }
            if let Some(reason) = outcome.error.clone() {
                eval.error = Some(format!("trigger [{}]: {reason}", trigger.name));
            }
            eval.outcomes.push(outcome);
        }
        if eval.error.is_some() {
            eval.fires.clear();
        }
        eval.raw_results = results;
        eval
    }

    /// Fills `{{period_start}}` and `{{period_end}}` (epoch milliseconds) into the search of a
    /// monitor, as OpenSearch does before it runs the search.
    fn render_period(
        &self,
        query: &JsonValue,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<JsonValue, String> {
        let text = query.to_json_string();
        if !text.contains("{{") {
            return Ok(query.clone());
        }
        let Some(hooks) = self.hooks() else {
            return Ok(query.clone());
        };
        let mut params = JsonValue::object();
        params.insert("period_start", JsonValue::u64(start_ms));
        params.insert("period_end", JsonValue::u64(end_ms));
        crate::alerting::json::parse_json(&hooks.render(&text, &params)?)
    }

    fn evaluate_doc_level(
        &self,
        monitor: &Monitor,
        queries: &[DocQuery],
        mut eval: Evaluation,
    ) -> Evaluation {
        let checkpoints = self
            .lock_state()
            .runs
            .get(&monitor.id)
            .map(|run| run.checkpoints.clone())
            .unwrap_or_default();
        let run =
            match self
                .backend
                .doc_level(&monitor.indices, queries, &checkpoints, &monitor.creator)
            {
                Ok(run) => run,
                Err(reason) => {
                    eval.error = Some(reason);
                    return eval;
                }
            };
        let now_ms = eval.period_end_ms;
        let mut findings = Vec::new();
        for found in &run.matches {
            let matched: Vec<DocQuery> = queries
                .iter()
                .filter(|query| found.query_ids.contains(&query.id))
                .cloned()
                .collect();
            findings.push(Finding {
                id: generated_id(&format!(
                    "finding:{}:{}:{}:{now_ms}",
                    monitor.id, found.index, found.id
                )),
                monitor_id: monitor.id.clone(),
                monitor_name: monitor.name.clone(),
                index: found.index.clone(),
                doc_id: found.id.clone(),
                document: found.source.clone(),
                timestamp_ms: now_ms,
                queries: matched,
            });
        }
        for trigger in &monitor.triggers {
            let source = match &trigger.condition {
                TriggerCondition::PainlessExpression { source } => source.as_str(),
                TriggerCondition::Threshold { .. } => "",
            };
            let mut outcome = TriggerOutcome {
                id: trigger.id.clone(),
                name: trigger.name.clone(),
                triggered: false,
                keys: Vec::new(),
                error: None,
                agg: None,
                document_level: true,
            };
            for finding in &findings {
                let selected = |key: &str, value: &str| {
                    finding.queries.iter().any(|query| match key {
                        "id" => query.id == value,
                        "name" => query.name == value,
                        "tag" => query.tags.iter().any(|tag| tag == value),
                        _ => false,
                    })
                };
                match eval_selector(source, "query", &selected) {
                    Ok(true) => {
                        let key = format!("{}|{}", finding.index, finding.doc_id);
                        outcome
                            .keys
                            .push(format!("{}|{}", finding.doc_id, finding.index));
                        let mut document = JsonValue::object();
                        document.insert("index", JsonValue::string(&finding.index));
                        document.insert("id", JsonValue::string(&finding.doc_id));
                        document.insert("source", finding.document.clone());
                        eval.fires.push(TriggerFire {
                            trigger: trigger.clone(),
                            bucket_key: Some(key),
                            finding_ids: vec![finding.id.clone()],
                            bucket: None,
                            document: Some(document),
                            related_doc_ids: vec![finding.doc_id.clone()],
                        });
                    }
                    Ok(false) => {}
                    Err(reason) => {
                        outcome.error = Some(reason);
                        break;
                    }
                }
            }
            outcome.triggered = !outcome.keys.is_empty();
            if let Some(reason) = outcome.error.clone() {
                eval.error = Some(format!("trigger [{}]: {reason}", trigger.name));
            }
            eval.outcomes.push(outcome);
        }
        if eval.error.is_some() {
            eval.fires.clear();
            return eval;
        }
        eval.findings = findings;
        eval.checkpoints = Some(run.checkpoints);
        eval.raw_results = vec![JsonValue::object()];
        eval
    }
}

/// Adds the lists of alerts that action templates of OpenSearch read.
pub(super) fn extend_context(context: &mut JsonValue, alert: &JsonValue, is_new: bool) {
    let JsonValue::Object(root) = context else {
        return;
    };
    if let Some(JsonValue::Object(ctx)) = root.get_mut("ctx") {
        let list = JsonValue::Array(vec![alert.clone()]);
        if is_new {
            ctx.insert("newAlerts".to_owned(), list.clone());
            ctx.insert("dedupedAlerts".to_owned(), JsonValue::Array(Vec::new()));
        } else {
            ctx.insert("dedupedAlerts".to_owned(), list.clone());
            ctx.insert("newAlerts".to_owned(), JsonValue::Array(Vec::new()));
        }
        ctx.insert("completedAlerts".to_owned(), JsonValue::Array(Vec::new()));
        ctx.insert("alerts".to_owned(), list);
        ctx.insert("error".to_owned(), JsonValue::Null);
    }
}

/// Returns `true` when `cur` equals `base` or only transitioned to `Acknowledged`/`Deleted`.
fn alert_compatible(cur: &Alert, base: &Alert) -> bool {
    let mut norm = cur.clone();
    if matches!(cur.state, AlertState::Acknowledged | AlertState::Deleted) {
        norm.state = base.state;
        norm.acknowledged_time = base.acknowledged_time;
    }
    norm == *base
}

/// Buckets of the aggregation at `path` below `aggregations`.
fn bucket_list<'a>(response: &'a JsonValue, path: &str) -> Vec<&'a JsonValue> {
    let mut current = response.get("aggregations");
    for segment in path.split(['.', '>']) {
        if segment.is_empty() || segment == "aggregations" {
            continue;
        }
        current = current.and_then(|value| value.get(segment));
    }
    match current.and_then(|value| value.get("buckets")) {
        Some(JsonValue::Array(items)) => items.iter().collect(),
        Some(JsonValue::Object(map)) => map.values().collect(),
        _ => Vec::new(),
    }
}

fn bucket_value(bucket: &JsonValue, path: &str) -> JsonValue {
    match path {
        "_count" => bucket.get("doc_count").cloned().unwrap_or(JsonValue::Null),
        "_key" => bucket.get("key").cloned().unwrap_or(JsonValue::Null),
        other => {
            let dotted = other.replace('>', ".");
            match lookup_path(bucket, &dotted) {
                Some(JsonValue::Object(map)) => {
                    map.get("value").cloned().unwrap_or(JsonValue::Null)
                }
                Some(value) => value.clone(),
                None => JsonValue::Null,
            }
        }
    }
}

fn bucket_key(bucket: &JsonValue) -> String {
    match bucket.get("key") {
        Some(JsonValue::Object(map)) => map.values().map(plain).collect::<Vec<_>>().join("#"),
        Some(value) => plain(value),
        None => String::new(),
    }
}

fn plain(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        JsonValue::Null => String::new(),
        other => other.to_json_string(),
    }
}

impl Alert {
    /// Replaces the stored result of an action, as OpenSearch keeps one per action.
    pub(super) fn record_result(&mut self, mut result: ActionExecutionResult) {
        if !self.real {
            self.action_execution_results.push(result);
            return;
        }
        if let Some(existing) = self
            .action_execution_results
            .iter_mut()
            .find(|existing| existing.action_id == result.action_id)
        {
            if result.throttled {
                existing.throttled_count += 1;
                return;
            }
            result.throttled_count = 0;
            *existing = result;
        } else {
            self.action_execution_results.push(result);
        }
    }

    /// The alert as the alerts API of OpenSearch returns it.
    #[must_use]
    pub fn to_real_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("id", JsonValue::string(&self.id));
        obj.insert("version", JsonValue::u64(1));
        obj.insert("monitor_id", JsonValue::string(&self.monitor_id));
        obj.insert(
            "workflow_id",
            JsonValue::string(self.workflow_id.as_deref().unwrap_or("")),
        );
        obj.insert(
            "workflow_name",
            JsonValue::string(self.workflow_name.as_deref().unwrap_or("")),
        );
        obj.insert("associated_alert_ids", JsonValue::Array(Vec::new()));
        obj.insert("schema_version", JsonValue::u64(6));
        obj.insert("monitor_version", JsonValue::u64(self.monitor_version));
        obj.insert("monitor_name", JsonValue::string(&self.monitor_name));
        obj.insert("trigger_id", JsonValue::string(&self.trigger_id));
        obj.insert("trigger_name", JsonValue::string(&self.trigger_name));
        obj.insert(
            "finding_ids",
            JsonValue::Array(self.finding_ids.iter().map(JsonValue::string).collect()),
        );
        obj.insert(
            "related_doc_ids",
            JsonValue::Array(self.related_doc_ids.iter().map(JsonValue::string).collect()),
        );
        obj.insert("state", JsonValue::string(self.state.as_str()));
        obj.insert(
            "error_message",
            self.error
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        let history = match &self.error {
            Some(error) => {
                let mut entry = JsonValue::object();
                entry.insert(
                    "timestamp",
                    JsonValue::u64(self.end_time.unwrap_or(self.start_time)),
                );
                entry.insert("message", JsonValue::string(error));
                vec![entry]
            }
            None => Vec::new(),
        };
        obj.insert("alert_history", JsonValue::Array(history));
        obj.insert("severity", JsonValue::string(self.severity.to_string()));
        if let Some(content) = &self.agg_content {
            obj.insert("agg_alert_content", content.clone());
        }
        let results: Vec<JsonValue> = self
            .action_execution_results
            .iter()
            .map(|result| {
                let mut entry = JsonValue::object();
                entry.insert("action_id", JsonValue::string(&result.action_id));
                entry.insert("last_execution_time", JsonValue::u64(result.executed_at_ms));
                entry.insert("throttled_count", JsonValue::u64(result.throttled_count));
                entry
            })
            .collect();
        obj.insert("action_execution_results", JsonValue::Array(results));
        obj.insert("start_time", JsonValue::u64(self.start_time));
        for (key, value) in [
            ("last_notification_time", self.last_notification_time),
            ("end_time", self.end_time),
            ("acknowledged_time", self.acknowledged_time),
        ] {
            obj.insert(key, value.map_or(JsonValue::Null, JsonValue::u64));
        }
        obj
    }
}

impl Finding {
    /// The finding as the findings API of OpenSearch returns it.
    #[must_use]
    pub fn to_real_json(&self) -> JsonValue {
        let mut finding = JsonValue::object();
        finding.insert("id", JsonValue::string(&self.id));
        finding.insert(
            "related_doc_ids",
            JsonValue::Array(vec![JsonValue::string(&self.doc_id)]),
        );
        finding.insert("correlated_doc_ids", JsonValue::Array(Vec::new()));
        finding.insert("monitor_id", JsonValue::string(&self.monitor_id));
        finding.insert("monitor_name", JsonValue::string(&self.monitor_name));
        finding.insert("index", JsonValue::string(&self.index));
        let queries: Vec<JsonValue> = self
            .queries
            .iter()
            .map(|query| {
                let mut obj = JsonValue::object();
                obj.insert("id", JsonValue::string(&query.id));
                obj.insert("name", JsonValue::string(&query.name));
                obj.insert("query", JsonValue::string(&query.query));
                obj.insert(
                    "tags",
                    JsonValue::Array(query.tags.iter().map(JsonValue::string).collect()),
                );
                obj.insert("fields", JsonValue::Array(Vec::new()));
                obj
            })
            .collect();
        finding.insert("queries", JsonValue::Array(queries));
        finding.insert("timestamp", JsonValue::u64(self.timestamp_ms));
        let mut document = JsonValue::object();
        document.insert("index", JsonValue::string(&self.index));
        document.insert("id", JsonValue::string(&self.doc_id));
        document.insert("found", JsonValue::Bool(true));
        document.insert(
            "document",
            JsonValue::string(self.document.to_json_string()),
        );
        let mut item = JsonValue::object();
        item.insert("finding", finding);
        item.insert("document_list", JsonValue::Array(vec![document]));
        item
    }
}

impl MonitorRunReport {
    /// The result of an execution as `_execute` returns it.
    pub(super) fn to_real_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("monitor_name", JsonValue::string(&self.monitor_name));
        obj.insert("period_start", JsonValue::u64(self.period_start_ms));
        obj.insert("period_end", JsonValue::u64(self.period_end_ms));
        obj.insert(
            "error",
            self.error
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        let mut inputs = JsonValue::object();
        let mut raw = self.raw_results.clone();
        if let Some(JsonValue::Object(response)) = raw.first_mut()
            && let Some(JsonValue::Object(aggregations)) = response.get_mut("aggregations")
        {
            for outcome in &self.outcomes {
                if let Some(agg) = &outcome.agg {
                    let mut selected = JsonValue::object();
                    selected.insert(
                        "parent_bucket_path",
                        JsonValue::string(&agg.parent_bucket_path),
                    );
                    selected.insert(
                        "bucket_indices",
                        JsonValue::Array(
                            agg.indices
                                .iter()
                                .map(|i| JsonValue::u64(*i as u64))
                                .collect(),
                        ),
                    );
                    aggregations.insert(outcome.id.clone(), selected);
                }
            }
        }
        inputs.insert("results", JsonValue::Array(raw));
        inputs.insert("ppl_query_results", JsonValue::Array(Vec::new()));
        inputs.insert("ppl_num_results", JsonValue::Null);
        inputs.insert(
            "error",
            self.error
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert("input_results", inputs);
        let mut triggers = JsonValue::object();
        for outcome in &self.outcomes {
            let mut entry = JsonValue::object();
            entry.insert("name", JsonValue::string(&outcome.name));
            if let Some(agg) = &outcome.agg {
                let mut buckets = JsonValue::object();
                for (key, content) in &agg.contents {
                    let mut item = JsonValue::object();
                    item.insert("agg_alert_content", content.clone());
                    buckets.insert(key.clone(), item);
                }
                entry.insert("agg_result_buckets", buckets);
            } else if !outcome.document_level {
                entry.insert("triggered", JsonValue::Bool(outcome.triggered));
            }
            let mut actions = JsonValue::object();
            for run in self
                .action_runs
                .iter()
                .filter(|run| run.trigger_id == outcome.id)
            {
                let mut item = JsonValue::object();
                item.insert("id", JsonValue::string(&run.action_id));
                item.insert("name", JsonValue::string(&run.action_name));
                let mut output = JsonValue::object();
                if let Some((subject, message)) = &run.output {
                    output.insert("subject", JsonValue::string(subject));
                    output.insert("message", JsonValue::string(message));
                }
                item.insert("output", output);
                item.insert("throttled", JsonValue::Bool(run.throttled));
                item.insert("executionTime", JsonValue::u64(run.executed_at_ms));
                item.insert(
                    "error",
                    run.error
                        .as_ref()
                        .map_or(JsonValue::Null, JsonValue::string),
                );
                actions.insert(run.action_id.clone(), item);
            }
            entry.insert("action_results", actions);
            if outcome.agg.is_none() && !outcome.document_level {
                entry.insert("ppl_query_results", JsonValue::Array(Vec::new()));
            }
            entry.insert(
                "error",
                outcome
                    .error
                    .as_ref()
                    .map_or(JsonValue::Null, JsonValue::string),
            );
            if outcome.document_level {
                entry.insert(
                    "triggeredDocs",
                    JsonValue::Array(outcome.keys.iter().map(JsonValue::string).collect()),
                );
            }
            triggers.insert(outcome.id.clone(), entry);
        }
        obj.insert("trigger_results", triggers);
        obj
    }
}
