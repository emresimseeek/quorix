//! Execution of managed indices the way OpenSearch does it: every managed index is a job that
//! wakes up once per job interval (plus jitter), is initialised on its first run and performs one
//! step of its policy on every later run. Failed steps are retried with a backoff, a failure
//! that used up its retries disables the job and sends the error notification.

use std::time::{Duration, Instant};

use super::{
    AliasOp, EngineState, IndexMetrics, IsmAction, IsmEngine, IsmPolicy, JsonValue, ManagedIndex,
    RolloverFenceOutcome, rollover_job_id,
};
use crate::ism::policy::{
    ActionOptions, IsmConditions, IsmTransition, cron_next_after_ms, format_duration_ms,
    format_size_bytes,
};
use crate::job_user::act_as;

const STATUS_COMPLETED: &str = "completed";
const STATUS_NOT_MET: &str = "condition_not_met";
const STATUS_FAILED: &str = "failed";
const STATUS_TIMED_OUT: &str = "timed_out";
const STATUS_STARTING: &str = "starting";
const TRANSITION_ACTION: &str = "transition";
const TRANSITION_STEP: &str = "attempt_transition_step";
const SCAN_EVERY_MS: u64 = 2_000;

/// Settings of the runner (`plugins.index_state_management.*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsmRunSettings {
    /// `plugins.index_state_management.enabled`.
    pub enabled: bool,
    /// `plugins.index_state_management.job_interval` in milliseconds.
    pub job_interval_ms: u64,
    /// `plugins.index_state_management.jitter`.
    pub jitter: f64,
}

impl Default for IsmRunSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            job_interval_ms: 5 * 60_000,
            jitter: 0.6,
        }
    }
}

/// Outcome of one runner round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IsmRunReport {
    /// Jobs that ran.
    pub ran: usize,
    /// Indices attached by an `ism_template`.
    pub attached: usize,
    /// Whether durable state changed.
    pub changed: bool,
    /// Whether due jobs are left for the next round.
    pub more: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActionMeta {
    name: String,
    start_ms: u64,
    index: usize,
    failed: bool,
    consumed_retries: u32,
    last_retry_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StepMeta {
    name: String,
    start_ms: u64,
    status: String,
}

/// Runtime metadata of one managed index (what OpenSearch keeps in the managed index metadata).
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct RunMeta {
    initialized: bool,
    disabled: bool,
    job_start_ms: u64,
    next_run_ms: u64,
    index_uuid: String,
    created_at_ms: u64,
    policy_seq_no: u64,
    policy_primary_term: u64,
    state_name: String,
    state_start_ms: u64,
    action: Option<ActionMeta>,
    step: Option<StepMeta>,
    retry_failed: bool,
    info: String,
    info_cause: Option<String>,
    error_notification: Option<String>,
    transition_to: Option<String>,
    rolled_over: bool,
    rolled_over_at_ms: Option<u64>,
    rolled_over_index: Option<String>,
    info_conditions: Option<JsonValue>,
    policy_completed: bool,
    snapshot_name: Option<String>,
    shrink_target: Option<String>,
}

impl RunMeta {
    pub(super) fn at_attach(now_ms: u64) -> Self {
        Self {
            job_start_ms: now_ms,
            ..Self::default()
        }
    }

    pub(super) fn to_json(&self) -> JsonValue {
        let mut o = JsonValue::object();
        o.insert("initialized", JsonValue::Bool(self.initialized));
        o.insert("disabled", JsonValue::Bool(self.disabled));
        o.insert("job_start_ms", JsonValue::u64(self.job_start_ms));
        o.insert("next_run_ms", JsonValue::u64(self.next_run_ms));
        o.insert("index_uuid", JsonValue::string(&self.index_uuid));
        o.insert("created_at_ms", JsonValue::u64(self.created_at_ms));
        o.insert("policy_seq_no", JsonValue::u64(self.policy_seq_no));
        o.insert(
            "policy_primary_term",
            JsonValue::u64(self.policy_primary_term),
        );
        o.insert("state_name", JsonValue::string(&self.state_name));
        o.insert("state_start_ms", JsonValue::u64(self.state_start_ms));
        if let Some(a) = &self.action {
            let mut x = JsonValue::object();
            x.insert("name", JsonValue::string(&a.name));
            x.insert("start_ms", JsonValue::u64(a.start_ms));
            x.insert("index", JsonValue::u64(a.index as u64));
            x.insert("failed", JsonValue::Bool(a.failed));
            x.insert(
                "consumed_retries",
                JsonValue::u64(u64::from(a.consumed_retries)),
            );
            x.insert("last_retry_ms", JsonValue::u64(a.last_retry_ms));
            o.insert("action", x);
        }
        if let Some(st) = &self.step {
            let mut x = JsonValue::object();
            x.insert("name", JsonValue::string(&st.name));
            x.insert("start_ms", JsonValue::u64(st.start_ms));
            x.insert("status", JsonValue::string(&st.status));
            o.insert("step", x);
        }
        o.insert("retry_failed", JsonValue::Bool(self.retry_failed));
        o.insert("info", JsonValue::string(&self.info));
        if let Some(c) = &self.error_notification {
            o.insert("error_notification", JsonValue::string(c));
        }
        if let Some(c) = &self.info_cause {
            o.insert("info_cause", JsonValue::string(c));
        }
        if let Some(t) = &self.transition_to {
            o.insert("transition_to", JsonValue::string(t));
        }
        o.insert("rolled_over", JsonValue::Bool(self.rolled_over));
        if let Some(t) = self.rolled_over_at_ms {
            o.insert("rolled_over_at_ms", JsonValue::u64(t));
        }
        if let Some(name) = &self.rolled_over_index {
            o.insert("rolled_over_index", JsonValue::string(name));
        }
        if let Some(conditions) = &self.info_conditions {
            o.insert("info_conditions", conditions.clone());
        }
        o.insert("policy_completed", JsonValue::Bool(self.policy_completed));
        if let Some(t) = &self.snapshot_name {
            o.insert("snapshot_name", JsonValue::string(t));
        }
        if let Some(t) = &self.shrink_target {
            o.insert("shrink_target", JsonValue::string(t));
        }
        o
    }

    pub(super) fn from_json(v: &JsonValue) -> Self {
        let s = |k: &str| v.get_str(k).unwrap_or_default().to_owned();
        let u = |k: &str| v.get_u64(k).unwrap_or(0);
        let b = |k: &str| v.get_bool(k).unwrap_or(false);
        Self {
            initialized: b("initialized"),
            disabled: b("disabled"),
            job_start_ms: u("job_start_ms"),
            next_run_ms: u("next_run_ms"),
            index_uuid: s("index_uuid"),
            created_at_ms: u("created_at_ms"),
            policy_seq_no: u("policy_seq_no"),
            policy_primary_term: u("policy_primary_term"),
            state_name: s("state_name"),
            state_start_ms: u("state_start_ms"),
            action: v.get("action").map(|a| ActionMeta {
                name: a.get_str("name").unwrap_or_default().to_owned(),
                start_ms: a.get_u64("start_ms").unwrap_or(0),
                index: a.get_u64("index").unwrap_or(0) as usize,
                failed: a.get_bool("failed").unwrap_or(false),
                consumed_retries: a.get_u64("consumed_retries").unwrap_or(0) as u32,
                last_retry_ms: a.get_u64("last_retry_ms").unwrap_or(0),
            }),
            step: v.get("step").map(|a| StepMeta {
                name: a.get_str("name").unwrap_or_default().to_owned(),
                start_ms: a.get_u64("start_ms").unwrap_or(0),
                status: a.get_str("status").unwrap_or_default().to_owned(),
            }),
            retry_failed: b("retry_failed"),
            info: s("info"),
            info_cause: v.get_str("info_cause").map(str::to_owned),
            error_notification: v.get_str("error_notification").map(str::to_owned),
            transition_to: v.get_str("transition_to").map(str::to_owned),
            rolled_over: b("rolled_over"),
            rolled_over_at_ms: v.get_u64("rolled_over_at_ms"),
            rolled_over_index: v.get_str("rolled_over_index").map(str::to_owned),
            info_conditions: v.get("info_conditions").cloned(),
            policy_completed: b("policy_completed"),
            snapshot_name: v.get_str("snapshot_name").map(str::to_owned),
            shrink_target: v.get_str("shrink_target").map(str::to_owned),
        }
    }

    /// Resets the execution position, as a policy change does.
    pub(super) fn restart(&mut self, now_ms: u64, state: &str) {
        self.state_name = state.to_owned();
        self.state_start_ms = now_ms;
        self.action = None;
        self.step = None;
        self.transition_to = None;
        self.policy_completed = false;
        self.retry_failed = false;
        self.disabled = false;
        self.info = "Attempting to change policy".to_owned();
        self.info_cause = None;
        self.error_notification = None;
    }

    /// Re-enables a failed job, as the retry API does.
    pub(super) fn retry(&mut self) -> bool {
        if !self.retry_failed {
            return false;
        }
        self.retry_failed = false;
        self.disabled = false;
        if let Some(action) = &mut self.action {
            action.failed = false;
            action.consumed_retries = 0;
            action.last_retry_ms = 0;
        }
        self.info = "Pending retry of failed managed index".to_owned();
        self.info_cause = None;
        self.error_notification = None;
        true
    }
}

enum Outcome {
    Completed(String),
    NotMet(String),
    Failed(String, Option<String>),
    Deleted,
}

fn steps_of(action: &IsmAction) -> &'static [&'static str] {
    match action {
        IsmAction::Rollover { .. } => &["attempt_rollover"],
        IsmAction::ReadOnly => &["set_read_only"],
        IsmAction::ReadWrite => &["set_read_write"],
        IsmAction::ReplicaCount { .. } => &["attempt_set_replica_count"],
        IsmAction::ForceMerge { .. } => &[
            "attempt_set_read_only",
            "attempt_call_force_merge",
            "wait_for_force_merge",
        ],
        IsmAction::Shrink { .. } => &[
            "attempt_move_shards_step",
            "wait_for_move_shards_step",
            "attempt_shrink_step",
            "wait_for_shrink_step",
        ],
        IsmAction::Open => &["attempt_open"],
        IsmAction::Close => &["attempt_close"],
        IsmAction::Delete => &["attempt_delete"],
        IsmAction::Snapshot { .. } => &["attempt_snapshot", "wait_for_snapshot"],
        IsmAction::Notification { .. } => &["attempt_notification"],
        IsmAction::Allocation { .. } => &["attempt_allocation"],
        IsmAction::IndexPriority { .. } => &["attempt_set_index_priority"],
        IsmAction::Alias { .. } => &["attempt_alias"],
    }
}

/// The rollover conditions of a policy next to the current values, as `_explain` shows them.
fn rollover_conditions(
    metrics: &IndexMetrics,
    min_size_bytes: Option<u64>,
    min_doc_count: Option<u64>,
    min_index_age_ms: Option<u64>,
    min_primary_shard_size_bytes: Option<u64>,
) -> JsonValue {
    let pair = |condition: JsonValue, current: JsonValue| {
        let mut o = JsonValue::object();
        o.insert("condition", condition);
        o.insert("current", current);
        o
    };
    let mut out = JsonValue::object();
    if let Some(v) = min_index_age_ms {
        out.insert(
            "min_index_age",
            pair(
                JsonValue::string(format_duration_ms(v)),
                JsonValue::string(format_duration_ms(metrics.index_age_ms)),
            ),
        );
    }
    if let Some(v) = min_doc_count {
        out.insert(
            "min_doc_count",
            pair(JsonValue::u64(v), JsonValue::u64(metrics.doc_count)),
        );
    }
    if let Some(v) = min_size_bytes {
        out.insert(
            "min_size",
            pair(
                JsonValue::string(format_size_bytes(v)),
                JsonValue::string(format_size_bytes(metrics.size_bytes)),
            ),
        );
    }
    if let Some(v) = min_primary_shard_size_bytes {
        out.insert(
            "min_primary_shard_size",
            pair(
                JsonValue::string(format_size_bytes(v)),
                JsonValue::string(format_size_bytes(metrics.primary_shard_size_bytes)),
            ),
        );
    }
    out
}

/// Whether running the step twice does no harm (the `isIdempotent` of the steps of OpenSearch).
fn is_repeatable(action: &IsmAction, step: &str) -> bool {
    !matches!(
        (action, step),
        (IsmAction::ForceMerge { .. }, "attempt_call_force_merge")
            | (IsmAction::Shrink { .. }, "attempt_shrink_step")
            | (IsmAction::Snapshot { .. }, "attempt_snapshot")
            | (IsmAction::Notification { .. }, _)
    )
}

fn fnv(key: &str, salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ salt;
    for byte in key.bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Next time a job that started at `start` runs after `now`: the next interval boundary plus a
/// random delay of up to `jitter` intervals (derived from the job, so it is stable).
fn next_run(start: u64, now: u64, interval: u64, jitter: f64, key: &str) -> u64 {
    let interval = interval.max(1);
    let slot = start.saturating_add((now.saturating_sub(start) / interval + 1) * interval);
    let spread = (fnv(key, slot) % interval) as f64 * jitter.clamp(0.0, 1.0);
    slot.saturating_add(spread as u64)
}

fn render(template: &str, index: &str, m: &ManagedIndex, policy_id: &str) -> String {
    let vars = [
        ("index", index),
        ("managed_index_name", index),
        ("policy_id", policy_id),
        ("index_uuid", m.rt.index_uuid.as_str()),
        ("state", m.rt.state_name.as_str()),
        ("info.message", m.rt.info.as_str()),
    ];
    let mut out = template.to_owned();
    for (name, value) in vars {
        for pattern in [
            format!("{{{{ctx.{name}}}}}"),
            format!("{{{{ ctx.{name} }}}}"),
            format!("{{{{{name}}}}}"),
        ] {
            out = out.replace(&pattern, value);
        }
    }
    out
}

fn conditions_met(
    engine: &IsmEngine,
    conditions: &IsmConditions,
    metrics: &IndexMetrics,
    m: &ManagedIndex,
    now: u64,
    step_start: u64,
) -> bool {
    if !conditions.has_any() {
        return true;
    }
    let created = if metrics.created_at_ms > 0 {
        metrics.created_at_ms
    } else {
        now.saturating_sub(metrics.index_age_ms)
    };
    if let Some(age) = conditions.min_index_age_ms
        && now.saturating_sub(created) >= age
    {
        return true;
    }
    if let Some(docs) = conditions.min_doc_count
        && metrics.doc_count >= docs
    {
        return true;
    }
    if let Some(size) = conditions.min_size_bytes
        && metrics.size_bytes >= size
    {
        return true;
    }
    if let Some(size) = conditions.min_primary_shard_size_bytes
        && metrics.primary_shard_size_bytes >= size
    {
        return true;
    }
    if let Some(age) = conditions.min_rollover_age_ms
        && m.rt
            .rolled_over_at_ms
            .map(|at| now.saturating_sub(at))
            .or(metrics.rollover_age_ms)
            .is_some_and(|since| since >= age)
    {
        return true;
    }
    if let Some(flag) = conditions.no_alias
        && ((flag && metrics.alias_count == 0) || (!flag && metrics.alias_count > 0))
    {
        return true;
    }
    if let Some(age) = conditions.min_state_age
        && now.saturating_sub(m.rt.state_start_ms) >= age
    {
        return true;
    }
    conditions.cron.iter().any(|cron| {
        let offset = |at: u64| {
            engine
                .backend
                .zone_offset_ms(&cron.timezone, at)
                .unwrap_or(0)
        };
        cron_next_after_ms(&cron.expression, step_start, &offset)
            .ok()
            .flatten()
            .is_some_and(|next| next <= now)
    })
}

impl IsmEngine {
    /// Switches `_explain` and the retry API to the OpenSearch format. Called once by a node
    /// that runs the jobs.
    pub fn enable_native_runner(&self) {
        self.native.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub(super) fn is_native(&self) -> bool {
        self.native.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Whether anything is managed or could be attached; an idle node skips the runner.
    #[must_use]
    pub fn has_native_work(&self) -> bool {
        let st = self.lock_state();
        !st.managed.is_empty() || st.policies.values().any(|p| !p.ism_template.is_empty())
    }

    /// Runs the managed-index jobs that are due at `now_ms`, at most `max_jobs` of them and for
    /// at most `budget`; the rest is left to the next round.
    pub fn run_due_at(
        &self,
        now_ms: u64,
        settings: &IsmRunSettings,
        max_jobs: usize,
        budget: Duration,
        persist: &dyn Fn(),
    ) -> IsmRunReport {
        self.run_due_at_inner(
            now_ms,
            settings,
            max_jobs,
            budget,
            &crate::router::DirectCommit,
            persist,
        )
    }

    /// Like [`Self::run_due_at`], running index scans and actions outside `commit` so the plugin
    /// writer gate is held only around brief state updates.
    pub fn run_due_at_with_commit(
        &self,
        now_ms: u64,
        settings: &IsmRunSettings,
        max_jobs: usize,
        budget: Duration,
        commit: &dyn crate::router::CommitGate,
    ) -> IsmRunReport {
        self.run_due_at_inner(now_ms, settings, max_jobs, budget, commit, &|| {})
    }

    fn run_due_at_inner(
        &self,
        now_ms: u64,
        settings: &IsmRunSettings,
        max_jobs: usize,
        budget: Duration,
        commit: &dyn crate::router::CommitGate,
        persist_mark: &dyn Fn(),
    ) -> IsmRunReport {
        let mut report = IsmRunReport::default();
        if !settings.enabled {
            return report;
        }
        let started = Instant::now();
        report.attached = self.native_auto_attach(now_ms, commit);
        report.changed = report.attached > 0;
        let (to_plan, due): (Vec<(String, u64)>, Vec<String>) = {
            let st = self.lock_state();
            let mut plan = Vec::new();
            let mut keys = Vec::new();
            for (key, m) in &st.managed {
                if m.rt.disabled {
                    continue;
                }
                if m.rt.next_run_ms == 0 {
                    plan.push((key.clone(), m.rt.job_start_ms));
                } else if m.rt.next_run_ms <= now_ms {
                    keys.push(key.clone());
                }
            }
            let cursor = st.cursor.clone();
            keys.sort_by(|a, b| (a <= &cursor).cmp(&(b <= &cursor)).then(a.cmp(b)));
            (plan, keys)
        };
        if !to_plan.is_empty() {
            let planned = commit.commit(Box::new(|| {
                let mut st = self.lock_state();
                let mut changed = false;
                for (key, old_start) in &to_plan {
                    if let Some(m) = st.managed.get_mut(key)
                        && !m.rt.disabled
                        && m.rt.next_run_ms == 0
                    {
                        let start = if *old_start == 0 { now_ms } else { *old_start };
                        m.rt.job_start_ms = start;
                        m.rt.next_run_ms = next_run(
                            start,
                            now_ms,
                            settings.job_interval_ms,
                            settings.jitter,
                            key,
                        );
                        changed = true;
                    }
                }
                changed
            }));
            report.changed |= matches!(planned, Ok(true));
        }
        for key in due {
            if report.ran >= max_jobs || started.elapsed() >= budget {
                report.more = true;
                break;
            }
            if self.run_one(&key, now_ms, settings, commit, persist_mark) {
                report.ran += 1;
                report.changed = true;
            }
        }
        report
    }

    fn choose_auto_attach_policy(
        &self,
        st: &EngineState,
        index: &str,
        created_at_ms: u64,
    ) -> Option<(String, String, Option<crate::job_user::JobUser>)> {
        let mut found: Vec<(u32, String)> = Vec::new();
        for (policy_id, policy) in &st.policies {
            let best = policy
                .ism_template
                .iter()
                .filter(|template| template.matches(index))
                .filter(|template| {
                    let changed_at = template
                        .last_updated_time_ms
                        .unwrap_or(policy.last_updated_time_ms);
                    created_at_ms == 0 || created_at_ms >= changed_at
                })
                .map(|template| template.priority)
                .max();
            if let Some(priority) = best {
                found.push((priority, policy_id.clone()));
            }
        }
        // Highest priority first; skip policies whose owner may not manage the index.
        found.sort_by_key(|a| std::cmp::Reverse(a.0));
        found.into_iter().find_map(|(_, policy_id)| {
            let user = st.policy_users.get(&policy_id).cloned();
            if user
                .as_ref()
                .is_some_and(|user| !self.backend.user_may_manage(user, index))
            {
                return None;
            }
            let state = st.policies.get(&policy_id)?.default_state.clone();
            Some((policy_id, state, user))
        })
    }

    fn native_auto_attach(&self, now_ms: u64, commit: &dyn crate::router::CommitGate) -> usize {
        {
            let st = self.lock_state();
            if st.policies.values().all(|p| p.ism_template.is_empty())
                || now_ms < st.last_scan_ms.saturating_add(SCAN_EVERY_MS)
            {
                return 0;
            }
        }
        let indices = self.backend.list_indices();
        let mut to_attach = Vec::new();
        for index in indices {
            if index.starts_with('.') {
                continue;
            }
            {
                let st = self.lock_state();
                if st.managed.contains_key(&index)
                    || st.managed.values().any(|m| m.target_index == index)
                {
                    continue;
                }
            }
            let Some(created_at_ms) = self.backend.creation_time_ms(&index) else {
                continue;
            };
            let st = self.lock_state();
            if let Some(chosen) = self.choose_auto_attach_policy(&st, &index, created_at_ms) {
                to_attach.push((index, created_at_ms, chosen));
            }
        }
        let mut attached = 0;
        let res = commit.commit(Box::new(|| {
            let mut st = self.lock_state();
            let mut count = 0;
            for (index, created_at_ms, chosen) in &to_attach {
                if st.managed.contains_key(index)
                    || st.managed.values().any(|m| m.target_index == *index)
                {
                    continue;
                }
                if self
                    .choose_auto_attach_policy(&st, index, *created_at_ms)
                    .as_ref()
                    != Some(chosen)
                {
                    continue;
                }
                let (policy_id, state, user) = chosen;
                let mut job = ManagedIndex::new(
                    index.clone(),
                    index.clone(),
                    policy_id.clone(),
                    state.clone(),
                    now_ms,
                );
                job.user.clone_from(user);
                st.managed.insert(job.index_name.clone(), job);
                count += 1;
            }
            let changed = count > 0 || st.last_scan_ms != now_ms;
            st.last_scan_ms = now_ms;
            attached = count;
            changed
        }));
        if res.is_ok() { attached } else { 0 }
    }

    fn matches_expected(
        st: &EngineState,
        key: &str,
        expected_m: &ManagedIndex,
        expected_p: Option<&IsmPolicy>,
    ) -> bool {
        st.managed.get(key) == Some(expected_m)
            && st.policies.get(&expected_m.policy_id) == expected_p
    }

    fn run_one(
        &self,
        key: &str,
        now_ms: u64,
        settings: &IsmRunSettings,
        commit: &dyn crate::router::CommitGate,
        persist_mark: &dyn Fn(),
    ) -> bool {
        let (mut m, policy) = {
            let st = self.lock_state();
            let Some(m) = st.managed.get(key).cloned() else {
                return false;
            };
            if m.rt.disabled || m.rt.next_run_ms == 0 || m.rt.next_run_ms > now_ms {
                return false;
            }
            let policy = st.policies.get(&m.policy_id).cloned();
            (m, policy)
        };
        let mut expected_m = m.clone();
        let mut claimed = false;
        m.rt.next_run_ms = next_run(
            m.rt.job_start_ms,
            now_ms,
            settings.job_interval_ms,
            settings.jitter,
            key,
        );
        let mut claim_progress =
            |cur: &ManagedIndex, expected: &mut ManagedIndex, persist: bool| -> bool {
                // Require "still due" only before the initial claim; after STARTING is persisted,
                // `expected.rt.next_run_ms` is already in the future and later checks compare the
                // claimed record directly.
                let check_valid = |st: &EngineState| {
                    (claimed
                        || (!expected.rt.disabled
                            && expected.rt.next_run_ms > 0
                            && expected.rt.next_run_ms <= now_ms))
                        && Self::matches_expected(st, key, expected, policy.as_ref())
                };
                if !persist {
                    let mut ok = false;
                    let res = commit.read_under_gate(Box::new(|| {
                        let st = self.lock_state();
                        ok = check_valid(&st);
                    }));
                    return res.is_ok() && ok;
                }
                let res = commit.commit(Box::new(|| {
                    let mut st = self.lock_state();
                    if !check_valid(&st) {
                        return false;
                    }
                    if let Some(entry) = st.managed.get_mut(key) {
                        *entry = cur.clone();
                        true
                    } else {
                        false
                    }
                }));
                if matches!(res, Ok(true)) {
                    *expected = cur.clone();
                    claimed = true;
                    persist_mark();
                    true
                } else {
                    false
                }
            };
        // Every action of the job runs with the rights of its user, outside the plugin gate.
        let Some(removed) = ({
            let _acting = act_as(m.user.clone().as_ref());
            self.run_job(&mut m, policy.as_ref(), now_ms, &mut |cur, persist| {
                claim_progress(cur, &mut expected_m, persist)
            })
        }) else {
            return false;
        };
        let done = commit.commit(Box::new(|| {
            let mut st = self.lock_state();
            if !Self::matches_expected(&st, key, &expected_m, policy.as_ref()) {
                return false;
            }
            if removed {
                st.managed.remove(key);
            } else if let Some(cur) = st.managed.get_mut(key) {
                *cur = m.clone();
            }
            st.cursor = key.to_owned();
            true
        }));
        matches!(done, Ok(true))
    }

    /// One run of one job. Returns `Some(true)` when the managed index is gone, `Some(false)`
    /// to commit `m`, or `None` when the STARTING claim was rejected or failed to persist.
    fn run_job(
        &self,
        m: &mut ManagedIndex,
        policy: Option<&IsmPolicy>,
        now: u64,
        claim_progress: &mut dyn FnMut(&ManagedIndex, bool) -> bool,
    ) -> Option<bool> {
        let Some(metrics) = self
            .backend
            .metrics(&m.target_index)
            .or_else(|| self.backend.metrics(&m.index_name))
        else {
            return Some(true);
        };
        if metrics.deleted {
            return Some(true);
        }
        if !m.rt.initialized {
            self.initialise(m, policy, &metrics, now);
            return Some(false);
        }
        // An index that was deleted and created again under the same name is a new index.
        if m.target_index == m.index_name
            && !m.rt.index_uuid.is_empty()
            && !metrics.index_uuid.is_empty()
            && m.rt.index_uuid != metrics.index_uuid
        {
            return Some(true);
        }
        if m.rt.policy_completed || m.rt.retry_failed {
            m.rt.disabled = true;
            return Some(false);
        }
        let Some(policy) = policy else {
            return self.fail_job(m, "Fail to load policy", None, now, claim_progress);
        };
        if let Some(next) = m.rt.transition_to.take() {
            m.rt.state_name = next;
            m.rt.state_start_ms = now;
            m.rt.action = None;
            m.rt.step = None;
        }
        let Some(state) = policy.state(&m.rt.state_name) else {
            let reason = format!("State [{}] does not exist in the policy", m.rt.state_name);
            return self.fail_job(m, &reason, None, now, claim_progress);
        };

        // Which action and step are next.
        let action_index = match (&m.rt.action, &m.rt.step) {
            (None, _) => 0,
            (Some(a), Some(step))
                if !a.failed
                    && step.status == STATUS_COMPLETED
                    && state.actions.get(a.index).is_some_and(|act| {
                        steps_of(act).last().is_some_and(|last| *last == step.name)
                    }) =>
            {
                a.index + 1
            }
            (Some(a), _) => a.index,
        };
        let is_transition = action_index >= state.actions.len();
        let (action_name, steps, options): (&str, &[&str], ActionOptions) = if is_transition {
            (
                TRANSITION_ACTION,
                &[TRANSITION_STEP],
                ActionOptions::default(),
            )
        } else {
            let act = &state.actions[action_index];
            (act.name(), steps_of(act), state.options_of(action_index))
        };
        if m.rt.action.as_ref().is_none_or(|a| a.index != action_index) {
            m.rt.action = Some(ActionMeta {
                name: action_name.to_owned(),
                start_ms: now,
                index: action_index,
                failed: false,
                consumed_retries: 0,
                last_retry_ms: 0,
            });
        }
        let step_name = match &m.rt.step {
            Some(step)
                if m.rt.action.as_ref().is_some_and(|a| a.name == action_name)
                    && step.status == STATUS_COMPLETED =>
            {
                let at = steps.iter().position(|n| *n == step.name);
                steps[at.map_or(0, |i| (i + 1).min(steps.len() - 1))]
            }
            Some(step) if steps.contains(&step.name.as_str()) => steps
                .iter()
                .find(|n| **n == step.name)
                .copied()
                .unwrap_or(steps[0]),
            _ => steps[0],
        };
        let Some(action) = m.rt.action.clone() else {
            return Some(false);
        };

        if let Some(timeout) = options.timeout_ms
            && now.saturating_sub(action.start_ms) >= timeout
        {
            if let Some(a) = &mut m.rt.action {
                a.failed = true;
            }
            m.rt.step = Some(StepMeta {
                name: step_name.to_owned(),
                start_ms: now,
                status: STATUS_TIMED_OUT.to_owned(),
            });
            return self.fail_job(m, "Action timed out", None, now, claim_progress);
        }
        if action.consumed_retries > 0
            && action.last_retry_ms > 0
            && options
                .backoff
                .wait_ms(action.consumed_retries, options.delay_ms)
                > now.saturating_sub(action.last_retry_ms)
        {
            return Some(false);
        }

        let step_start = match &m.rt.step {
            Some(step) if step.name == step_name && step.status != STATUS_COMPLETED => {
                step.start_ms
            }
            _ => now,
        };
        m.rt.info_conditions = None;
        let repeatable = is_transition || is_repeatable(&state.actions[action_index], step_name);
        if !repeatable {
            // A step that must not run twice was started and the node went down before it
            // could record the result.
            if m.rt
                .step
                .as_ref()
                .is_some_and(|s| s.name == step_name && s.status == STATUS_STARTING)
            {
                if let Some(a) = &mut m.rt.action {
                    a.failed = true;
                }
                m.rt.info = "Previous action was not able to update IndexMetaData.".to_owned();
                m.rt.info_cause = None;
                m.rt.retry_failed = true;
                m.rt.disabled = true;
                if !claim_progress(m, false) {
                    return None;
                }
                self.publish_error(m, policy, now);
                return Some(false);
            }
            // Written before the step runs: a restart in the middle finds the mark, and a
            // rejected or failed claim aborts the action before any side effect.
            m.rt.step = Some(StepMeta {
                name: step_name.to_owned(),
                start_ms: step_start,
                status: STATUS_STARTING.to_owned(),
            });
            if !claim_progress(m, true) {
                return None;
            }
        } else if !is_transition && !claim_progress(m, false) {
            return None;
        }
        let outcome = if is_transition {
            self.transition_step(m, &state.transitions, &metrics, now, step_start)
        } else {
            self.action_step(m, &state.actions[action_index], step_name, &metrics, now)
        };
        let status = match &outcome {
            Outcome::Completed(_) | Outcome::Deleted => STATUS_COMPLETED,
            Outcome::NotMet(_) => STATUS_NOT_MET,
            Outcome::Failed(..) => STATUS_FAILED,
        };
        m.rt.step = Some(StepMeta {
            name: step_name.to_owned(),
            start_ms: step_start,
            status: status.to_owned(),
        });
        m.rt.info_cause = None;
        match outcome {
            Outcome::Completed(message) | Outcome::NotMet(message) => m.rt.info = message,
            Outcome::Deleted => return Some(true),
            Outcome::Failed(message, cause) => {
                m.rt.info = message;
                m.rt.info_cause = cause;
                let exhausted =
                    m.rt.action
                        .as_ref()
                        .is_none_or(|a| a.consumed_retries >= options.retry_count);
                if exhausted {
                    if let Some(a) = &mut m.rt.action {
                        a.failed = true;
                    }
                    m.rt.retry_failed = true;
                    m.rt.disabled = true;
                    if !claim_progress(m, false) {
                        return None;
                    }
                    self.publish_error(m, policy, now);
                } else if let Some(a) = &mut m.rt.action {
                    a.consumed_retries += 1;
                    a.last_retry_ms = now;
                }
            }
        }
        Some(false)
    }

    fn initialise(
        &self,
        m: &mut ManagedIndex,
        policy: Option<&IsmPolicy>,
        metrics: &IndexMetrics,
        now: u64,
    ) {
        m.rt.initialized = true;
        m.rt.index_uuid = metrics.index_uuid.clone();
        m.rt.created_at_ms = if metrics.created_at_ms > 0 {
            metrics.created_at_ms
        } else {
            now.saturating_sub(metrics.index_age_ms)
        };
        match policy {
            Some(policy) => {
                m.rt.policy_seq_no = policy.seq_no;
                m.rt.policy_primary_term = policy.primary_term;
                if m.rt.state_name.is_empty() {
                    m.rt.state_name = policy.default_state.clone();
                }
                m.rt.state_start_ms = now;
                m.rt.info = format!("Successfully initialized policy: {}", policy.policy_id);
            }
            None => {
                m.rt.retry_failed = true;
                m.rt.disabled = true;
                m.rt.info = format!("Fail to load policy: {}", m.policy_id);
            }
        }
    }

    fn fail_job(
        &self,
        m: &mut ManagedIndex,
        message: &str,
        cause: Option<String>,
        now: u64,
        claim_progress: &mut dyn FnMut(&ManagedIndex, bool) -> bool,
    ) -> Option<bool> {
        m.rt.info = message.to_owned();
        m.rt.info_cause = cause;
        m.rt.retry_failed = true;
        m.rt.disabled = true;
        if !claim_progress(m, false) {
            return None;
        }
        let policy = self.lock_state().policies.get(&m.policy_id).cloned();
        if let Some(policy) = policy {
            self.publish_error(m, &policy, now);
        }
        Some(false)
    }

    fn publish_error(&self, m: &mut ManagedIndex, policy: &IsmPolicy, _now: u64) {
        let Some(notification) = &policy.error_notification else {
            return;
        };
        let template = notification.message_template.clone().unwrap_or_else(|| {
            "Index [{{ctx.index}}] failed in policy [{{ctx.policy_id}}]: {{ctx.info.message}}"
                .to_owned()
        });
        let message = render(&template, &m.index_name, m, &policy.policy_id);
        let destination = notification
            .channel
            .clone()
            .unwrap_or_else(|| notification.destination.clone());
        if let Err(reason) = self
            .backend
            .send_notification(&m.index_name, &destination, &message)
        {
            m.rt.error_notification = Some(reason);
        }
    }

    fn transition_step(
        &self,
        m: &mut ManagedIndex,
        transitions: &[IsmTransition],
        metrics: &IndexMetrics,
        now: u64,
        step_start: u64,
    ) -> Outcome {
        let index = m.index_name.clone();
        if transitions.is_empty() {
            m.rt.policy_completed = true;
            m.rt.disabled = true;
            return Outcome::Completed(String::new());
        }
        if transitions
            .iter()
            .any(|t| t.conditions.min_rollover_age_ms.is_some())
            && m.rt.rolled_over_at_ms.is_none()
            && metrics.rollover_age_ms.is_none()
        {
            return Outcome::Failed(
                format!(
                    "Failed to transition index as min_rollover_age condition was used, but the index has never been rolled over [index={index}]"
                ),
                None,
            );
        }
        for transition in transitions {
            let met = !transition.conditions.has_any()
                || conditions_met(self, &transition.conditions, metrics, m, now, step_start);
            if met {
                m.rt.transition_to = Some(transition.state_name.clone());
                return Outcome::Completed(format!(
                    "Transitioning to {} [index={index}]",
                    transition.state_name
                ));
            }
        }
        Outcome::NotMet(format!("Evaluating transition conditions [index={index}]"))
    }

    #[allow(clippy::too_many_lines)]
    fn action_step(
        &self,
        m: &mut ManagedIndex,
        action: &IsmAction,
        step: &str,
        metrics: &IndexMetrics,
        now: u64,
    ) -> Outcome {
        let index = m.index_name.clone();
        let target = m.target_index.clone();
        let fail = |what: String, err: String| {
            Outcome::Failed(format!("{what} [index={index}]"), Some(err))
        };
        match action {
            IsmAction::Rollover {
                min_size_bytes,
                min_doc_count,
                min_index_age_ms,
                min_primary_shard_size_bytes,
                copy_alias,
            } => {
                let alias = metrics
                    .rollover_alias
                    .clone()
                    .or_else(|| metrics.data_stream.clone());
                let Some(alias) = alias else {
                    return Outcome::Failed(
                        format!("Missing rollover_alias index setting [index={index}]"),
                        None,
                    );
                };
                // Only a rollover of the alias of this action counts, not one of another alias.
                if let Some(age) = self.backend.rollover_age_for_alias_ms(&target, &alias) {
                    m.rt.rolled_over = true;
                    m.rt.rolled_over_at_ms
                        .get_or_insert_with(|| now.saturating_sub(age));
                    return Outcome::Completed(format!(
                        "This index has already been rolled over using this alias, treating as a success [index={index}, alias={alias}]"
                    ));
                }
                if metrics.data_stream.is_none()
                    && metrics.alias_write_index.as_deref() != Some(target.as_str())
                {
                    return Outcome::Failed(
                        format!(
                            "Missing alias or not the write index when rollover [index={index}]"
                        ),
                        None,
                    );
                }
                let specified = min_size_bytes.is_some()
                    || min_doc_count.is_some()
                    || min_index_age_ms.is_some()
                    || min_primary_shard_size_bytes.is_some();
                let due = min_index_age_ms.is_some_and(|v| metrics.index_age_ms >= v)
                    || min_doc_count.is_some_and(|v| metrics.doc_count >= v)
                    || min_size_bytes.is_some_and(|v| metrics.size_bytes >= v)
                    || min_primary_shard_size_bytes
                        .is_some_and(|v| metrics.primary_shard_size_bytes >= v);
                m.rt.info_conditions = specified.then(|| {
                    rollover_conditions(
                        metrics,
                        *min_size_bytes,
                        *min_doc_count,
                        *min_index_age_ms,
                        *min_primary_shard_size_bytes,
                    )
                });
                if specified && !due {
                    return Outcome::NotMet(format!("Pending rollover of index [index={index}]"));
                }
                let expected = self
                    .backend
                    .write_index_generation(&alias)
                    .unwrap_or(metrics.write_index_generation);
                let outcome = self.execute_fenced_rollover(
                    &alias,
                    expected,
                    &rollover_job_id(&index),
                    now,
                    self.bucket_epoch.load(std::sync::atomic::Ordering::SeqCst),
                );
                match outcome {
                    RolloverFenceOutcome::RolledOver { outcome, .. } => {
                        m.rt.rolled_over = true;
                        m.rt.rolled_over_at_ms = Some(now);
                        m.rt.rolled_over_index = Some(outcome.new_index.clone());
                        if *copy_alias {
                            let _ = self
                                .backend
                                .copy_alias(&outcome.old_index, &outcome.new_index);
                        }
                        Outcome::Completed(format!(
                            "Successfully rolled over index [index={index}]"
                        ))
                    }
                    RolloverFenceOutcome::LockRejected(_) => {
                        Outcome::NotMet(format!("Pending rollover of index [index={index}]"))
                    }
                    RolloverFenceOutcome::CasConflict(conflict) => {
                        fail("Failed to rollover index".to_owned(), conflict.to_string())
                    }
                }
            }
            IsmAction::ReadOnly => match self.backend.set_read_only(&target, true) {
                Ok(()) => Outcome::Completed(format!(
                    "Successfully set index to read-only [index={index}]"
                )),
                Err(err) => fail("Failed to set index to read-only".to_owned(), err),
            },
            IsmAction::ReadWrite => match self.backend.set_read_only(&target, false) {
                Ok(()) => Outcome::Completed(format!(
                    "Successfully set index to read-write [index={index}]"
                )),
                Err(err) => fail("Failed to set index to read-write".to_owned(), err),
            },
            IsmAction::ReplicaCount { number_of_replicas } => {
                match self.backend.set_replicas(&target, *number_of_replicas) {
                    Ok(()) => Outcome::Completed(format!(
                        "Successfully set number_of_replicas to {number_of_replicas} [index={index}]"
                    )),
                    Err(err) => fail(
                        format!("Failed to set number_of_replicas to {number_of_replicas}"),
                        err,
                    ),
                }
            }
            IsmAction::ForceMerge { max_num_segments } => match step {
                "attempt_set_read_only" => match self.backend.set_read_only(&target, true) {
                    Ok(()) => Outcome::Completed(format!(
                        "Successfully set index to read-only [index={index}]"
                    )),
                    Err(err) => fail("Failed to set index to read-only".to_owned(), err),
                },
                "attempt_call_force_merge" => {
                    match self.backend.force_merge(&target, *max_num_segments) {
                        Ok(()) => Outcome::Completed(format!(
                            "Successfully called force merge [index={index}]"
                        )),
                        Err(err) => fail("Failed to start force merge".to_owned(), err),
                    }
                }
                _ => Outcome::Completed(format!(
                    "Successfully confirmed segments force merged [index={index}]"
                )),
            },
            IsmAction::Shrink { .. } => match step {
                "attempt_move_shards_step" => {
                    if let Err(err) = self.backend.check_shrink_ready(&target) {
                        return if err.contains("requires placement version [5]") {
                            Outcome::NotMet(err)
                        } else {
                            fail("Failed to prepare the shrink".to_owned(), err)
                        };
                    }
                    match self.backend.set_read_only(&target, true) {
                        Ok(()) => Outcome::Completed(
                            "Successfully initialized moving the shards to a node for a shrink action."
                                .to_owned(),
                        ),
                        Err(err) => fail("Failed to prepare the shrink".to_owned(), err),
                    }
                }
                "wait_for_move_shards_step" => {
                    Outcome::Completed("The shards successfully moved to a node.".to_owned())
                }
                "attempt_shrink_step" => {
                    let IsmAction::Shrink {
                        num_new_shards,
                        max_shard_size_bytes,
                        percentage_of_source_shards,
                        target_index_name_template,
                    } = action
                    else {
                        return Outcome::Completed(String::new());
                    };
                    let request = super::ShrinkRequest {
                        num_new_shards: *num_new_shards,
                        max_shard_size_bytes: *max_shard_size_bytes,
                        percentage_of_source_shards: *percentage_of_source_shards,
                        target_index_name_template: target_index_name_template.clone(),
                    };
                    match self.backend.shrink(&target, &request) {
                        Ok(new_index) => {
                            m.rt.shrink_target = Some(new_index.clone());
                            Outcome::Completed(format!(
                                "Shrink started. {new_index} currently being populated."
                            ))
                        }
                        Err(err) if err.contains("requires placement version [5]") => {
                            Outcome::NotMet(err)
                        }
                        Err(err) => Outcome::Failed(err, None),
                    }
                }
                _ => {
                    if let Some(new_index) = m.rt.shrink_target.take()
                        && new_index != m.target_index
                    {
                        m.target_index = new_index;
                    }
                    Outcome::Completed(format!("Shrink finished [index={index}]"))
                }
            },
            IsmAction::Open => match self.backend.open_index(&target) {
                Ok(()) => Outcome::Completed(format!("Successfully opened index [index={index}]")),
                Err(err) => fail("Failed to open index".to_owned(), err),
            },
            IsmAction::Close => match self.backend.close_index(&target) {
                Ok(()) => Outcome::Completed(format!("Successfully closed index [index={index}]")),
                Err(err) => fail("Failed to close index".to_owned(), err),
            },
            IsmAction::Delete => match self.backend.delete_index(&target) {
                Ok(()) => Outcome::Deleted,
                Err(err) => fail("Failed to delete index".to_owned(), err),
            },
            IsmAction::Snapshot {
                repository,
                snapshot,
            } => {
                if step == "attempt_snapshot" {
                    let name = format!(
                        "{}-{now}",
                        render(snapshot, &index, m, &m.policy_id.clone())
                    );
                    match self.backend.take_snapshot(&target, repository, &name) {
                        Ok(()) => {
                            m.rt.snapshot_name = Some(name);
                            Outcome::Completed(format!(
                                "Successfully started snapshot [index={index}]"
                            ))
                        }
                        Err(err) => fail("Failed to create snapshot".to_owned(), err),
                    }
                } else {
                    Outcome::Completed(format!("Successfully created snapshot [index={index}]"))
                }
            }
            IsmAction::Notification {
                destination,
                message_template,
                ..
            } => {
                let message = render(message_template, &index, m, &m.policy_id.clone());
                match self
                    .backend
                    .send_notification(&target, destination, &message)
                {
                    Ok(()) => Outcome::Completed(format!(
                        "Successfully sent notification [index={index}]"
                    )),
                    Err(err) => fail("Failed to send notification".to_owned(), err),
                }
            }
            IsmAction::Allocation {
                require,
                include,
                exclude,
                wait_for,
            } => {
                let allocation = super::AllocationSettings {
                    require: require.clone(),
                    include: include.clone(),
                    exclude: exclude.clone(),
                    wait_for: wait_for.clone(),
                };
                match self.backend.apply_allocation(&target, &allocation) {
                    Ok(()) => Outcome::Completed(format!(
                        "Successfully updated allocation setting [index={index}]"
                    )),
                    Err(err) => fail("Failed to update allocation setting".to_owned(), err),
                }
            }
            IsmAction::IndexPriority { priority } => {
                match self.backend.set_index_priority(&target, *priority) {
                    Ok(()) => Outcome::Completed(format!(
                        "Successfully set index priority to {priority} [index={index}]"
                    )),
                    Err(err) => fail(format!("Failed to set index priority to {priority}"), err),
                }
            }
            IsmAction::Alias { actions } => {
                let ops: &[AliasOp] = actions;
                match self.backend.apply_alias_ops(&target, ops) {
                    Ok(()) => {
                        Outcome::Completed(format!("Successfully updated alias [index={index}]"))
                    }
                    Err(err) => fail("Failed to update alias".to_owned(), err),
                }
            }
        }
    }

    /// `_explain` in the format of OpenSearch for the indices matching `pattern` (comma
    /// separated names and wildcards; everything that is managed when `None`).
    pub(super) fn native_explain(&self, pattern: Option<&str>) -> JsonValue {
        self.native_explain_with_options(pattern, false, false)
            .unwrap_or_else(|_| {
                let mut root = JsonValue::object();
                root.insert("total_managed_indices", JsonValue::u64(0));
                root
            })
    }

    pub(crate) fn native_explain_with_options(
        &self,
        pattern: Option<&str>,
        show_policy: bool,
        validate_action: bool,
    ) -> Result<JsonValue, String> {
        let st = self.lock_state();
        let patterns: Vec<&str> = pattern
            .map(|p| {
                p.split(',')
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let names: Vec<String> = if patterns.is_empty() {
            st.managed.keys().cloned().collect()
        } else {
            let mut found: Vec<String> = Vec::new();
            for p in &patterns {
                if p.contains('*') {
                    for name in st
                        .managed
                        .keys()
                        .cloned()
                        .chain(self.backend.list_indices())
                    {
                        if crate::ism::policy::glob_matches(p, &name) && !found.contains(&name) {
                            found.push(name);
                        }
                    }
                } else {
                    if !st.managed.contains_key(*p) && self.backend.metrics(p).is_none() {
                        return Err("Validation Failed: 1: no documents to get;".to_owned());
                    }
                    if !found.iter().any(|n| n == p) {
                        found.push((*p).to_owned());
                    }
                }
            }
            found
        };
        let mut root = JsonValue::object();
        let mut managed_count = 0u64;
        for name in names {
            let mut entry = match st.managed.get(&name) {
                Some(m) => {
                    managed_count += 1;
                    self.native_entry(&st, m, show_policy)
                }
                None => {
                    if patterns.is_empty() {
                        continue;
                    }
                    let mut e = JsonValue::object();
                    e.insert(
                        "index.plugins.index_state_management.policy_id",
                        JsonValue::Null,
                    );
                    e.insert(
                        "index.opendistro.index_state_management.policy_id",
                        JsonValue::Null,
                    );
                    e.insert("enabled", JsonValue::Null);
                    e
                }
            };
            if validate_action {
                let mut v = JsonValue::object();
                v.insert(
                    "validation_message",
                    JsonValue::string("Starting Validation"),
                );
                v.insert("validation_status", JsonValue::string("passed"));
                entry.insert("validate", v);
            }
            root.insert(name, entry);
        }
        root.insert("total_managed_indices", JsonValue::u64(managed_count));
        Ok(root)
    }

    pub(crate) fn explain_with_options(
        &self,
        index: Option<&str>,
        show_policy: bool,
        validate_action: bool,
    ) -> Result<JsonValue, String> {
        if self.is_native() {
            return self.native_explain_with_options(index, show_policy, validate_action);
        }
        Ok(self.explain_json(index))
    }

    fn native_entry(&self, st: &EngineState, m: &ManagedIndex, show_policy: bool) -> JsonValue {
        let rt = &m.rt;
        let mut e = JsonValue::object();
        e.insert(
            "index.plugins.index_state_management.policy_id",
            JsonValue::string(&m.policy_id),
        );
        e.insert(
            "index.opendistro.index_state_management.policy_id",
            JsonValue::string(&m.policy_id),
        );
        e.insert("index", JsonValue::string(&m.index_name));
        let uuid = if rt.index_uuid.is_empty() {
            self.backend
                .metrics(&m.target_index)
                .map(|x| x.index_uuid)
                .unwrap_or_default()
        } else {
            rt.index_uuid.clone()
        };
        e.insert("index_uuid", JsonValue::string(uuid));
        e.insert("policy_id", JsonValue::string(&m.policy_id));
        if rt.initialized {
            let policy = st.policies.get(&m.policy_id);
            e.insert(
                "policy_seq_no",
                JsonValue::u64(policy.map_or(rt.policy_seq_no, |p| p.seq_no)),
            );
            e.insert(
                "policy_primary_term",
                JsonValue::u64(policy.map_or(rt.policy_primary_term, |p| p.primary_term)),
            );
            e.insert("rolled_over", JsonValue::Bool(rt.rolled_over));
            if let Some(name) = &rt.rolled_over_index {
                e.insert("rolled_over_index_name", JsonValue::string(name));
            }
            e.insert("index_creation_date", JsonValue::u64(rt.created_at_ms));
            if !rt.state_name.is_empty() {
                let mut s = JsonValue::object();
                s.insert("name", JsonValue::string(&rt.state_name));
                s.insert("start_time", JsonValue::u64(rt.state_start_ms));
                e.insert("state", s);
            }
            if let Some(a) = &rt.action {
                let mut x = JsonValue::object();
                x.insert("name", JsonValue::string(&a.name));
                x.insert("start_time", JsonValue::u64(a.start_ms));
                // OpenSearch numbers the implicit transition action -1.
                x.insert(
                    "index",
                    if a.name == TRANSITION_ACTION {
                        JsonValue::i64(-1)
                    } else {
                        JsonValue::u64(a.index as u64)
                    },
                );
                x.insert("failed", JsonValue::Bool(a.failed));
                x.insert(
                    "consumed_retries",
                    JsonValue::u64(u64::from(a.consumed_retries)),
                );
                x.insert("last_retry_time", JsonValue::u64(a.last_retry_ms));
                e.insert("action", x);
            }
            if let Some(step) = &rt.step {
                let mut x = JsonValue::object();
                x.insert("name", JsonValue::string(&step.name));
                x.insert("start_time", JsonValue::u64(step.start_ms));
                x.insert("step_status", JsonValue::string(&step.status));
                e.insert("step", x);
            }
            if let Some(t) = &rt.transition_to {
                e.insert("transition_to", JsonValue::string(t));
            }
            if rt.policy_completed {
                e.insert("policy_completed", JsonValue::Bool(true));
            }
            let mut retry = JsonValue::object();
            // OpenSearch reports an action that ran out of retries on the action only.
            let action_failed = rt.action.as_ref().is_some_and(|a| a.failed);
            retry.insert("failed", JsonValue::Bool(rt.retry_failed && !action_failed));
            retry.insert("consumed_retries", JsonValue::u64(0));
            e.insert("retry_info", retry);
            let mut info = JsonValue::object();
            if !rt.info.is_empty() {
                info.insert("message", JsonValue::string(&rt.info));
            }
            if let Some(text) = &rt.error_notification {
                info.insert("error_notification", JsonValue::string(text));
            }
            if let Some(cause) = &rt.info_cause {
                info.insert("cause", JsonValue::string(cause));
            }
            if let Some(conditions) = &rt.info_conditions {
                info.insert("conditions", conditions.clone());
            }
            e.insert("info", info);
            if show_policy && let Some(policy) = policy {
                e.insert("policy", policy.to_policy_json());
            }
        }
        e.insert("enabled", JsonValue::Bool(!rt.disabled));
        e
    }
}
