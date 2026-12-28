//! Execution of snapshot management policies: creation and deletion fire on their schedules,
//! failures are retried and recorded, and `_explain` reports the state of both workflows.

use super::{ManagedSmRecord, SmEngine, SmPolicy, SmSchedule};
use crate::snapshot::SnapshotState;

const RETRY_PAUSE_MS: u64 = 60_000;
const MAX_RETRIES: u32 = 3;
const HISTORY_LIMIT: usize = 10_000;
/// Upper bound for an `IN_PROGRESS` snapshot when the policy sets no `creation.time_limit`,
/// so a stuck snapshot never blocks a policy indefinitely.
const DEFAULT_IN_PROGRESS_LIMIT_MS: u64 = 24 * 60 * 60 * 1_000;

/// One snapshot as the host lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmSnapshotInfo {
    /// Snapshot name.
    pub name: String,
    /// Start time in Unix epoch milliseconds.
    pub start_ms: u64,
    /// Current lifecycle state of the snapshot.
    pub state: SnapshotState,
    /// Value of `metadata.sm_policy` on the snapshot manifest, when present.
    pub sm_policy: Option<String>,
}

/// What the snapshot runner needs from the node.
pub trait SmHost {
    /// Takes a snapshot and returns when it is complete.
    ///
    /// # Errors
    ///
    /// Returns the reason when the snapshot cannot be taken.
    fn create_snapshot(
        &self,
        repository: &str,
        name: &str,
        indices: &str,
        include_global_state: bool,
        metadata_json: Option<&str>,
    ) -> Result<(), String>;

    /// Reads one snapshot by exact name without failing on unrelated corrupt manifests.
    ///
    /// # Errors
    ///
    /// Returns the reason when the snapshot or repository cannot be read.
    fn get_snapshot(&self, repository: &str, name: &str) -> Result<Option<SmSnapshotInfo>, String> {
        Ok(self
            .list_snapshots(repository)?
            .into_iter()
            .find(|s| s.name == name))
    }

    /// Lists the snapshots of a repository.
    ///
    /// # Errors
    ///
    /// Returns the reason when the repository cannot be read.
    fn list_snapshots(&self, repository: &str) -> Result<Vec<SmSnapshotInfo>, String>;

    /// Deletes snapshots.
    ///
    /// # Errors
    ///
    /// Returns the reason when a snapshot cannot be deleted.
    fn delete_snapshots(&self, repository: &str, names: &[String]) -> Result<(), String>;

    /// Offset of `zone` from UTC in milliseconds at `epoch_ms`.
    fn zone_offset_ms(&self, zone: &str, epoch_ms: u64) -> Option<i64>;
}

/// Outcome of one runner round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmRunReport {
    /// Workflows that fired.
    pub fired: usize,
    /// Whether durable state changed.
    pub changed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Exec {
    status: String,
    start_ms: u64,
    end_ms: Option<u64>,
    message: String,
    cause: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Flow {
    trigger_ms: Option<u64>,
    retries: u32,
    retry_at_ms: u64,
    latest: Option<Exec>,
    /// Snapshot name claimed before calling create so a new manager never duplicates a trigger.
    pending_name: Option<String>,
}

impl Flow {
    fn to_json(&self) -> serde_json::Value {
        let latest = self.latest.as_ref().map(|e| {
            serde_json::json!({"status": e.status, "start_ms": e.start_ms, "end_ms": e.end_ms,
                "message": e.message, "cause": e.cause})
        });
        let mut obj = serde_json::json!({"trigger_ms": self.trigger_ms, "retries": self.retries,
            "retry_at_ms": self.retry_at_ms, "latest": latest});
        if let Some(name) = &self.pending_name {
            obj["pending_name"] = serde_json::json!(name);
        }
        obj
    }

    fn from_json(v: &serde_json::Value) -> Self {
        Self {
            trigger_ms: v.get("trigger_ms").and_then(serde_json::Value::as_u64),
            retries: v
                .get("retries")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u32,
            retry_at_ms: v
                .get("retry_at_ms")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            latest: v.get("latest").filter(|l| l.is_object()).map(|l| Exec {
                status: l["status"].as_str().unwrap_or_default().to_owned(),
                start_ms: l["start_ms"].as_u64().unwrap_or(0),
                end_ms: l["end_ms"].as_u64(),
                message: l["message"].as_str().unwrap_or_default().to_owned(),
                cause: l["cause"].as_str().map(str::to_owned),
            }),
            pending_name: v["pending_name"].as_str().map(str::to_owned),
        }
    }

    fn explain(&self, start_state: &str, enabled: bool) -> serde_json::Value {
        let mut o = serde_json::Map::new();
        o.insert(
            "current_state".to_owned(),
            serde_json::Value::from(if enabled { start_state } else { "STOPPED" }),
        );
        if let Some(t) = self.trigger_ms {
            o.insert("trigger".to_owned(), serde_json::json!({ "time": t }));
        }
        if self.retries > 0 {
            o.insert(
                "retry".to_owned(),
                serde_json::json!({ "count": MAX_RETRIES.saturating_sub(self.retries) }),
            );
        }
        if let Some(e) = &self.latest {
            let mut info = serde_json::Map::new();
            info.insert(
                "message".to_owned(),
                serde_json::Value::from(e.message.clone()),
            );
            if let Some(c) = &e.cause {
                info.insert("cause".to_owned(), serde_json::Value::from(c.clone()));
            }
            let mut latest = serde_json::Map::new();
            latest.insert(
                "status".to_owned(),
                serde_json::Value::from(e.status.clone()),
            );
            latest.insert("start_time".to_owned(), serde_json::Value::from(e.start_ms));
            if let Some(end) = e.end_ms {
                latest.insert("end_time".to_owned(), serde_json::Value::from(end));
            }
            latest.insert("info".to_owned(), serde_json::Value::Object(info));
            o.insert(
                "latest_execution".to_owned(),
                serde_json::Value::Object(latest),
            );
        }
        serde_json::Value::Object(o)
    }
}

/// Runtime metadata of one policy.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct SmRuntime {
    creation: Flow,
    deletion: Flow,
    counter: u64,
}

impl SmRuntime {
    pub(super) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"creation": self.creation.to_json(),
            "deletion": self.deletion.to_json(), "counter": self.counter})
    }

    pub(super) fn from_json(v: &serde_json::Value) -> Self {
        Self {
            creation: v.get("creation").map(Flow::from_json).unwrap_or_default(),
            deletion: v.get("deletion").map(Flow::from_json).unwrap_or_default(),
            counter: v
                .get("counter")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        }
    }
}

const fn days_to_civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Formats `local_ms` (already shifted into the wanted time zone) with a Java date pattern.
#[must_use]
pub fn format_java_date(pattern: &str, local_ms: i64) -> String {
    let ms = local_ms.max(0) as u64;
    let secs = ms / 1000;
    let days = (secs / 86_400) as i64;
    let (year, month, day) = days_to_civil(days);
    let hour = (secs / 3600) % 24;
    let minute = (secs / 60) % 60;
    let second = secs % 60;
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' {
            i += 1;
            if chars.get(i) == Some(&'\'') {
                out.push('\'');
                i += 1;
                continue;
            }
            while i < chars.len() && chars[i] != '\'' {
                out.push(chars[i]);
                i += 1;
            }
            i += 1;
            continue;
        }
        let mut run = 1;
        while chars.get(i + run) == Some(&c) {
            run += 1;
        }
        let number = |value: u64, width: usize| format!("{value:0width$}");
        match c {
            'y' | 'u' => {
                if run == 2 {
                    out.push_str(&number(year.unsigned_abs() % 100, 2));
                } else {
                    out.push_str(&number(year.unsigned_abs(), run));
                }
            }
            'M' => out.push_str(&number(u64::from(month), run)),
            'd' => out.push_str(&number(u64::from(day), run)),
            'H' => out.push_str(&number(hour, run)),
            'm' => out.push_str(&number(minute, run)),
            's' => out.push_str(&number(second, run)),
            'S' => out.push_str(&number(ms % 1000, run.min(3))),
            _ => out.extend(std::iter::repeat_n(c, run)),
        }
        i += run;
    }
    out
}

fn fnv(text: &str, salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ salt;
    for byte in text.bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn random_suffix(name: &str, now: u64, counter: u64) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut h = fnv(name, now ^ counter.rotate_left(17));
    let mut out = String::with_capacity(8);
    for _ in 0..8 {
        out.push(ALPHABET[(h % ALPHABET.len() as u64) as usize] as char);
        h = h.rotate_left(7).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (h >> 31);
    }
    out
}

/// Merges `snapshot_config.metadata` with `sm_policy: <policy.name>`; `sm_policy` always wins.
pub(super) fn snapshot_metadata(policy: &SmPolicy) -> String {
    let mut map = policy
        .extra
        .metadata_json
        .as_deref()
        .and_then(|raw| {
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw).ok()
        })
        .unwrap_or_default();
    map.insert(
        "sm_policy".to_owned(),
        serde_json::Value::String(policy.name.clone()),
    );
    serde_json::Value::Object(map).to_string()
}

fn consume_lit(rem: &mut &str, ch: char) -> bool {
    let lower: String = ch.to_lowercase().collect();
    if let Some(rest) = rem.strip_prefix(&lower) {
        *rem = rest;
        true
    } else {
        false
    }
}

fn consume_digits(rem: &mut &str, width: usize) -> Option<u64> {
    if rem.len() < width || !rem.as_bytes()[..width].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let val = rem[..width].parse::<u64>().ok()?;
    *rem = &rem[width..];
    Some(val)
}

fn consume_num(rem: &mut &str, width: usize, min: u64, max: u64) -> bool {
    if width == 1
        && rem.len() >= 2
        && rem.as_bytes()[..2].iter().all(u8::is_ascii_digit)
        && let Ok(val) = rem[..2].parse::<u64>()
        && (10..=max).contains(&val)
    {
        *rem = &rem[2..];
        return true;
    }
    consume_digits(rem, width).is_some_and(|v| (min..=max).contains(&v))
}

fn strict_matches_date_and_suffix(pattern: &str, rest: &str) -> bool {
    let Some((mut rem, suffix)) = rest.rsplit_once('-') else {
        return false;
    };
    if suffix.len() != 8
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return false;
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' {
            i += 1;
            if chars.get(i) == Some(&'\'') {
                if !consume_lit(&mut rem, '\'') {
                    return false;
                }
                i += 1;
                continue;
            }
            while i < chars.len() && chars[i] != '\'' {
                if !consume_lit(&mut rem, chars[i]) {
                    return false;
                }
                i += 1;
            }
            if i >= chars.len() {
                return false;
            }
            i += 1;
            continue;
        }
        let mut run = 1;
        while chars.get(i + run) == Some(&c) {
            run += 1;
        }
        let ok = match c {
            'y' | 'u' => consume_digits(&mut rem, if run == 2 { 2 } else { run }).is_some(),
            'M' => consume_num(&mut rem, run, 1, 12),
            'd' => consume_num(&mut rem, run, 1, 31),
            'H' => consume_num(&mut rem, run, 0, 23),
            'm' | 's' => consume_num(&mut rem, run, 0, 59),
            'S' => consume_digits(&mut rem, run.min(3)).is_some(),
            c if c.is_ascii_alphabetic() => false,
            other => (0..run).all(|_| consume_lit(&mut rem, other)),
        };
        if !ok {
            return false;
        }
        i += run;
    }
    rem.is_empty()
}

/// Returns whether `snap` belongs to `policy`.
///
/// Snapshots carrying `metadata.sm_policy` are matched strictly by that field.
/// Older snapshots without it are accepted only when recorded in `history` or when
/// the remainder after `<policy>-` strictly matches the policy's date format and
/// 8-character `[a-z0-9]` random suffix.
fn is_owned_by_policy(policy: &SmPolicy, history: &[(String, u64)], snap: &SmSnapshotInfo) -> bool {
    if let Some(owner) = snap.sm_policy.as_deref() {
        return owner == policy.name;
    }
    if history.iter().any(|(n, _)| n == &snap.name) {
        return true;
    }
    let Some(rest) = snap.name.strip_prefix(&format!("{}-", policy.name)) else {
        return false;
    };
    let pattern = policy
        .extra
        .date_format
        .as_deref()
        .unwrap_or("yyyy-MM-dd'T'HH:mm:ss");
    strict_matches_date_and_suffix(pattern, rest)
}

fn creation_schedule(policy: &SmPolicy) -> SmSchedule {
    policy.extra.creation.clone().unwrap_or(SmSchedule {
        cron: None,
        interval_ms: Some(policy.interval_ms),
        start_ms: policy.last_updated_time_ms,
    })
}

fn deletion_schedule(policy: &SmPolicy) -> SmSchedule {
    policy
        .extra
        .deletion
        .clone()
        .unwrap_or_else(|| creation_schedule(policy))
}

fn offset_of<'a>(host: &'a dyn SmHost, schedule: &'a SmSchedule) -> impl Fn(u64) -> i64 + 'a {
    move |at| {
        schedule
            .cron
            .as_ref()
            .and_then(|(_, zone)| host.zone_offset_ms(zone, at))
            .unwrap_or(0)
    }
}

impl SmEngine {
    /// Whether any policy is enabled; an idle node skips the runner.
    #[must_use]
    pub fn has_active_policies(&self) -> bool {
        self.policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|r| r.policy.enabled)
    }

    /// Fires the workflows that are due at `now_ms`.
    pub fn run_due(&self, now_ms: u64, host: &dyn SmHost) -> SmRunReport {
        self.run_due_with_commit(now_ms, host, &crate::router::DirectCommit)
    }

    /// Like [`Self::run_due`], running snapshot creation and deletion outside `commit` so the
    /// plugin writer gate is held only around claims and state updates.
    pub fn run_due_with_commit(
        &self,
        now_ms: u64,
        host: &dyn SmHost,
        commit: &dyn crate::router::CommitGate,
    ) -> SmRunReport {
        let names: Vec<String> = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(_, r)| r.policy.enabled)
            .map(|(n, _)| n.clone())
            .collect();
        let mut report = SmRunReport::default();
        for name in names {
            self.run_workflow(&name, false, now_ms, host, commit, &mut report);
            self.run_workflow(&name, true, now_ms, host, commit, &mut report);
        }
        report
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_outcome(
        flow: &mut Flow,
        history: &mut Vec<(String, u64)>,
        is_del: bool,
        targets: &[String],
        trigger: u64,
        now: u64,
        next: Option<u64>,
        outcome: Result<&str, String>,
    ) -> (bool, usize) {
        let (status, end_ms, message, cause, result) = match outcome {
            Ok(st) => {
                flow.pending_name = None;
                flow.retries = 0;
                flow.trigger_ms = next;
                let (created, deleted, msg) = if is_del {
                    history.retain(|(n, _)| !targets.contains(n));
                    let m = if targets.is_empty() {
                        "No snapshots to delete.".to_owned()
                    } else {
                        format!("Snapshots {targets:?} have been deleted.")
                    };
                    (false, targets.len(), m)
                } else {
                    history.push((targets[0].clone(), now));
                    if history.len() > HISTORY_LIMIT {
                        history.remove(0);
                    }
                    let verb = if st == "PARTIAL" {
                        "completed partially"
                    } else {
                        "has been created"
                    };
                    (true, 0, format!("Snapshot {} {verb}.", targets[0]))
                };
                (st, Some(now), msg, None, (created, deleted))
            }
            Err(cause) => {
                flow.retries += 1;
                let exhausted = flow.retries > MAX_RETRIES;
                let msg = if is_del {
                    "Caught exception while deleting snapshots.".to_owned()
                } else {
                    format!("Caught exception while creating snapshot {}.", targets[0])
                };
                if exhausted {
                    flow.pending_name = None;
                    flow.retries = 0;
                    flow.trigger_ms = next;
                } else {
                    flow.retry_at_ms = now + RETRY_PAUSE_MS;
                }
                let st = if exhausted { "FAILED" } else { "RETRYING" };
                (st, exhausted.then_some(now), msg, Some(cause), (false, 0))
            }
        };
        flow.latest = Some(Exec {
            status: status.to_owned(),
            start_ms: trigger,
            end_ms,
            message,
            cause,
        });
        result
    }

    fn cas_update(
        &self,
        name: &str,
        expected: &(SmPolicy, SmRuntime, Vec<(String, u64)>),
        next_rt: &SmRuntime,
        hist_delta: (Option<&[(String, u64)]>, bool, usize),
        commit: &dyn crate::router::CommitGate,
        report: &mut SmRunReport,
    ) -> bool {
        let (next_history, created, deleted) = hist_delta;
        let hist_changed = next_history.is_some_and(|h| h != expected.2.as_slice());
        if *next_rt == expected.1 && !hist_changed && !created && deleted == 0 {
            return false;
        }
        let ok = matches!(
            commit.commit(Box::new(|| {
                let mut guard = self
                    .policies
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(rec) = guard.get_mut(name) else {
                    return false;
                };
                if !rec.policy.enabled
                    || rec.policy != expected.0
                    || rec.rt != expected.1
                    || rec.history != expected.2
                {
                    return false;
                }
                if let Some(h) = next_history {
                    rec.history = h.to_vec();
                }
                rec.deleted_count += deleted;
                if created {
                    rec.last_creation_status = "CREATED".to_owned();
                }
                if deleted > 0 {
                    rec.last_deletion_status = "DELETED".to_owned();
                }
                rec.rt = next_rt.clone();
                true
            })),
            Ok(true)
        );
        report.changed |= ok;
        ok
    }

    /// Runs either creation (`is_del == false`) or deletion (`is_del == true`) for `name`,
    /// re-checking policy equality, enabled flag, and due trigger under the gate before calling
    /// the repository outside the gate.
    fn run_workflow(
        &self,
        name: &str,
        is_del: bool,
        now: u64,
        host: &dyn SmHost,
        commit: &dyn crate::router::CommitGate,
        report: &mut SmRunReport,
    ) {
        let read_rec = || {
            let guard = self
                .policies
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(name)
                .filter(|r| r.policy.enabled && (!is_del || r.policy.extra.has_deletion))
                .map(|r| (r.policy.clone(), r.rt.clone(), r.history.clone()))
        };
        let mut expected = None;
        if commit
            .read_under_gate(Box::new(|| expected = read_rec()))
            .is_err()
        {
            return;
        }
        let Some(expected) = expected else {
            return;
        };
        let policy = &expected.0;
        let _acting = crate::job_user::act_as(policy.extra.user.as_ref());
        let sched = if is_del {
            deletion_schedule(policy)
        } else {
            creation_schedule(policy)
        };
        let offset = offset_of(host, &sched);
        let mut rt = expected.1.clone();
        let mut history = expected.2.clone();
        let cur = if is_del {
            &expected.1.deletion
        } else {
            &expected.1.creation
        };
        let Some(trigger) = cur.trigger_ms else {
            let flow = if is_del {
                &mut rt.deletion
            } else {
                &mut rt.creation
            };
            flow.trigger_ms = sched.next_after(now, &offset);
            self.cas_update(name, &expected, &rt, (None, false, 0), commit, report);
            return;
        };
        if now < trigger || now < cur.retry_at_ms {
            return;
        }
        let next = sched.next_after(now.max(trigger), &offset);
        if is_del {
            let targets = match self.expired_snapshots(policy, &history, now, host) {
                Ok(v) if !v.is_empty() => v,
                res => {
                    report.fired += 1;
                    let (c, d) = Self::apply_outcome(
                        &mut rt.deletion,
                        &mut history,
                        true,
                        &[],
                        trigger,
                        now,
                        next,
                        res.map(|_| "SUCCESS"),
                    );
                    self.cas_update(name, &expected, &rt, (None, c, d), commit, report);
                    return;
                }
            };
            let mut still_same = false;
            if commit
                .read_under_gate(Box::new(|| {
                    still_same = read_rec().as_ref() == Some(&expected)
                }))
                .is_err()
                || !still_same
            {
                return;
            }
            report.fired += 1;
            let mut extra_deleted = 0;
            let res = match host.delete_snapshots(&policy.repository, &targets) {
                Ok(()) => Ok("SUCCESS"),
                Err(err) => {
                    // Best-effort relist after partial failure; the next run reconciles if this fails.
                    if let Ok(after) = host.list_snapshots(&policy.repository) {
                        let gone: Vec<String> = targets
                            .iter()
                            .filter(|t| {
                                after.iter().all(|s| {
                                    s.name != **t || !is_owned_by_policy(policy, &history, s)
                                })
                            })
                            .cloned()
                            .collect();
                        history.retain(|(n, _)| !gone.contains(n));
                        extra_deleted = gone.len();
                        if extra_deleted == targets.len() {
                            Ok("SUCCESS")
                        } else {
                            Err(err)
                        }
                    } else {
                        Err(err)
                    }
                }
            };
            let (_, d) = Self::apply_outcome(
                &mut rt.deletion,
                &mut history,
                true,
                &targets,
                trigger,
                now,
                next,
                res,
            );
            self.cas_update(
                name,
                &expected,
                &rt,
                (Some(&history), false, extra_deleted + d),
                commit,
                report,
            );
            return;
        }
        // Creation: persist pending_name before calling create_snapshot; recover by exact lookup.
        let mut base = expected.clone();
        let target = if let Some(pending) = cur.pending_name.clone() {
            let done = match host.get_snapshot(&policy.repository, &pending) {
                Ok(Some(s)) if !is_owned_by_policy(policy, &history, &s) => Some((
                    "FAILED",
                    format!("Snapshot {pending} belongs to another policy."),
                )),
                Ok(Some(s)) if s.state == SnapshotState::InProgress => {
                    let limit = policy
                        .extra
                        .creation_time_limit
                        .as_deref()
                        .and_then(crate::snapshot::json::parse_duration_ms)
                        .unwrap_or(DEFAULT_IN_PROGRESS_LIMIT_MS);
                    if now.saturating_sub(trigger) < limit {
                        return;
                    }
                    Some((
                        "TIME_LIMIT_EXCEEDED",
                        format!("Snapshot {pending} exceeded time limit."),
                    ))
                }
                Ok(Some(s))
                    if matches!(s.state, SnapshotState::Success | SnapshotState::Partial) =>
                {
                    let st = if s.state == SnapshotState::Partial {
                        "PARTIAL"
                    } else {
                        "SUCCESS"
                    };
                    let (c, _) = Self::apply_outcome(
                        &mut rt.creation,
                        &mut history,
                        false,
                        &[pending],
                        trigger,
                        now,
                        next,
                        Ok(st),
                    );
                    self.cas_update(name, &base, &rt, (Some(&history), c, 0), commit, report);
                    return;
                }
                Ok(Some(s)) => Some((
                    "FAILED",
                    format!("Snapshot {pending} finished with state {:?}.", s.state),
                )),
                Ok(None) => None,
                Err(err) => {
                    Self::apply_outcome(
                        &mut rt.creation,
                        &mut history,
                        false,
                        &[pending],
                        trigger,
                        now,
                        next,
                        Err(err),
                    );
                    self.cas_update(name, &base, &rt, (Some(&history), false, 0), commit, report);
                    return;
                }
            };
            if let Some((status, message)) = done {
                rt.creation.pending_name = None;
                rt.creation.retries = 0;
                rt.creation.trigger_ms = next;
                rt.creation.latest = Some(Exec {
                    status: status.to_owned(),
                    start_ms: trigger,
                    end_ms: Some(now),
                    message,
                    cause: None,
                });
                self.cas_update(name, &base, &rt, (Some(&history), false, 0), commit, report);
                return;
            }
            pending
        } else {
            rt.counter = rt.counter.wrapping_add(1);
            let name_gen = self.snapshot_name(policy, now, rt.counter, host);
            rt.creation.pending_name = Some(name_gen.clone());
            if !self.cas_update(name, &base, &rt, (None, false, 0), commit, report) {
                return;
            }
            base = (policy.clone(), rt.clone(), base.2);
            name_gen
        };
        report.fired += 1;
        let metadata = snapshot_metadata(policy);
        let res = host
            .create_snapshot(
                &policy.repository,
                &target,
                &policy.extra.indices_raw,
                policy.extra.include_global_state.unwrap_or(true),
                Some(&metadata),
            )
            .map(|()| "SUCCESS");
        let (created, _) = Self::apply_outcome(
            &mut rt.creation,
            &mut history,
            false,
            &[target],
            trigger,
            now,
            next,
            res,
        );
        self.cas_update(
            name,
            &base,
            &rt,
            (Some(&history), created, 0),
            commit,
            report,
        );
    }

    fn snapshot_name(
        &self,
        policy: &SmPolicy,
        now: u64,
        counter: u64,
        host: &dyn SmHost,
    ) -> String {
        let pattern = policy
            .extra
            .date_format
            .as_deref()
            .unwrap_or("yyyy-MM-dd'T'HH:mm:ss");
        let offset = policy
            .extra
            .date_format_timezone
            .as_deref()
            .and_then(|zone| host.zone_offset_ms(zone, now))
            .unwrap_or(0);
        let date = format_java_date(pattern, now as i64 + offset).to_lowercase();
        format!(
            "{}-{date}-{}",
            policy.name,
            random_suffix(&policy.name, now, counter)
        )
    }

    fn expired_snapshots(
        &self,
        policy: &SmPolicy,
        history: &[(String, u64)],
        now: u64,
        host: &dyn SmHost,
    ) -> Result<Vec<String>, String> {
        let mut snapshots: Vec<SmSnapshotInfo> = host
            .list_snapshots(&policy.repository)?
            .into_iter()
            .filter(|s| {
                s.state != SnapshotState::InProgress && is_owned_by_policy(policy, history, s)
            })
            .collect();
        snapshots.sort_by(|a, b| a.start_ms.cmp(&b.start_ms).then(a.name.cmp(&b.name)));
        let min_count = policy.deletion.min_count.unwrap_or(1);
        let mut threshold = 0usize;
        if let Some(max_age) = policy.deletion.max_age_ms {
            let limit = now.saturating_sub(max_age);
            threshold = snapshots
                .iter()
                .rposition(|s| s.start_ms < limit)
                .map_or(0, |i| i + 1);
            if snapshots.len() - threshold < min_count {
                threshold = snapshots.len().saturating_sub(min_count);
            }
        }
        if let Some(max_count) = policy.deletion.max_count
            && snapshots.len() - threshold > max_count
        {
            threshold = snapshots.len() - max_count;
        }
        Ok(snapshots[..threshold]
            .iter()
            .map(|s| s.name.clone())
            .collect())
    }

    /// `_explain` of the named policies in the format of OpenSearch.
    ///
    /// # Errors
    ///
    /// Returns [`super::SmError::NotFound`] when a policy does not exist.
    pub fn explain_json(&self, names: &str) -> Result<String, super::SmError> {
        let guard = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut policies = Vec::new();
        for name in names.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            let Some(rec): Option<&ManagedSmRecord> = guard.get(name) else {
                continue;
            };
            let mut entry = serde_json::Map::new();
            entry.insert("name".to_owned(), serde_json::Value::from(name));
            entry.insert(
                "enabled".to_owned(),
                serde_json::Value::from(rec.policy.enabled),
            );
            if rec.policy.enabled
                || rec.rt.creation.latest.is_some()
                || rec.rt.deletion.latest.is_some()
            {
                entry.insert(
                    "creation".to_owned(),
                    rec.rt
                        .creation
                        .explain("CREATION_START", rec.policy.enabled),
                );
                if rec.policy.extra.has_deletion {
                    entry.insert(
                        "deletion".to_owned(),
                        rec.rt
                            .deletion
                            .explain("DELETION_START", rec.policy.enabled),
                    );
                }
                entry.insert(
                    "policy_seq_no".to_owned(),
                    serde_json::Value::from(rec.policy.seq_no),
                );
                entry.insert(
                    "policy_primary_term".to_owned(),
                    serde_json::Value::from(rec.policy.primary_term),
                );
            }
            policies.push(serde_json::Value::Object(entry));
        }
        Ok(serde_json::json!({ "policies": policies }).to_string())
    }

    /// Serializes policies and their progress for durable storage.
    #[must_use]
    pub fn export_state(&self) -> String {
        let guard = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut items: Vec<serde_json::Value> = guard
            .values()
            .map(|rec| {
                let body = serde_json::from_str::<serde_json::Value>(&rec.policy.to_json())
                    .ok()
                    .and_then(|v| v.get("sm_policy").cloned())
                    .unwrap_or_default();
                serde_json::json!({
                    "user": rec.policy.extra.user.as_ref().map(crate::job_user::JobUser::to_value),
                    "name": rec.policy.name,
                    "seq_no": rec.policy.seq_no,
                    "primary_term": rec.policy.primary_term,
                    "last_updated": rec.policy.last_updated_time_ms,
                    "enabled_time": rec.policy.extra.enabled_time_ms,
                    "prefix": rec.policy.snapshot_prefix,
                    "body": body.to_string(),
                    "rt": rec.rt.to_json(),
                    "history": rec.history,
                    "deleted_count": rec.deleted_count,
                })
            })
            .collect();
        for (raw_item, _) in self
            .unreadable_policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
        {
            items.push(raw_item.clone());
        }
        serde_json::json!({ "policies": items }).to_string()
    }

    /// Replaces all policies with state produced by [`Self::export_state`].
    ///
    /// # Errors
    ///
    /// Returns a message when the state envelope itself cannot be read; nothing changes then.
    /// Individual unreadable policies are kept raw and logged as warnings.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root: serde_json::Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let mut restored = std::collections::BTreeMap::new();
        let mut unreadable = std::collections::BTreeMap::new();
        for item in root
            .get("policies")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing [policies]")?
        {
            let name = item["name"].as_str().ok_or("policy without name")?;
            let body = item["body"].as_str().ok_or("policy without body")?;
            let mut policy = match SmPolicy::from_json(
                name,
                body.as_bytes(),
                item["last_updated"].as_u64().unwrap_or(0),
            ) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!(
                        "quorix: warning: SM policy [{name}] cannot be read by this version and was kept raw: {err}"
                    );
                    unreadable.insert(name.to_owned(), (item.clone(), err));
                    continue;
                }
            };
            policy.seq_no = item["seq_no"].as_u64().unwrap_or(0);
            policy.primary_term = item["primary_term"].as_u64().unwrap_or(1);
            policy.last_updated_time_ms = item["last_updated"].as_u64().unwrap_or(0);
            policy.extra.enabled_time_ms = item["enabled_time"].as_u64().unwrap_or(0);
            policy.extra.user = crate::job_user::JobUser::from_value(&item["user"]);
            if let Some(prefix) = item["prefix"].as_str() {
                prefix.clone_into(&mut policy.snapshot_prefix);
            }
            let status = if policy.enabled { "IDLE" } else { "STOPPED" };
            let history = item["history"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|h| Some((h[0].as_str()?.to_owned(), h[1].as_u64()?)))
                        .collect()
                })
                .unwrap_or_default();
            restored.insert(
                policy.name.clone(),
                ManagedSmRecord {
                    policy,
                    history,
                    deleted_count: item["deleted_count"].as_u64().unwrap_or(0) as usize,
                    fence_rejections: 0,
                    last_creation_status: status.to_owned(),
                    last_deletion_status: status.to_owned(),
                    rt: item.get("rt").map(SmRuntime::from_json).unwrap_or_default(),
                },
            );
        }
        *self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = restored;
        *self
            .unreadable_policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = unreadable;
        Ok(())
    }
}
